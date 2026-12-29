"""Everything the dashboard needs, computed from the daily table and the trained model."""
import math
import threading

import numpy as np
import torch

from . import data, guidance, paths
from .features import NAMES, WINDOW, day_features, build, time_split, Normaliser
from .model import rule_score, summary_inputs
from .train import load_model

LOCK = threading.Lock()


def _clean(v):
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(v) else round(float(v), 3)
    return v


class Scorer:
    """Scores windows with the best model that exists: transformer, then logistic, then the rule."""

    def __init__(self, model_source):
        self.kind, self.net, self.norm, self.source = "rule", None, None, model_source
        for kind in ("transformer", "logistic"):
            loaded = load_model(model_source, kind)
            if loaded:
                self.kind, (self.net, self.norm) = kind, loaded
                break
        self.amber, self.red = self._thresholds()

    def score(self, x):
        if len(x) == 0:
            return np.zeros(0)
        if self.net is None:
            return rule_score(x)
        z = self.norm(x)
        inp = torch.from_numpy(z if self.kind == "transformer" else summary_inputs(z))
        with torch.no_grad():
            out = self.net(inp)
            logits = out[0] if self.kind == "transformer" else out
        return torch.sigmoid(logits).numpy()

    def _thresholds(self):
        """Amber = top 20% of scores on the validation days, red = top 7%. Saved so it is computed once."""
        import json
        file = paths.RUNS / self.source / f"thresholds_{self.kind}.json"
        if file.exists():
            t = json.loads(file.read_text())
            return t["amber"], t["red"]
        rows = data.read_table(self.source)
        w = build(data.player_series(rows)) if rows else None
        if w is None:
            return 0.5, 1.0
        _, val, _ = time_split(w["date"])
        s = self.score(w["x"][val])
        amber, red = float(np.quantile(s, 0.80)), float(np.quantile(s, 0.93))
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps({"amber": amber, "red": red}))
        return amber, red


class Monitor:
    def __init__(self):
        self.cache = {}

    def scorer_for(self, source):
        trained = lambda src: any((paths.RUNS / src / k / "model.pt").exists() for k in ("transformer", "logistic"))
        model_source = source
        if source == "club" and not trained("club") and trained("demo"):
            model_source = "demo"                  # a new club borrows the model learned on the demo club
        key = ("scorer", model_source)
        if key not in self.cache:
            self.cache[key] = Scorer(model_source)
        return self.cache[key]

    def forget(self, source):
        self.cache.pop(("team", source), None)

    def status(self):
        out = {}
        for source in data.SOURCES:
            rows = data.read_table(source) if data.table_path(source).exists() else []
            out[source] = {"players": len({r["player"] for r in rows}), "days": len(rows),
                           "first": min((r["date"] for r in rows), default=None),
                           "last": max((r["date"] for r in rows), default=None)}
        return out

    def team(self, source):
        with LOCK:
            if ("team", source) in self.cache:
                return self.cache[("team", source)]
            rows = data.read_table(source)
            scorer = self.scorer_for(source)
            players = {}
            for name, s in data.player_series(rows).items():
                players[name] = self._player(name, s, scorer)
            order = {"red": 0, "amber": 1, "green": 2, "new": 3}
            summary = sorted((p["summary"] for p in players.values()),
                             key=lambda p: (order[p["level"]], -(p["score"] or 0), p["name"]))
            result = {"source": source, "model": scorer.kind, "model_trained_on": scorer.source,
                      "players": summary, "details": players, "safety": guidance.SAFETY,
                      "as_of": max((p["as_of"] for p in summary), default=None)}
            self.cache[("team", source)] = result
            return result

    def _player(self, name, s, scorer):
        f = day_features(s)
        n = len(f)
        last = int(np.where(s["logged"])[0][-1])
        start = max(WINDOW - 1, last - 55)
        days = list(range(start, last + 1))
        windows = np.stack([f[t - WINDOW + 1: t + 1] for t in days]) if days and last >= WINDOW - 1 else np.zeros((0, WINDOW, len(NAMES)))
        scores = scorer.score(windows) if len(windows) else np.zeros(0)
        col = {k: i for i, k in enumerate(NAMES)}
        recent = slice(max(0, last - 27), last + 1)
        train_days = s["daily_load"][recent] > 0
        usual_min = float(np.nanmedian(s["minutes"][recent][train_days])) if train_days.any() and not np.isnan(s["minutes"][recent][train_days]).all() else math.nan
        usual_srv = float(np.nanmedian(s["serves"][recent][train_days])) if train_days.any() and not np.isnan(s["serves"][recent][train_days]).all() else math.nan
        if len(scores):
            score = float(scores[-1])
            level = guidance.level_from(score, scorer.amber, scorer.red)
            why = guidance.reasons(f[last - WINDOW + 1: last + 1], NAMES)
        else:
            score, level = None, "new"
            why = [f"Only {last + 1} days logged. The model needs 28 days, so follow a gradual build up for now"]
        returning = bool(why) and why[0].startswith("Little or no training")
        week = guidance.plan("amber" if level == "new" else level, usual_min, usual_srv,
                             int(f[last, col["rest_days_7"]]), s["dates"][last], returning)
        chart_from = max(0, last - 55)
        series = {k: [_clean(v) for v in arr[chart_from: last + 1]]
                  for k, arr in (("load", s["daily_load"]), ("minutes", s["minutes"]), ("serves", s["serves"]),
                                 ("resting_hr", s["resting_hr"]), ("sleep_hours", s["sleep_hours"]),
                                 ("acwr", f[:, col["acwr"]]), ("injury", s["injury"]))}
        from .load import wellness_score
        series["wellness"] = [_clean(v) for v in wellness_score(s)[chart_from: last + 1]]
        series["dates"] = s["dates"][chart_from: last + 1]
        risk = [None] * (len(series["dates"]))
        for t, sc in zip(days, scores):
            if t >= chart_from:
                risk[t - chart_from] = _clean(float(sc))
        series["risk"] = risk
        summary = {"name": name, "level": level, "label": guidance.LEVELS.get(level, "Building history"),
                   "score": _clean(score), "as_of": s["dates"][last], "reasons": why[:3],
                   "acwr": _clean(f[last, col["acwr"]]), "load_7d": _clean(float(np.sum(s["daily_load"][max(0, last - 6): last + 1])))}
        return {"summary": summary, "headline": guidance.headline("amber" if level == "new" else level, name, returning),
                "reasons": why, "plan": week, "series": series, "thresholds": [scorer.amber, scorer.red],
                "usual_minutes": _clean(usual_min), "usual_serves": _clean(usual_srv)}

    def player(self, source, name):
        team = self.team(source)
        if name not in team["details"]:
            raise data.DataError(f"no player called '{name}' in {source}")
        out = dict(team["details"][name])
        out.update(model=team["model"], model_trained_on=team["model_trained_on"], safety=team["safety"])
        return out
