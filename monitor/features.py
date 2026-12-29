"""Turns each player's days into model inputs.

For every day t the model sees the 28 days up to and including t, and learns two things:
  risk      was an injury reported in the next 7 days (t+1 .. t+7)
  wellness  the average wellness answer tomorrow (helps the model learn recovery)
"""
import numpy as np

from .load import load_measures, personal_baseline, wellness_score

WINDOW, HORIZON = 28, 7
NAMES = ["load", "acute", "chronic", "acwr", "monotony", "strain", "minutes", "rpe", "serves",
         "serve_ratio", "fatigue", "soreness", "sleep_quality", "stress", "mood", "readiness",
         "wellness_drop", "sleep_hours", "hr_rise", "rest_days_7"]


def day_features(s):
    """Array [days, len(NAMES)] with NaN where something was not measured."""
    m = load_measures(s["daily_load"])
    serves = s["serves"]
    serve_acute = np.convolve(np.nan_to_num(serves), np.ones(7), "full")[: len(serves)] / 7
    serve_chronic = np.convolve(np.nan_to_num(serves), np.ones(28), "full")[: len(serves)] / 28
    with np.errstate(divide="ignore", invalid="ignore"):
        serve_ratio = np.where((serve_chronic > 5) & ~np.isnan(serves), serve_acute / serve_chronic, np.nan)
    well = wellness_score(s)
    drop = personal_baseline(well) - well
    hr_rise = s["resting_hr"] - personal_baseline(s["resting_hr"])
    rest = (np.nan_to_num(s["daily_load"]) < 1).astype(float)
    rest7 = np.convolve(rest, np.ones(7), "full")[: len(rest)]
    cols = [np.log1p(s["daily_load"]), np.log1p(m["acute"]), np.log1p(m["chronic"]), m["acwr"], m["monotony"],
            np.log1p(m["strain"]), s["minutes"], s["rpe"], np.log1p(serves), serve_ratio, s["fatigue"],
            s["soreness"], s["sleep_quality"], s["stress"], s["mood"], s["readiness"], drop, s["sleep_hours"],
            hr_rise, rest7]
    return np.stack([np.asarray(c, dtype=float) for c in cols], axis=1)


def targets(s):
    inj = np.nan_to_num(s["injury"])
    n = len(inj)
    risk = np.full(n, np.nan)
    for t in range(n - HORIZON):
        risk[t] = float(inj[t + 1: t + 1 + HORIZON].max() > 0)
    well = wellness_score(s)
    nxt = np.full(n, np.nan)
    nxt[:-1] = well[1:]
    return risk, nxt


class Normaliser:
    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, x):
        flat = x.reshape(-1, x.shape[-1])
        self.mean = np.nan_to_num(np.nanmean(flat, axis=0))
        self.std = np.nan_to_num(np.nanstd(flat, axis=0), nan=1.0)
        self.std[self.std < 1e-6] = 1.0
        return self

    def __call__(self, x):
        """Scaled values with NaN set to 0, plus a 0/1 mask saying what was measured."""
        mask = (~np.isnan(x)).astype(np.float32)
        z = np.clip(np.nan_to_num((x - self.mean) / self.std), -6, 6).astype(np.float32)
        return np.concatenate([z, mask], axis=-1)

    def state(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def load(cls, state):
        return cls(np.array(state["mean"]), np.array(state["std"]))


def build(series):
    """Every labelled window: x [N, WINDOW, F], risk [N], wellness [N], date [N], player [N], last-day acwr etc."""
    xs, risks, wells, dates, players = [], [], [], [], []
    for player, s in series.items():
        f = day_features(s)
        risk, well = targets(s)
        n = len(f)
        for t in range(WINDOW - 1, n):
            if np.isnan(risk[t]) or not s["logged"][t]:
                continue
            if np.nan_to_num(s["injury"][max(0, t - 6): t + 1]).max() > 0:
                continue                         # already injured this week: not a prediction problem
            xs.append(f[t - WINDOW + 1: t + 1])
            risks.append(risk[t])
            wells.append(well[t])
            dates.append(s["dates"][t])
            players.append(player)
    if not xs:
        return None
    return dict(x=np.stack(xs), risk=np.array(risks), wellness=np.array(wells), date=np.array(dates),
                player=np.array(players))


def time_split(dates, val_from=0.6, test_from=0.75):
    """Train on the earliest days, choose settings on the next block, report on the latest block.
    A 7 day gap before each block keeps labels from leaking across the boundary."""
    days = np.array(sorted(set(dates)))
    v, t = days[int(len(days) * val_from)], days[int(len(days) * test_from)]
    from datetime import date, timedelta
    gap = lambda d: (date.fromisoformat(d) - timedelta(days=HORIZON)).isoformat()
    train = dates < gap(v)
    val = (dates >= v) & (dates < gap(t))
    test = dates >= t
    return train, val, test
