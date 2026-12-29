import math

import numpy as np
import pytest

from monitor import data, features, guidance, load, model, paths


@pytest.fixture()
def tmp_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "DATA", tmp_path / "data")
    monkeypatch.setattr(paths, "RAW", tmp_path / "data" / "raw")
    monkeypatch.setattr(paths, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(paths, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(paths, "FIGURES", tmp_path / "outputs" / "figures")
    paths.ensure_dirs()
    return tmp_path


def test_load_measures_match_hand_calculation():
    daily = np.array([100.0] * 28 + [200.0] * 7)
    m = load.load_measures(daily)
    assert m["acute"][27] == pytest.approx(100)
    assert m["chronic"][34] == pytest.approx((21 * 100 + 7 * 200) / 28)
    assert m["acwr"][34] == pytest.approx(200 / 125)
    assert math.isnan(m["acwr"][10])                       # too little history
    assert math.isnan(m["monotony"][27])                   # identical days: no spread, no monotony


def test_csv_import_understands_common_headers():
    rows = data.read_csv_text("Name,Day,Duration,RPE,Sleep,Injured\nAyesha,05.01.2026,90,6,510,1\n")
    r = rows[0]
    assert r["player"] == "Ayesha" and r["date"] == "2026-01-05"
    assert r["daily_load"] == 540 and r["sleep_hours"] == pytest.approx(8.5) and r["injury"] == 1


@pytest.mark.parametrize("text", ["player,date,fatigue\nA,2026-01-01,7\n", "player\nA\n", "player,date\nA,31-31-2026\n", ""])
def test_bad_csv_is_rejected_with_a_message(text):
    with pytest.raises(data.DataError):
        data.read_csv_text(text)


def test_targets_look_only_forward():
    s = {"injury": np.zeros(40), "fatigue": np.full(40, 3.0), "soreness": np.full(40, 3.0),
         "sleep_quality": np.full(40, 3.0), "stress": np.full(40, 3.0), "mood": np.full(40, 3.0)}
    s["injury"][30] = 1
    risk, _ = features.targets(s)
    assert risk[22] == 0 and risk[23] == 1 and risk[29] == 1 and risk[30] == 0
    assert np.isnan(risk[-1])


def test_time_split_has_gap_and_order():
    dates = np.array([f"2026-{m:02d}-{d:02d}" for m in range(1, 7) for d in range(1, 29)])
    tr, va, te = features.time_split(dates)
    assert max(dates[tr]) < min(dates[va]) < min(dates[te])
    assert not (tr & va).any() and not (va & te).any()


def test_metrics():
    y = np.array([0, 0, 1, 1])
    assert model.auroc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert model.auroc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert model.average_precision(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert model.caught_at(y, np.array([0.1, 0.2, 0.3, 0.9]), 0.25) == 0.5


def test_plan_has_rest_and_caps():
    for level in ("green", "amber", "red"):
        week = guidance.plan(level, 90, 120, 0, "2026-01-01")
        assert len(week) == 7 and week[0]["date"] == "2026-01-02"
        assert any(d["kind"] == "rest" for d in week)
        assert all(d["max_minutes"] <= 90 for d in week)
    red = guidance.plan("red", 90, 120, 3, "2026-01-01")
    assert red[0]["kind"] == "rest" and red[1]["max_serves"] == 0
    assert "not a medical diagnosis" in guidance.SAFETY


def test_reasons_explain_a_spike():
    names = features.NAMES
    f = np.full((28, len(names)), np.nan)
    f[:, names.index("acwr")] = 1.8
    f[:, names.index("rest_days_7")] = 0
    f[:, names.index("load")] = np.log1p(500)
    f[:, names.index("chronic")] = np.log1p(300)
    text = " ".join(guidance.reasons(f, names))
    assert "1.8 times" in text and "No full rest day" in text


def test_soccermon_style_zip_is_imported(tmp_paths):
    import zipfile
    z = tmp_paths / "subjective.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("subjective/per_feature/daily_load.csv", "Date,TeamA-1,TeamA-2\n01.03.2020,300,\n02.03.2020,0,450\n")
        zf.writestr("subjective/per_feature/fatigue.csv", "Date,TeamA-1,TeamA-2\n01.03.2020,3,4\n02.03.2020,9,2\n")
        zf.writestr("subjective/per_feature/sleep_duration.csv", "Date,TeamA-1,TeamA-2\n01.03.2020,480,7.5\n")
        zf.writestr("subjective/per_feature/injury.csv", "player_name,type,timestamp\nTeamA-2,knee,2020-03-02\n")
    rows = data.import_soccermon(z)
    by = {(r["player"], r["date"]): r for r in rows}
    assert by[("TeamA-1", "2020-03-01")]["sleep_hours"] == 8
    assert math.isnan(by[("TeamA-1", "2020-03-02")]["fatigue"])          # out of range answer dropped
    assert by[("TeamA-2", "2020-03-02")]["injury"] == 1


def test_whole_pipeline_and_dashboard(tmp_paths):
    from monitor import train, evaluate
    from monitor.server import create_app
    from monitor.service import Monitor
    from monitor.simulate import club
    data.write_table("demo", [data.clean_row(r) for r in club(8, 180, 1)])
    train.train("demo", "logistic", epochs=2, log=lambda m: None)
    train.train("demo", "transformer", epochs=2, log=lambda m: None)
    report = evaluate.evaluate("demo", log=lambda m: None, figures=False)
    assert {m["model"] for m in report["models"]} >= {"Time series transformer", "Logistic regression"}
    app = create_app(Monitor()).test_client()
    team = app.get("/api/team?source=demo").get_json()
    assert team["model"] == "transformer" and len(team["players"]) == 8
    name = team["players"][0]["name"]
    p = app.get("/api/player", query_string={"source": "demo", "name": name}).get_json()
    assert len(p["series"]["risk"]) == len(p["series"]["dates"]) and len(p["plan"]) == 7
    assert app.get("/api/player?source=demo&name=nobody").status_code == 400
    assert app.get("/api/team?source=nowhere").status_code == 400
    assert app.get("/api/log").status_code == 405
    # a new club borrows the demo model and shows the build up message
    app.post("/api/log", json={"player": "New", "date": "2026-01-01", "minutes": 60, "rpe": 5})
    club_team = app.get("/api/team?source=club").get_json()
    assert club_team["model_trained_on"] == "demo" and club_team["players"][0]["level"] == "new"
    assert app.post("/api/club/remove", json={"player": "New"}).status_code == 200
    assert app.get("/api/template.csv").status_code == 200


def test_cpu_is_used_when_asked():
    from monitor.train import pick_device
    assert pick_device("cpu").type == "cpu"
