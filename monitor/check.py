"""End to end self check: every part is exercised on a small simulated club in a temporary folder."""
import shutil
import tempfile
from pathlib import Path


def run(log=print):
    from . import paths
    saved = {k: getattr(paths, k) for k in ("ROOT", "DATA", "RAW", "RUNS", "OUTPUTS", "FIGURES")}
    tmp = Path(tempfile.mkdtemp(prefix="workload_check_"))
    results = []

    def step(name, fn):
        try:
            detail = fn()
            results.append((name, True, detail or ""))
            log(f"GREEN {name} {detail or ''}")
        except Exception as error:                                   # report and keep going
            results.append((name, False, str(error)))
            log(f"RED   {name}: {error}")

    try:
        paths.DATA, paths.RAW, paths.RUNS = tmp / "data", tmp / "data" / "raw", tmp / "runs"
        paths.OUTPUTS, paths.FIGURES = tmp / "outputs", tmp / "outputs" / "figures"
        paths.ensure_dirs()
        from . import data, train, evaluate
        from .service import Monitor
        from .server import create_app

        def make():
            data.write_table("demo", [data.clean_row(r) for r in __import__("monitor.simulate", fromlist=["club"]).club(10, 200, 3)])
            return f"({len(data.read_table('demo'))} player days)"
        step("simulated club", make)
        step("train logistic", lambda: train.train("demo", "logistic", epochs=3, log=lambda m: None) and "")
        step("train transformer", lambda: train.train("demo", "transformer", epochs=2, log=lambda m: None) and "")

        def resume():
            state = paths.RUNS / "demo" / "transformer" / "state.pt"
            (paths.RUNS / "demo" / "transformer" / "model.pt").unlink()
            messages = []
            train.train("demo", "transformer", epochs=3, log=messages.append)
            if not any("resuming from epoch 2" in m for m in messages):
                raise RuntimeError("training did not resume from the saved epoch")
            return "(continued from epoch 2)"
        step("resume after a stop", resume)
        step("evaluation", lambda: f"(AUROC {evaluate.evaluate('demo', log=lambda m: None, figures=False)['models'][-1]['auroc']:.2f})")

        app = create_app(Monitor()).test_client()

        def dashboard():
            team = app.get("/api/team?source=demo").get_json()
            name = team["players"][0]["name"]
            player = app.get("/api/player", query_string={"source": "demo", "name": name}).get_json()
            assert len(player["plan"]) == 7 and player["series"]["dates"], "player page incomplete"
            assert app.get("/").status_code == 200
            return f"({len(team['players'])} players, model: {team['model']})"
        step("dashboard pages", dashboard)

        def club():
            r = app.post("/api/log", json={"player": "Test Player", "date": "2026-01-01", "minutes": 60, "rpe": 5})
            assert r.status_code == 200, r.get_json()
            r = app.post("/api/import", json={"csv": "player,date,minutes,rpe\nTest Player,2026-01-02,70,6\n"})
            assert r.get_json()["total"] == 2
            bad = app.post("/api/log", json={"player": "X", "date": "2026-01-01", "fatigue": 9})
            assert bad.status_code == 400
            team = app.get("/api/team?source=club").get_json()
            assert team["players"][0]["level"] == "new"
            return "(log, import and checks work)"
        step("your club data", club)
    finally:
        for k, v in saved.items():
            setattr(paths, k, v)
        shutil.rmtree(tmp, ignore_errors=True)
    good = sum(ok for _, ok, _ in results)
    log(f"{good} of {len(results)} checks passed")
    return good == len(results)
