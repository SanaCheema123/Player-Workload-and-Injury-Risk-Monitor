"""Player workload and injury risk monitor.

  python run.py data       [--source demo|soccermon] [--fresh]
  python run.py train      [--source demo] [--epochs 40] [--device auto|cuda|cpu] [--fresh]
  python run.py evaluate   [--source demo]
  python run.py all        data, train and evaluate in one go (each step resumes)
  python run.py dashboard  [--port 8080]
  python run.py check      quick end to end self test
"""
import argparse
import sys

from monitor import paths


def main(argv=None):
    p = argparse.ArgumentParser(description="Player workload and injury risk monitor")
    p.add_argument("step", choices=["data", "train", "evaluate", "all", "dashboard", "check"])
    p.add_argument("--source", default="demo", choices=["demo", "soccermon", "club"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--fresh", action="store_true", help="start again instead of resuming")
    a = p.parse_args(argv)
    paths.ensure_dirs()
    from monitor import data
    try:
        if a.step == "check":
            from monitor import check
            return 0 if check.run() else 1
        if a.step == "dashboard":
            from monitor import server
            server.serve(a.port)
            return 0
        if a.step in ("data", "all"):
            if a.source == "demo":
                print(f"Demo club ready: {data.make_demo(force=a.fresh)}")
            elif a.source == "soccermon":
                print(f"SoccerMon ready: {data.make_soccermon(force=a.fresh)}")
            else:
                print("Your club data comes from the dashboard (Log a day or Import data)")
        if a.step in ("train", "all"):
            from monitor import train
            for kind in ("logistic", "transformer"):
                train.train(a.source, kind, epochs=a.epochs, device=a.device, fresh=a.fresh)
            for old in paths.RUNS.glob(f"{a.source}/thresholds_*.json"):
                old.unlink()                                    # levels are recomputed for the new model
        if a.step in ("evaluate", "all"):
            from monitor import evaluate
            evaluate.evaluate(a.source)
    except data.DataError as error:
        print(f"RED {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
