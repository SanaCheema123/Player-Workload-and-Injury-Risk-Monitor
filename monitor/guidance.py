"""Plain coaching guidance from the numbers. It never diagnoses anything."""
import math

import numpy as np

SAFETY = ("This is coaching guidance from training logs, not a medical diagnosis. If there is pain that "
          "does not settle, swelling, chest pain, dizziness, fainting or illness, stop training and see a "
          "doctor or physiotherapist.")
LEVELS = {"green": "Train as planned", "amber": "Ease off", "red": "Rest and recover"}


def _last(values, n=1):
    v = np.asarray(values[-n:], dtype=float)
    v = v[~np.isnan(v)]
    return float(v.mean()) if len(v) else math.nan


def reasons(f, names):
    """Short sentences a coach or parent can read. ``f`` is [days, features] for the last 28 days."""
    col = {n: i for i, n in enumerate(names)}
    out = []
    acwr = f[-1, col["acwr"]]
    if acwr == acwr and acwr >= 1.5:
        out.append(f"This week's load is {acwr:.1f} times the 4 week average, a sharp jump")
    elif acwr == acwr and acwr >= 1.3:
        out.append(f"This week's load is {acwr:.1f} times the 4 week average, a little high")
    sr = f[-1, col["serve_ratio"]]
    if sr == sr and sr >= 1.4:
        out.append(f"Serves this week are {sr:.1f} times the usual amount, which loads the shoulder")
    mono = f[-1, col["monotony"]]
    if mono == mono and mono > 2:
        out.append("Almost the same load every day this week, with no easy day in between")
    if f[-1, col["rest_days_7"]] == 0:
        out.append("No full rest day in the last 7 days")
    drop = _last(f[:, col["wellness_drop"]], 3)
    if drop == drop and drop >= 0.5:
        out.append("Wellness answers (fatigue, soreness, sleep, stress, mood) are below this player's usual")
    sore = _last(f[:, col["soreness"]], 2)
    if sore == sore and sore <= 2:
        out.append("Reports a lot of muscle soreness")
    sleep = f[-3:, col["sleep_hours"]]
    if np.sum(sleep[~np.isnan(sleep)] < 7) >= 2:
        out.append("Slept under 7 hours on at least 2 of the last 3 nights")
    hr = _last(f[:, col["hr_rise"]], 2)
    if hr == hr and hr >= 5:
        out.append(f"Resting heart rate is {hr:.0f} beats per minute above usual")
    rested = int(np.sum(np.nan_to_num(np.expm1(f[-7:, col["load"]])) < 1))
    if rested >= 5:
        out.insert(0, f"Little or no training in the last {rested} days. The first sessions back carry "
                      "the most risk, so build up gradually")
    chronic = f[-1, col["chronic"]]
    if f[-1, col["acwr"]] != f[-1, col["acwr"]] and chronic < math.log1p(50):
        out.append("Little training history yet, so build up slowly")
    return out


def level_from(score, amber, red):
    if score >= red:
        return "red"
    if score >= amber:
        return "amber"
    return "green"


def plan(level, usual_minutes, usual_serves, rest_days_7, start_date, returning=False):
    """Seven day suggestion. Minutes and serves are caps, not targets."""
    from datetime import date, timedelta
    day0 = date.fromisoformat(start_date) + timedelta(days=1)
    m = usual_minutes if usual_minutes == usual_minutes and usual_minutes > 0 else 60
    s = usual_serves if usual_serves == usual_serves and usual_serves > 0 else None
    if returning:
        shape = [("light", 0.5, 0.3), ("light", 0.6, 0.4), ("rest", 0, 0), ("light", 0.7, 0.5),
                 ("normal", 0.8, 0.6), ("rest", 0, 0), ("normal", 0.9, 0.8)]
    elif level == "red":
        shape = [("rest", 0, 0), ("recovery", 0.3, 0), ("light", 0.6, 0.4), ("light", 0.7, 0.5),
                 ("rest", 0, 0), ("normal", 0.8, 0.7), ("normal", 0.9, 0.8)]
    elif level == "amber":
        shape = [("rest", 0, 0), ("normal", 0.8, 0.7), ("light", 0.6, 0.5), ("normal", 0.8, 0.7),
                 ("rest", 0, 0), ("normal", 0.9, 0.8), ("light", 0.6, 0.5)]
    else:
        first = "rest" if rest_days_7 == 0 else "normal"
        shape = [(first, 0 if first == "rest" else 1.0, 0 if first == "rest" else 1.0), ("normal", 1.0, 1.0),
                 ("light", 0.7, 0.6), ("normal", 1.0, 1.0), ("normal", 1.0, 1.0), ("light", 0.7, 0.6),
                 ("rest", 0, 0)]
    words = {"rest": "Full rest day", "recovery": "Easy movement only: walk, mobility, light hitting",
             "light": "Short, easy session", "normal": "Normal session"}
    out = []
    for i, (kind, mf, sf) in enumerate(shape):
        day = day0 + timedelta(days=i)
        out.append({"date": day.isoformat(), "weekday": day.strftime("%a"), "kind": kind, "text": words[kind],
                    "max_minutes": int(round(m * mf / 5) * 5) if mf else 0,
                    "max_serves": (int(round(s * sf / 10) * 10) if s and sf else 0) if s is not None else None})
    return out


def headline(level, name, returning=False):
    first = name.split()[0]
    if returning:
        return (f"{first} has had a break from training. When sessions start again, keep them short and easy "
                "and build up over the week.")
    return {"green": f"{first} can train as planned. Keep at least one rest day this week.",
            "amber": f"{first} should ease off: one rest day now and lighter sessions for a few days.",
            "red": f"{first} needs rest: two easy days, then build back up slowly. Check in with the player."}[level]
