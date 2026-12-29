"""A simulated club, so everything can be tried before real data exists.

Each player follows a training plan with tournaments, holidays and occasional overload weeks.
Recovery follows the fitness and fatigue model of Banister: every session adds fitness that fades
over about six weeks and fatigue that fades over about a week. Wellness answers come from the gap
between the two, and the chance of an injury rises with sudden load jumps, monotony and poor
wellness. The numbers are invented. They are meant for testing, not for claims about real players.
"""
import numpy as np

NAMES = ["Ayesha", "Hina", "Sara", "Zainab", "Fatima", "Maryam", "Amna", "Iqra", "Mahnoor", "Noor",
         "Ali", "Usman", "Bilal", "Hamza", "Fahad", "Saad", "Omer", "Danish", "Zeeshan", "Kashif",
         "Talha", "Shoaib", "Haris", "Areeb", "Rayyan", "Ibrahim", "Musa", "Eesa", "Zoya", "Alina"]


def club(players=40, days=560, seed=7, start=None):
    """Returns daily rows: one dict per player and day, with gaps where nothing was logged."""
    rng = np.random.default_rng(seed)
    if start is None:                              # end the history yesterday, so the demo looks current
        from datetime import date, timedelta
        start = (date.today() - timedelta(days=days)).isoformat()
    first = np.datetime64(start)
    rows, injuries = [], []
    for p in range(players):
        junior = p % 3 != 0
        name = f"{NAMES[p % len(NAMES)]} {'Junior' if junior else 'Senior'} {p + 1}"
        base = rng.uniform(60, 110) if junior else rng.uniform(45, 90)      # minutes on a normal day
        sessions = rng.integers(4, 7)                                        # training days a week
        robust = rng.normal(0, 0.35)                                         # how well this body copes
        fitness = fatigue = 0.0
        out_until, history = -1, []
        resting = rng.uniform(52, 66)
        logs_well = rng.uniform(0.6, 0.95)                                    # how often wellness is filled in
        for d in range(days):
            week, weekday = divmod(d, 7)
            holiday = (week % 17) in (15, 16)
            tournament = (week % 8 == 5) and weekday in (4, 5, 6)
            overload = (week % 11 == 7) or (rng.random() < 0.01)
            trains = (weekday < sessions or tournament) and not holiday and d > out_until
            minutes = rpe = serves = 0.0
            if trains:
                minutes = base * rng.uniform(0.7, 1.3) * (1.5 if overload else 1) * (1.4 if tournament else 1)
                rpe = float(np.clip(rng.normal(6.5 if tournament else 5, 1.2) + (1 if overload else 0), 1, 10))
                serves = minutes * rng.uniform(0.6, 1.4) * (1.3 if tournament else 1)
            load = minutes * rpe / 400
            fitness = fitness * np.exp(-1 / 42) + load
            fatigue = fatigue * np.exp(-1 / 7) + load
            history.append(minutes * rpe)
            acute = np.mean(history[-7:])
            chronic = np.mean(history[-28:]) if len(history) >= 21 else acute
            acwr = acute / chronic if chronic > 1 else 1.0
            week_loads = history[-7:]
            monotony = np.mean(week_loads) / (np.std(week_loads) + 1e-6) if np.std(week_loads) > 1 else 1.0
            tired = fatigue / (fitness / 6 + 0.5)                      # about 1 in a steady week
            latent = 3.7 - 0.9 * (tired - 1) - 0.8 * max(0, acwr - 1.2) + 0.3 * robust + rng.normal(0, 0.3)
            sleep_hours = float(np.clip(rng.normal(8.6 if junior else 7.3, 0.7) - 0.4 * max(0, fatigue - 3) / 3, 4.5, 11))
            injured = False
            if d > out_until:
                hazard = 0.0025 * np.exp(2.2 * max(0, acwr - 1.25) + 0.6 * (monotony > 2) - 0.8 * robust
                                         + 0.9 * max(0, 3.2 - latent) + 0.3 * (sleep_hours < 6.5))
                if rng.random() < hazard:
                    injured = True
                    out_until = d + int(rng.integers(5, 21))
                    injuries.append((name, d))
            answers = {}
            for k, shift in (("fatigue", 0), ("soreness", -0.1), ("sleep_quality", 0.1), ("stress", 0.2), ("mood", 0.25)):
                answers[k] = float(np.clip(np.round(latent + shift + rng.normal(0, 0.6)), 1, 5))
            readiness = float(np.clip(np.round(2 * latent + rng.normal(0, 0.8)), 0, 10))
            if rng.random() > logs_well:
                answers = {k: np.nan for k in answers}
                readiness = np.nan
            rows.append(dict(player=name, date=str(first + np.timedelta64(d, "D")), minutes=round(minutes, 1), rpe=round(rpe, 1),
                             serves=round(serves), resting_hr=round(resting + 4 * max(0, fatigue - 3) / 3 + rng.normal(0, 1.5), 1),
                             sleep_hours=round(sleep_hours, 2), readiness=readiness, injury=int(injured), **answers))
    return rows
