"""Training load measures from daily logs, computed the way sports scientists usually do.

daily load    minutes x session effort (RPE 1 to 10), in arbitrary units (session RPE)
acute load    average daily load of the last 7 days
chronic load  average daily load of the last 28 days
ACWR          acute divided by chronic; a sudden rise well above 1.3 is a well known warning sign
monotony      7 day mean divided by 7 day standard deviation; above 2 means the same load every day
strain        weekly load times monotony
"""
import numpy as np

WELLNESS = ("fatigue", "soreness", "sleep_quality", "stress", "mood")     # 1 to 5, higher is better


def rolling_mean(x, window):
    x = np.nan_to_num(np.asarray(x, dtype=float))
    return np.convolve(x, np.ones(window), mode="full")[: len(x)] / window


def load_measures(daily):
    """All load measures for one player's consecutive days. Days without a log count as rest."""
    daily = np.nan_to_num(np.asarray(daily, dtype=float))
    n = len(daily)
    acute, chronic = rolling_mean(daily, 7), rolling_mean(daily, 28)
    acwr = np.full(n, np.nan)
    ok = (chronic > 1) & (np.arange(n) >= 20)              # needs three weeks of history
    acwr[ok] = acute[ok] / chronic[ok]
    sd = np.array([daily[max(0, i - 6): i + 1].std() for i in range(n)])
    monotony = np.full(n, np.nan)
    has = sd > 1
    monotony[has] = np.minimum(acute[has] / sd[has], 10)
    strain = acute * 7 * np.nan_to_num(monotony)
    return dict(acute=acute, chronic=chronic, acwr=acwr, monotony=monotony, strain=strain)


def wellness_score(rows):
    """Average of the 1 to 5 wellness answers given that day (NaN when none were given)."""
    stack = np.stack([np.asarray(rows[k], dtype=float) for k in WELLNESS])
    out = np.full(stack.shape[1], np.nan)
    seen = ~np.isnan(stack).all(axis=0)
    out[seen] = np.nanmean(stack[:, seen], axis=0)
    return out


def personal_baseline(x, window=28):
    """Each day's usual value for this player: median of the previous ``window`` days that were logged."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        past = x[max(0, i - window): i]
        past = past[~np.isnan(past)]
        if len(past) >= 5:
            out[i] = np.median(past)
    return out
