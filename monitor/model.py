"""Three ways to score risk, from simplest to most flexible.

RuleScore     the coach's rule of thumb: big ACWR jumps, monotony and poor wellness add up
Logistic      a linear model on the latest day and the weekly averages
LoadFormer    a small time series transformer reading the last 28 days
"""
import math
import warnings

import numpy as np
import torch
from torch import nn

from .features import NAMES, WINDOW


def rule_score(x):
    """x: raw features [N, WINDOW, F] (not normalised). Higher means more worrying."""
    last = x[:, -1]
    col = {n: i for i, n in enumerate(NAMES)}
    acwr = np.nan_to_num(last[:, col["acwr"]], nan=1.0)
    mono = np.nan_to_num(last[:, col["monotony"]], nan=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # days with no wellness answers
        drop = np.nan_to_num(np.nanmean(x[:, -3:, col["wellness_drop"]], axis=1), nan=0.0)
        sleep = np.nan_to_num(np.nanmean(x[:, -3:, col["sleep_hours"]], axis=1), nan=8.0)
        answers = [col[k] for k in ("fatigue", "soreness", "sleep_quality", "stress", "mood")]
        well = np.nan_to_num(np.nanmean(x[:, -3:, answers].reshape(len(x), -1), axis=1), nan=3.5)
    hr = np.nan_to_num(last[:, col["hr_rise"]], nan=0.0)
    return (2.0 * np.maximum(0, acwr - 1.3) + 0.8 * np.maximum(0, acwr - 1.0) + 0.5 * (mono > 2)
            + 1.0 * np.maximum(0, drop) + 1.0 * np.maximum(0, 3.3 - well) + 0.3 * np.maximum(0, 7 - sleep) + 0.1 * np.maximum(0, hr))


def summary_inputs(z):
    """For the linear model: last day plus mean of the last 7 days (normalised values and masks)."""
    return np.concatenate([z[:, -1], z[:, -7:].mean(axis=1)], axis=1)


class Logistic(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.linear = nn.Linear(inputs, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)


class LoadFormer(nn.Module):
    def __init__(self, inputs, width=48, layers=2, heads=4, dropout=0.25):
        super().__init__()
        self.embed = nn.Linear(inputs, width)
        self.position = nn.Parameter(torch.zeros(1, WINDOW + 1, width))
        self.summary = nn.Parameter(torch.zeros(1, 1, width))
        block = nn.TransformerEncoderLayer(width, heads, width * 2, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.risk = nn.Linear(width, 1)
        self.wellness = nn.Linear(width, 1)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, x):
        h = self.embed(x)
        h = torch.cat([self.summary.expand(len(h), -1, -1), h], dim=1) + self.position
        h = self.norm(self.encoder(h)[:, 0])
        return self.risk(h).squeeze(-1), self.wellness(h).squeeze(-1)


def make(kind, inputs):
    return LoadFormer(inputs) if kind == "transformer" else Logistic(inputs * 2)


# ---------------------------------------------------------------- metrics

def auroc(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return math.nan
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sorted_p = p[order]
    i = 0
    while i < len(p):                                     # average ranks for ties
        j = i
        while j + 1 < len(p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        ranks[order[i: j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def average_precision(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.sum() == 0:
        return math.nan
    order = np.argsort(-p, kind="mergesort")
    hits = y[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum())


def caught_at(y, p, alert_rate=0.1):
    """Share of injury weeks that fall inside the top ``alert_rate`` of risk scores."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.sum() == 0:
        return math.nan
    if np.ptp(p) == 0:
        return alert_rate                                   # a constant score picks days at random
    top = np.argsort(-p, kind="mergesort")[: max(1, math.ceil(alert_rate * len(p)))]
    return float(y[top].sum() / y.sum())


def cluster_ci(y, p, groups, metric=auroc, draws=300, seed=0):
    """95% interval that resamples whole players, because days of one player are not independent."""
    rng = np.random.default_rng(seed)
    names = np.unique(groups)
    index = {g: np.where(groups == g)[0] for g in names}
    values = []
    for _ in range(draws):
        pick = np.concatenate([index[g] for g in rng.choice(names, len(names))])
        v = metric(y[pick], p[pick])
        if not math.isnan(v):
            values.append(v)
    if len(values) < draws // 2:
        return [math.nan, math.nan]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
