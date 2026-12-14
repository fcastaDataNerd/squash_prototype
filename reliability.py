"""Rating reliability: how much evidence a player's rating rests on.

W = effective match count = sum over the player's counted matches of w(age), where age is
the match's age in days at the time of the rating, and w() is the US Squash recency weight
(friend's reverse-engineered constants):

    age <= 456.5625 days (15 months):   w = (1 - c * age / 456.5625) ** 0.4894,  c = 1 - 0.099 ** (1 / 0.4894)
    456.5625 < age <= 1369.6875 (45 m):  w = 0.099 * (1369.6875 - age) / 913.125
    older:                               w = 0

    1 month 0.97 | 4 months 0.86 | 9 months 0.65 | 12 months 0.46 | 15 months 0.10 | 30 months 0.05

A match counts toward the rating if it is a completed, confirmed singles match with a 3-game
winner (friendlies and ladders included - they feed the rating), dated from 1990 on, and both
PLAYED and ENTERED on or before the as-of date (the month-end rating date). Nothing on or after
the match being predicted is used, so there is no leakage.
"""
import numpy as np
import pandas as pd

D15, D45, Q, W15 = 456.5625, 1369.6875, 0.4894, 0.099
C = 1 - W15 ** (1 / Q)


def weight(age_days):
    a = np.asarray(age_days, dtype=float)
    early = np.power(np.clip(1 - C * a / D15, 0, None), Q)
    late = W15 * (D45 - a) / (D45 - D15)
    w = np.where(a <= D15, early, np.where(a <= D45, late, 0.0))
    return np.where(a < 0, 0.0, w)


def _winner_has_3(score):
    w = l = 0
    for g in (score or "").split(","):
        p = g.strip().split("-")
        if len(p) != 2:
            continue
        try:
            a, b = int(p[0]), int(p[1])
        except ValueError:
            continue
        w += a > b
        l += b > a
    return w == 3 and l <= 2


def player_histories(M):
    """{player_id: (match_day, entry_day)} int day arrays of every match that counts toward the rating.
    M = {Matchid: raw match row} (deduplicated)."""
    per = {}
    for m in M.values():
        if m.get("Sportid") != 3 or m.get("wid2") or m.get("oid2"):
            continue
        if m.get("Status") != "C" or m.get("ConfirmationStatus") != 2:
            continue
        md = (m.get("MatchDate") or "")[:10]
        ud = (m.get("UpdateDate") or "")[:10] or md
        if not ("1990-01-01" <= md <= ud):          # placeholder dates (1900, future) are skipped
            continue
        if not _winner_has_3(m.get("Score")):
            continue
        for pid in (m.get("wid1"), m.get("oid1")):
            if pid and pid > 0:
                per.setdefault(int(pid), ([], []))
                per[int(pid)][0].append(md)
                per[int(pid)][1].append(ud)
    return {pid: (np.array(a, dtype="datetime64[D]").astype(np.int64),
                  np.array(b, dtype="datetime64[D]").astype(np.int64)) for pid, (a, b) in per.items()}


def reliability(hist, pids, asof_dates):
    """For each (player, as-of date): W, matches in the prior 12 months, days since last match."""
    asof = pd.to_datetime(pd.Series(asof_dates)).values.astype("datetime64[D]").astype(np.int64)
    n = len(asof)
    W, n12, since = np.zeros(n), np.zeros(n, dtype=int), np.full(n, np.nan)
    for i, (p, t) in enumerate(zip(pids, asof)):
        h = hist.get(int(p))
        if h is None:
            continue
        md, ud = h
        age = t - md[(md <= t) & (ud <= t)]
        if age.size:
            W[i] = weight(age).sum()
            n12[i] = int((age < 365).sum())
            since[i] = age.min()
    return W, n12, since
