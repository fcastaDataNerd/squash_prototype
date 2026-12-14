"""Unrated players (tournament simulator only).

An unrated player (no published rating before the event) gets an ESTIMATED rating, learned from real matches where a
brand-new player (no rating, no earlier matches) played a rated player and later received a first published rating:

  draw formula      first rating = a + b * (median rating of the RATED players in the same draw)   [>= 3 rated players]
  opponent formula  first rating = a + b * (the rated opponent's rating)                           [fallback]

The prediction averages the main model over 50 bell-curve percentiles of the estimate, with the spread widened x2
(tested 2026-11-30: narrower spreads were over-confident on new players). The unrated player's other inputs are the
lowest-information values seen in training: W = lowest W, days since last match = highest, 0 matches in 12 months,
trends 0, junior = the division is a junior division. Two unrated players -> 50/50.

    fit_unrated(root, store) -> dict, saved to app/data/unrated_formula.json by build_app_data.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

WIDTH = 2.0
N_POINTS = 50
MIN_RATED_IN_DRAW = 3


def _line(x, y):
    X = np.c_[np.ones(len(x)), np.asarray(x, float)]
    b = np.linalg.lstsq(X, np.asarray(y, float), rcond=None)[0]
    return float(b[0]), float(b[1]), float((np.asarray(y, float) - X @ b).std())


def new_player_matches(root, store):
    """Matches (Dec 2025 on) where a brand-new crawled player played a rated opponent, with the new player's first
    published rating afterwards (within 120 days)."""
    import sqxgb as sx
    root = Path(root)
    m = pd.read_csv(root / "squash_matches.csv", low_memory=False, parse_dates=["match_date"])
    H = store["H"]
    crawled = set(json.load(open(root / "crawl_state.json"))["done"])
    first = pd.concat([m[["winner_id", "match_date"]].set_axis(["pid", "d"], axis=1),
                       m[["loser_id", "match_date"]].set_axis(["pid", "d"], axis=1)]).groupby("pid").d.min()
    v = m[m.valid_result & (m.match_date >= "2025-12-01")]
    rows = []
    for side, other in (("winner", "loser"), ("loser", "winner")):
        s = v[v[side + "_pre"].isna() & (v[other + "_pre"] > 0) & (v[other + "_stale_days"] <= 45)]
        s = s[s[side + "_id"].isin(crawled) & (s[side + "_id"].map(first) >= pd.Timestamp("2025-12-01"))]
        for r in s.itertuples():
            h = H.get(int(getattr(r, side + "_id")))
            if h is None:
                continue
            t = int(np.datetime64(r.match_date.date(), "D").astype(np.int64))
            i = np.searchsorted(h[0], t, side="left")
            while i < len(h[0]) and h[1][i] <= 0:
                i += 1
            if i >= len(h[0]) or h[0][i] - t > 120:
                continue
            rows.append({"match_id": r.match_id, "kind": r.kind, "tournament_id": r.tournament_id,
                         "opp_rating": getattr(r, other + "_pre"), "first_rating": float(h[1][i])})
    u = pd.DataFrame(rows)
    # median pre-match rating of the rated players in the same tournament draw (tournament + division)
    dv = sx.load_divisions(root)
    t = m[m.kind == "T"].merge(dv, on="match_id", how="left")
    t["draw"] = t.tournament_id.astype(str) + "|" + t.division.fillna("")
    pr = pd.concat([t[["draw", "winner_id", "winner_pre", "winner_stale_days"]].set_axis(["draw", "pid", "r", "st"], axis=1),
                    t[["draw", "loser_id", "loser_pre", "loser_stale_days"]].set_axis(["draw", "pid", "r", "st"], axis=1)])
    pr = pr[(pr.r > 0) & (pr.st <= 45)].drop_duplicates(["draw", "pid"])
    med = pr.groupby("draw").agg(draw_median=("r", "median"), draw_rated=("pid", "size"))
    u = u.merge(t[["match_id", "draw"]], on="match_id", how="left").merge(med, on="draw", how="left")
    return u


def fit_unrated(root, store):
    u = new_player_matches(root, store)
    mo = pd.read_csv(Path(root) / "squash_model.csv", usecols=["hi_W", "lo_W", "hi_days_since_last", "lo_days_since_last"])
    a_o, b_o, s_o = _line(u.opp_rating, u.first_rating)
    d = u[(u.kind == "T") & (u.draw_rated >= MIN_RATED_IN_DRAW)]
    a_d, b_d, s_d = _line(d.draw_median, d.first_rating)
    return {"opponent": {"a": a_o, "b": b_o, "sd": s_o, "n": int(len(u))},
            "draw": {"a": a_d, "b": b_d, "sd": s_d, "n": int(len(d)), "min_rated": MIN_RATED_IN_DRAW},
            "width": WIDTH, "points": N_POINTS,
            "W": float(np.nanmin(np.r_[mo.hi_W, mo.lo_W])),
            "dsl": float(np.nanmax(np.r_[mo.hi_days_since_last, mo.lo_days_since_last])),
            "fitted_at": pd.Timestamp.now().isoformat(timespec="minutes")}


def quantiles(mu, sd, width=WIDTH, n=N_POINTS):
    from scipy.stats import norm
    return mu + width * sd * norm.ppf((np.arange(n) + 0.5) / n)


def unrated_state(rating, F, junior=0, name="Unrated"):
    return {"rating": float(rating), "W": F["W"], "n12": 0, "dsl": F["dsl"], "trend1": 0.0, "t4": 0.0, "tw": 0,
            "jrp": int(junior), "name": name}
