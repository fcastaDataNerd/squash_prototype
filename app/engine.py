"""Prototype engine: a player's model inputs as of any date, and match predictions for any two players.

Every input is computed exactly as build_dataset.py computes it for a real match:
  rating      latest month-end rating dated strictly before the match day
  W, n12, dsl counted as of that rating date (reliability.py)
  trends      rating change over k months ending at that rating date (k = 1..5); t4 = 4-month trend,
              else the longest shorter window, else 0
  jrp         played a junior division in the 730 days before the match day
check_against_dataset() confirms this reproduces squash_model.csv.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

try:
    APP = Path(__file__).resolve().parent
except NameError:
    APP = Path.cwd()
ROOT = APP.parent
DATA = APP / "data"

import sys
sys.path.insert(0, str(ROOT))
import reliability as rel          # noqa: E402
import sqxgb as sx                 # noqa: E402

SCORES = ["0-3", "1-3", "2-3", "3-2", "3-1", "3-0"]       # player 1's view
MARGIN = np.array([-3, -2, -1, 1, 2, 3], float)
GAMES_WON = np.array([0, 1, 2, 3, 3, 3], float)
GAMES_LOST = np.array([3, 3, 3, 2, 1, 0], float)
MAX_STALE_DAYS = 45
JR_WINDOW_DAYS = sx.JR_WINDOW_DAYS


def day(x):
    return int(np.datetime64(pd.Timestamp(x).date(), "D").astype(np.int64))


class Engine:
    def __init__(self, store=None):
        if store is None:
            store = pickle.load(open(DATA / "store.pkl", "rb"))
        self.names = store["names"]            # {pid: name}
        self.H = store["H"]                    # {pid: (rating days int64 sorted, ratings float)}
        self.hist = store["hist"]              # {pid: (match days, entry days)} counted matches
        self.J = store["J"]                    # {pid: (junior appearance days sorted, age groups)}
        import xgboost as xgb
        self.bst = xgb.Booster()
        self.bst.load_model(str(ROOT / "final_model_xgb.json"))
        import json
        self.meta = json.load(open(ROOT / "final_model_xgb_meta.json"))
        self.feats = self.meta["features"]

    # ------------------------------------------------------------------ one player's inputs
    def state(self, pid, when):
        """Model inputs for player pid in a match played on `when`. None if no usable rating."""
        t = day(when)
        h = self.H.get(int(pid))
        if h is None:
            return None
        i = np.searchsorted(h[0], t, side="left") - 1        # strictly before the match day
        if i < 0:
            return None
        rd, r = int(h[0][i]), float(h[1][i])
        if r <= 0:
            return None
        W, n12, since = rel.reliability(self.hist, [int(pid)], [np.datetime64(rd, "D")])
        tr = {}
        for k in range(1, 6):
            j = np.searchsorted(h[0], rd - (30 * k - 10), side="right") - 1
            tr[k] = round(r - float(h[1][j]), 4) if (j >= 0 and h[0][j] >= rd - (30 * k + 40)) else np.nan
        t4, tw = 0.0, 0
        for k in range(1, 5):
            if not np.isnan(tr[k]):
                t4, tw = tr[k], k
        jd = self.J.get(int(pid))
        jrp, jra = 0, np.nan
        if jd is not None:
            q = np.searchsorted(jd[0], t - 1, side="right") - 1      # appearances on earlier days only
            if q >= 0 and (t - jd[0][q]) <= JR_WINDOW_DAYS:
                jrp, jra = 1, jd[1][q]
        return {"pid": int(pid), "name": self.names.get(int(pid), str(pid)), "rating": r,
                "rating_date": pd.Timestamp(np.datetime64(rd, "D")), "stale_days": t - rd,
                "W": float(W[0]), "n12": int(n12[0]), "dsl": float(since[0]),
                **{"trend%d" % k: tr[k] for k in range(1, 6)}, "t4": t4, "tw": tw, "jrp": jrp, "jra": jra}

    # ------------------------------------------------------------------ features + prediction
    def _X(self, a, b, month):
        return pd.DataFrame({
            "r1": [a["rating"]], "r2": [b["rating"]], "gap": [a["rating"] - b["rating"]],
            "U": [1 / (a["W"] + 1) + 1 / (b["W"] + 1)], "W1": [a["W"]], "W2": [b["W"]],
            "t1": [a["t4"]], "t2": [b["t4"]], "tgap": [a["t4"] - b["t4"]], "month": [month],
            "dsl1": [a["dsl"]], "dsl2": [b["dsl"]], "n12_1": [a["n12"]], "n12_2": [b["n12"]],
            "dsl_gap": [a["dsl"] - b["dsl"]], "tr1_1": [a["trend1"]], "tr1_2": [b["trend1"]],
            "tr1_gap": [a["trend1"] - b["trend1"]], "jrp1": [a["jrp"]], "jrp2": [b["jrp"]]}).astype(float)

    def predict_states(self, pairs, month):
        """pairs = [(state_a, state_b)] -> (n, 6) scoreline probabilities from player a's view."""
        if not pairs:
            return np.zeros((0, 6))
        X1 = pd.concat([self._X(a, b, month) for a, b in pairs], ignore_index=True)
        X2 = pd.concat([self._X(b, a, month) for a, b in pairs], ignore_index=True)
        return sx.predict(self.bst, X1, X2, self.feats)

    def predict(self, pid_a, pid_b, when):
        a, b = self.state(pid_a, when), self.state(pid_b, when)
        if a is None or b is None:
            return None, a, b
        return self.predict_states([(a, b)], pd.Timestamp(when).month)[0], a, b


def summarize(P):
    """Expected win %, games won/lost and game margin from (n, 6) probabilities (player 1's view)."""
    P = np.atleast_2d(P)
    return {"win": P[:, 3:].sum(1), "games_won": P @ GAMES_WON, "games_lost": P @ GAMES_LOST, "margin": P @ MARGIN,
            "likely": np.array(SCORES)[P.argmax(1)]}


def check_against_dataset(eng, n=3000, seed=0):
    """Recompute the inputs of n random squash_model.csv rows with the engine; report the largest differences."""
    mo = pd.read_csv(ROOT / "squash_model.csv", parse_dates=["match_date"])
    s = mo.sample(min(n, len(mo)), random_state=seed)
    cols = {"rating": "rating", "W": "W", "n12": "n12", "dsl": "days_since_last", "trend1": "trend1",
            "t4": "t4", "jrp": "junior"}
    diffs = {k: [] for k in cols}
    for _, r in s.iterrows():
        for side in ("hi", "lo"):
            st = eng.state(r[side + "_id"], r.match_date)
            for k, c in cols.items():
                v = r["%s_%s" % (side, c)]
                diffs[k].append(np.nan if st is None else (0.0 if (pd.isna(v) and pd.isna(st[k])) else abs(float(st[k]) - float(v))))
    return pd.DataFrame({k: {"max abs diff": np.nanmax(v), "share exact (<1e-3)": np.mean(np.array(v) < 1e-3),
                             "missing state": np.mean(np.isnan(v))} for k, v in diffs.items()}).T
