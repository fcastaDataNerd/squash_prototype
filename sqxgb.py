"""Squash outcome model v3 - XGBoost engine (used by model_build.ipynb and future monthly updates).

One multiclass tree model predicts the six scorelines directly:
    P(0-3), P(1-3), P(2-3), P(3-2), P(3-1), P(3-0)   (player 1's games first)
Win probability = P(3-2) + P(3-1) + P(3-0);  expected spread = sum(margin x P(score)).
So all three outputs come from one model and always agree with each other.

Symmetry: every training match is used twice (as seen from each player, scoreline mirrored), and every
prediction is the average of the two orientations (second one mirrored back). So swapping the players
mirrors the prediction exactly, and two identical players get exactly 50%.

BLINDNESS RULE for inputs: everything is known before the match, and every constant is either absent or
estimated from the model's own training months (gap_eff's tau). No hand-picked numbers from looking at test data.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

TREND_J = (1, 2, 3, 5)                        # extra trend horizons (months), besides the 4-month trend t1/t2
# v4 inputs (2026-11-29, user decision after SHAP + drop-group review): 22 inputs, no fitted constant (no tau).
# Tested vs the 45-input v3 on the same split: test score log loss +0.0012 (CI includes 0) with gap_eff, and gap + U
# ties gap_eff (+0.0000). Dropped: gap_eff, level, minW, trend windows tw, 2/3/5-month trends, match type, college /
# pro event flags, junior age groups.
BASE = ["r1", "r2", "gap", "U", "W1", "W2", "t1", "t2", "tgap", "month"]
ACTIVITY = ["dsl1", "dsl2", "n12_1", "n12_2", "dsl_gap"]
EVENT = []                                    # is_junior / female event flags dropped 2026-11-29 (user: the player's junior status is what matters)
TRENDS = ["tr1_1", "tr1_2", "tr1_gap"]
JUNIOR = ["jrp1", "jrp2"]
FEATURES = BASE + ACTIVITY + EVENT + TRENDS + JUNIOR
GROUPS = {   # used for the "drop a group and refit" test
    "ratings (r1, r2)": ["r1", "r2"],
    "reliability (W1, W2, U)": ["W1", "W2", "U"],
    "4-month trend (t1, t2, tgap)": ["t1", "t2", "tgap"],
    "1-month trend (tr1_1, tr1_2, tr1_gap)": TRENDS,
    "season (month)": ["month"],
    "activity (days since last match, matches in 12 months)": ACTIVITY,
    "junior player status (jrp1, jrp2)": JUNIOR,
}
PLAYER_INFO = ["cljr1", "cljr2", "fem1", "fem2"]   # Club Locker Adult/Junior label + gender (candidate group, 2026-11-28)
PER_PLAYER = ["dsl", "n12"] + ["tr%d" % j for j in TREND_J] + ["jrp", "jra", "cljr", "fem"]   # columns <name>_1 / <name>_2 in d
PARAMS = dict(objective="multi:softprob", num_class=6, eta=0.05, max_depth=4, min_child_weight=50, subsample=0.8,
              colsample_bytree=0.8, reg_lambda=5.0, eval_metric="mlogloss", verbosity=0, seed=1, nthread=-1)
JR_WINDOW_DAYS = 730                          # "junior player" = played a junior division in the 2 years before the match
JR_PAT = r"Junior|JCT|\bU1\d\b|Boys|Girls"
COLLEGE_PAT = r"CSA|Varsity|College|Collegiate|NCAA|University"
PRO_PAT = r"\bPro\b|PSA|Professional"
FEMALE_PAT = r"\bG(?:U\d\d)?\b|Girls|Women|Ladies|\bGU"


# ----------------------------------------------------------------------------------------------- context inputs
def load_divisions(root, refresh=False):
    """Event name + division per match, read from the cached Club Locker match lists (raw/matches/*.json, local,
    read-only). Cached to match_divisions.csv.gz; rebuilt when missing or refresh=True (~3 min)."""
    root = Path(root); out = root / "match_divisions.csv.gz"
    if out.exists() and not refresh:
        return pd.read_csv(out).fillna("")
    rows = {}
    for f in sorted(glob.glob(str(root / "raw" / "matches" / "*.json")), key=lambda p: Path(p).stat().st_mtime):
        try:
            js = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        for m in (js.get("matches") or []) if isinstance(js, dict) else []:
            mid = m.get("Matchid")
            if mid is not None:                       # newest file last -> newest text wins
                rows[mid] = (m.get("Descr") or "", m.get("DivisionDescr") or "")
    dv = pd.DataFrame([(k, *v) for k, v in rows.items()], columns=["match_id", "event", "division"])
    dv.to_csv(out, index=False)
    return dv.fillna("")


def junior_matches(root, dv):
    """Every player-appearance in a junior division (date, age group), from the full match file."""
    m = pd.read_csv(Path(root) / "squash_matches.csv", usecols=["match_id", "match_date", "winner_id", "loser_id"],
                    parse_dates=["match_date"])
    m = m[m.match_date >= "2016-01-01"].merge(dv, on="match_id", how="inner")
    age = m.division.str.extract(r"^[BG]U(\d\d)")[0].astype(float)
    jr = age.notna() | (m.event + " | " + m.division).str.contains(JR_PAT, case=False, regex=True)
    J = m[jr].assign(age=age[jr])
    return pd.concat([J[["winner_id", "match_date", "age"]].rename(columns={"winner_id": "pid"}),
                      J[["loser_id", "match_date", "age"]].rename(columns={"loser_id": "pid"})]
                     ).rename(columns={"match_date": "jdate"}).sort_values("jdate")


def junior_status(pids, match_dates, J):
    """For each (player, match date): 1 if the player appeared in a junior division in the JR_WINDOW_DAYS BEFORE the
    match day (strictly earlier days only), and the age group of that latest junior appearance (else NaN)."""
    md = pd.to_datetime(pd.Series(match_dates)).reset_index(drop=True)
    q = pd.DataFrame({"row": np.arange(len(md)), "pid": np.asarray(pids), "qdate": md - pd.Timedelta(days=1), "md": md})
    r = pd.merge_asof(q.sort_values("qdate"), J, left_on="qdate", right_on="jdate", by="pid", direction="backward").sort_values("row")
    recent = ((r.md - r.jdate).dt.days <= JR_WINDOW_DAYS).to_numpy()
    return recent.astype(int), np.where(recent, r.age.to_numpy(), np.nan)


def dataset_context(mo, root, refresh_divisions=True):
    """Columns written into squash_model.csv by build_dataset (hi / lo orientation): event text, event group flags,
    and each player's junior status. Everything is known before the match."""
    mo = mo.copy()
    dv = load_divisions(root, refresh_divisions)
    mo = mo.drop(columns=[c for c in ("event", "division") if c in mo]).merge(dv, on="match_id", how="left")
    mo[["event", "division"]] = mo[["event", "division"]].fillna("")
    t = mo.event + " | " + mo.division
    mo["junior_event_age"] = mo.division.str.extract(r"^[BG]U(\d\d)")[0].astype(float)
    jr = mo.junior_event_age.notna() | t.str.contains(JR_PAT, case=False, regex=True)
    mo["junior_event"] = jr.astype(int)
    mo["college_event"] = (t.str.contains(COLLEGE_PAT, case=False, regex=True) & ~jr).astype(int)
    mo["pro_event"] = t.str.contains(PRO_PAT, case=False, regex=True).astype(int)
    mo["female_event"] = t.str.contains(FEMALE_PAT, case=True, regex=True).astype(int)
    mo["has_event_text"] = (t != " | ").astype(int)
    J = junior_matches(root, dv)
    for s in ("hi", "lo"):
        mo[s + "_junior"], mo[s + "_junior_age"] = junior_status(mo[s + "_id"].to_numpy(), mo.match_date, J)
    return mo


DATASET_CONTEXT = ["event", "division", "junior_event", "junior_event_age", "college_event", "pro_event", "female_event",
                   "has_event_text", "hi_junior", "lo_junior", "hi_junior_age", "lo_junior_age"]


def add_context(d, root, refresh_divisions=False):
    """Context inputs (see _context_core) + Club Locker player info: cljr_k = Club Locker's Adult/Junior label
    (1 = Junior; it is TODAY's label - a Junior today was a junior for every match in the data), fem_k = 1 female /
    0 male. Blank (NaN) when unknown or when the dataset has no player-info columns."""
    d = _context_core(d, root, refresh_divisions)
    has = all(c in d for c in ("hi_cl_junior", "lo_cl_junior", "hi_female", "lo_female"))
    h1 = (d.id1 == d.hi_id).to_numpy()
    for s, (a, b) in (("1", ("hi", "lo")), ("2", ("lo", "hi"))):
        for new, col in (("cljr", "cl_junior"), ("fem", "female")):
            d["%s_%s" % (new, s)] = (np.where(h1, d["%s_%s" % (a, col)], d["%s_%s" % (b, col)]).astype(float)
                                     if has else np.nan)
    return d


def _context_core(d, root, refresh_divisions=False):
    """Adds the context inputs to a prepared match table (sqmodel.prepare), oriented to player 1 / player 2:
    activity (dsl_k, n12_k), extra trend horizons (trJ_k), event group (is_junior, ev_age, is_college, is_pro_event,
    female), junior player status (jrp_k = played a junior division in the 730 days BEFORE the match day, jra_k =
    youngest-recent age group). All known before the match.
    If squash_model.csv already carries these columns (build_dataset, 2026-11-28 on), they are used as they are -
    nothing is recomputed here."""
    d = d.copy()
    if all(c in d for c in DATASET_CONTEXT):
        h1 = (d.id1 == d.hi_id).to_numpy()
        for s, (a, b) in (("1", ("hi", "lo")), ("2", ("lo", "hi"))):
            pick = lambda c: np.where(h1, d["%s_%s" % (a, c)], d["%s_%s" % (b, c)]).astype(float)
            d["dsl_" + s], d["n12_" + s] = pick("days_since_last"), pick("n12")
            for j in TREND_J:
                d["tr%d_%s" % (j, s)] = pick("trend%d" % j)
            d["jrp_" + s], d["jra_" + s] = pick("junior"), pick("junior_age")
        d[["event", "division"]] = d[["event", "division"]].fillna("")
        d["ev_age"] = d.junior_event_age.astype(float)
        for new, old in [("is_junior", "junior_event"), ("is_college", "college_event"), ("is_pro_event", "pro_event"),
                         ("female", "female_event"), ("has_event_text", "has_event_text")]:
            d[new] = d[old].astype(float)
        return d
    h1 = (d.id1 == d.hi_id).to_numpy()
    for s, (a, b) in (("1", ("hi", "lo")), ("2", ("lo", "hi"))):
        pick = lambda c: np.where(h1, d["%s_%s" % (a, c)], d["%s_%s" % (b, c)]).astype(float)
        d["dsl_" + s], d["n12_" + s] = pick("days_since_last"), pick("n12")
        for j in TREND_J:
            d["tr%d_%s" % (j, s)] = pick("trend%d" % j)
    dv = load_divisions(root, refresh_divisions)
    d = d.merge(dv, on="match_id", how="left")
    d[["event", "division"]] = d[["event", "division"]].fillna("")
    t = d.event + " | " + d.division
    d["ev_age"] = d.division.str.extract(r"^[BG]U(\d\d)")[0].astype(float)
    jr = d.ev_age.notna() | t.str.contains(JR_PAT, case=False, regex=True)
    d["is_junior"] = jr.astype(float)
    d["is_college"] = (t.str.contains(COLLEGE_PAT, case=False, regex=True) & ~jr).astype(float)
    d["is_pro_event"] = t.str.contains(PRO_PAT, case=False, regex=True).astype(float)
    d["female"] = t.str.contains(FEMALE_PAT, case=True, regex=True).astype(float)
    J = junior_matches(root, dv)
    for s in ("1", "2"):
        q = pd.DataFrame({"row": np.arange(len(d)), "pid": d["id" + s].to_numpy(),
                          "qdate": d.match_date - pd.Timedelta(days=1), "md": d.match_date})
        r = pd.merge_asof(q.sort_values("qdate"), J, left_on="qdate", right_on="jdate", by="pid", direction="backward").sort_values("row")
        recent = ((r.md - r.jdate).dt.days <= JR_WINDOW_DAYS).to_numpy()
        d["jrp_" + s] = recent.astype(float)
        d["jra_" + s] = np.where(recent, r.age.to_numpy(), np.nan)
    d["has_event_text"] = (t != " | ").astype(float)
    return d


# ----------------------------------------------------------------------------------------------- features
def tau_from_training(A_train):
    """tau for gap_eff = the 6-parameter regression's flattening, fitted on the TRAINING months only."""
    import sqmodel
    return float(sqmodel.fit(A_train)["th"][2])


def build(r1, r2, W1, W2, t1, t2, tw1, tw2, month, tau, p1=None, p2=None, mt=None):
    """Feature table. Base inputs as arrays; p1 / p2 = dict of per-player context (PER_PLAYER names) for player 1 / 2;
    mt = dict of match context (kind, is_junior, ev_age, is_college, is_pro_event, female). Missing context -> NaN
    (XGBoost routes missing values natively)."""
    X = pd.DataFrame({"r1": r1, "r2": r2, "W1": W1, "W2": W2, "t1": t1, "t2": t2, "tw1": tw1, "tw2": tw2,
                      "month": month}).astype(float).reset_index(drop=True)
    n = len(X)
    X["gap"] = X.r1 - X.r2
    X["level"] = (X.r1 + X.r2) / 2
    X["tgap"] = X.t1 - X.t2
    X["U"] = 1 / (X.W1 + 1) + 1 / (X.W2 + 1)          # gap uncertainty: each rating's noise ~ 1/(matches + 1), the two add
    X["minW"] = np.minimum(X.W1, X.W2)
    if tau is not None:
        X["gap_eff"] = X.gap / np.sqrt(1 + tau * X.U)  # archived v3 input (gap shrunk for uncertainty)
    g = lambda dct, k: np.asarray(dct[k], float) if dct is not None and k in dct else np.full(n, np.nan)
    X["dsl1"], X["dsl2"] = g(p1, "dsl"), g(p2, "dsl")
    X["n12_1"], X["n12_2"] = g(p1, "n12"), g(p2, "n12")
    X["dsl_gap"] = X.dsl1 - X.dsl2
    kind = np.asarray(mt["kind"]) if mt is not None and "kind" in mt else np.full(n, "")
    for k in "TLBI":
        X["type_" + k] = (kind == k).astype(float)
    for c in ("is_junior", "is_college", "is_pro_event", "female"):
        X[c] = g(mt, c)
    X["jr_age"] = g(mt, "ev_age")
    for j in TREND_J:
        X["tr%d_1" % j], X["tr%d_2" % j] = g(p1, "tr%d" % j), g(p2, "tr%d" % j)
        X["tr%d_gap" % j] = X["tr%d_1" % j] - X["tr%d_2" % j]
    X["jrp1"], X["jrp2"] = g(p1, "jrp"), g(p2, "jrp")
    X["jra1"], X["jra2"] = g(p1, "jra"), g(p2, "jra")
    X["cljr1"], X["cljr2"] = g(p1, "cljr"), g(p2, "cljr")
    X["fem1"], X["fem2"] = g(p1, "fem"), g(p2, "fem")
    return X[FEATURES]


# Every model input -> its column in squash_model.csv. "player": hi_<col> / lo_<col>, given to player 1 / player 2;
# "diff": a hi-minus-lo column, sign flipped when player 1 is the lower-rated player; "match": same for both sides.
# gap_eff is the only input not in the file: gap / sqrt(1 + tau U), tau fitted on each model's own training months.
MODEL_INPUTS = [
    ("r1, r2", "player", "rating", "pre-match rating"),
    ("gap", "diff", "gap", "rating gap"),
    ("level", "match", "level", "average rating"),
    ("W1, W2", "player", "W", "recency-weighted matches behind the rating"),
    ("U", "match", "U", "1/(W1+1) + 1/(W2+1)"),
    ("minW", "match", "minW", "min(W1, W2)"),
    ("gap_eff", "computed", "gap, U", "gap / sqrt(1 + tau U); tau fitted on the model's training months (not stored: it changes with the training window)"),
    ("t1, t2", "player", "t4", "main trend (4-month, else longest shorter window, else 0)"),
    ("tgap", "diff", "trend_gap", "t1 - t2"),
    ("tw1, tw2", "player", "tw", "trend window used (0-4)"),
    ("month", "match", "cal_month", "calendar month"),
    ("dsl1, dsl2", "player", "days_since_last", "days since last counted match"),
    ("n12_1, n12_2", "player", "n12", "counted matches in the 12 months before"),
    ("dsl_gap", "diff", "days_since_last_gap", "dsl1 - dsl2"),
    ("type_T", "match", "type_T", "tournament"), ("type_L", "match", "type_L", "league"),
    ("type_B", "match", "type_B", "box"), ("type_I", "match", "type_I", "imported event"),
    ("is_junior", "match", "junior_event", "junior event / division"),
    ("jr_age", "match", "junior_event_age", "age group of the junior division"),
    ("is_college", "match", "college_event", "college event"),
    ("is_pro_event", "match", "pro_event", "pro / PSA event"),
    ("female", "match", "female_event", "girls' / women's event"),
] + [x for j in TREND_J for x in (("tr%d_1, tr%d_2" % (j, j), "player", "trend%d" % j, "%d-month rating change" % j),
                                  ("tr%d_gap" % j, "diff", "trend%d_gap" % j, "tr%d_1 - tr%d_2" % (j, j)))] + [
    ("jrp1, jrp2", "player", "junior", "JUNIOR player: played a junior division in the 730 days before the match"),
    ("jra1, jra2", "player", "junior_age", "age group of that player's latest junior division"),
]


def model_input_sheet():
    """Model inputs actually used (FEATURES) -> their squash_model.csv columns."""
    rows = []
    for feat, kind, col, desc in MODEL_INPUTS:
        if not any(f.strip() in FEATURES for f in feat.split(",")):
            continue
        src = {"player": "hi_%s / lo_%s" % (col, col), "diff": "%s (sign flips with orientation)" % col,
               "match": col, "computed": "computed from " + col}[kind]
        rows.append({"kind": kind, "model input": feat, "column(s) in squash_model": src, "meaning": desc})
    return pd.DataFrame(rows)


def features(d, tau=None, swap=False, bump1=0.0):
    """Model inputs read DIRECTLY from the squash_model.csv columns (see MODEL_INPUTS), oriented to player 1 / 2.
    d = sqmodel.prepare(...) output (id1 / hi_id tell the orientation). swap=True = seen from player 2.
    bump1 = add this to player 1's rating (monotonicity check only; gap / level / gap_eff follow)."""
    o = (d.id1 == d.hi_id).to_numpy() ^ bool(swap)          # True -> player 1 is the higher-rated player
    p1 = lambda c: np.where(o, d["hi_" + c], d["lo_" + c]).astype(float)
    p2 = lambda c: np.where(o, d["lo_" + c], d["hi_" + c]).astype(float)
    df = lambda c: np.where(o, d[c], -d[c]).astype(float)
    X = pd.DataFrame(index=range(len(d)))
    for feat, kind, col, _ in MODEL_INPUTS:
        names = [f.strip() for f in feat.split(",")]
        if kind == "player":
            X[names[0]], X[names[1]] = p1(col), p2(col)
        elif kind == "diff":
            X[names[0]] = df(col)
        elif kind == "match":
            X[names[0]] = d[col].to_numpy(float)
    if bump1:                                                 # the match's player 1 is in slot 2 when swap=True
        if swap:
            X["r2"] = X.r2 + bump1
        else:
            X["r1"] = X.r1 + bump1
        X["gap"] = X.r1 - X.r2
        X["level"] = (X.r1 + X.r2) / 2
    if tau is not None:                                       # only for the archived v3 inputs
        X["gap_eff"] = X.gap / np.sqrt(1 + tau * X.U)
    return X[FEATURES]


def both(d, tau=None, bump1=0.0):
    return features(d, tau, False, bump1), features(d, tau, True, bump1)


def as_identical(d):
    """Copy of d where player 2 is an exact copy of player 1 (for the 'identical players get 50%' check)."""
    e = d.copy()
    for feat, kind, col, _ in MODEL_INPUTS:
        if kind == "player":
            e["lo_" + col] = e["hi_" + col]
        elif kind == "diff":
            e[col] = np.where(e[col].isna(), np.nan, 0.0)
    e["U"] = 2 / (e.hi_W + 1)
    e["minW"] = e.hi_W
    e["level"] = e.hi_rating
    return e


# ----------------------------------------------------------------------------------------------- train / predict
def train(X1, X2, y, month, params=PARAMS, rounds=None, feats=FEATURES, max_rounds=3000, patience=50):
    """Train on both orientations. If rounds is None, the number of trees is chosen by early stopping on the
    LAST training month (held out), then the model is refit on all training months with that many trees.
    month: Period array, one per match. Returns (booster, rounds, curve)."""
    X = pd.concat([X1[feats], X2[feats]], ignore_index=True)
    Y = np.r_[y, 5 - np.asarray(y)]
    curve = None
    if rounds is None:
        last = np.asarray(month == month.max()); inner = np.r_[last, last]
        if inner.all() or not inner.any():
            rounds = 300
        else:
            ev = {}
            bst = xgb.train(params, xgb.DMatrix(X[~inner], Y[~inner]), max_rounds,
                            evals=[(xgb.DMatrix(X[~inner], Y[~inner]), "train"), (xgb.DMatrix(X[inner], Y[inner]), "heldout")],
                            early_stopping_rounds=patience, verbose_eval=False, evals_result=ev)
            rounds = max(bst.best_iteration + 1, 20)
            curve = {"training months": ev["train"], "held-out last training month": ev["heldout"]}
    return xgb.train(params, xgb.DMatrix(X, Y), rounds), rounds, curve


def predict(bst, X1, X2, feats=FEATURES):
    """Six scoreline probabilities (player 1's view), averaged over both orientations."""
    p1 = bst.predict(xgb.DMatrix(X1[feats]))
    p2 = bst.predict(xgb.DMatrix(X2[feats]))[:, ::-1]
    P = 0.5 * (p1 + p2)
    return np.clip(P / P.sum(1, keepdims=True), 1e-12, 1)
