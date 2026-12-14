"""Squash outcome model - shared engine (used by model_build.ipynb and future monthly updates).

Model (symmetric ordered logit, 6 parameters):
    eta = g (beta1 + beta2 L) / sqrt(1 + tau U) + delta R
    P(y <= k) = logistic(c_k - eta),  c = (-(a+b), -a, 0, a, a+b)
Inputs: g = r1 - r2, L = (r1 + r2)/2 - 4, U = 1/(W1+1) + 1/(W2+1), R = trend1 - trend2.
Parameter vector: [beta1, beta2, tau, delta, <extras...>, log a, log b].
Candidate (monitored, not in the model): "trend decay" makes the trend weight delta * exp(-lambda U), lambda >= 0.
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from statsmodels.tools.numdiff import approx_hess3

CORE = ["beta1 (gap slope at L=0)", "beta2 (slope per level)", "tau (flattening)", "delta (trend)"]
SHORT = ["beta1", "beta2", "tau", "delta", "log_a", "log_b"]
NC = len(CORE)          # number of core (eta) parameters before extras and cut points
OUT = np.array([-3, -2, -1, 1, 2, 3])
SCORES = ["0-3", "1-3", "2-3", "3-2", "3-1", "3-0"]
TREND_MONTHS = 4
SEED = 2026

# ----------------------------------------------------------------------------------------------- data
def data_checks(d):
    """Re-verify every cleaning rule on the final modelling file. Returns a table (check, count, pass)."""
    pair = d[["hi_id", "lo_id"]].min(1).astype(str) + "_" + d[["hi_id", "lo_id"]].max(1).astype(str)
    games_ok = ((d.hi_games == 3) & d.lo_games.between(0, 2)) | ((d.lo_games == 3) & d.hi_games.between(0, 2))
    per_pair_day = d.groupby([pair, d.match_date]).size()
    R = d[["hi_rating", "lo_rating"]]
    rows = [
        ("rows", len(d), True),
        ("duplicate match_id", int(d.match_id.duplicated().sum()), d.match_id.duplicated().sum() == 0),
        ("player listed against themself", int((d.hi_id == d.lo_id).sum()), (d.hi_id == d.lo_id).sum() == 0),
        ("invalid scorelines (winner must have 3, loser 0-2)", int((~games_ok).sum()), games_ok.all()),
        ("match types outside T/L/B/I", int((~d.kind.isin(list("TLBI"))).sum()), d.kind.isin(list("TLBI")).all()),
        ("ratings <= 0 or > 9 (world #1 is ~8.2)", int(((R <= 0) | (R > 9)).any(axis=1).sum()), ((R > 0) & (R <= 9)).all().all()),
        ("hi_rating < lo_rating (labelling)", int((d.hi_rating < d.lo_rating).sum()), (d.hi_rating >= d.lo_rating).all()),
        ("LEAKAGE: rating dated on/after the match", int(((d.hi_pre_date >= d.match_date) | (d.lo_pre_date >= d.match_date)).sum()),
         ((d.hi_pre_date < d.match_date) & (d.lo_pre_date < d.match_date)).all()),
        ("ratings older than 45 days", int((d[["hi_stale_days", "lo_stale_days"]] > 45).any(axis=1).sum()),
         (d[["hi_stale_days", "lo_stale_days"]] <= 45).all().all()),
        ("missing W (reliability)", int(d[["hi_W", "lo_W"]].isna().any(axis=1).sum()), d[["hi_W", "lo_W"]].notna().all().all()),
        ("negative W", int((d[["hi_W", "lo_W"]] < 0).any(axis=1).sum()), (d[["hi_W", "lo_W"]] >= 0).all().all()),
        ("pair-days with > 3 matches (spam)", int((per_pair_day > 3).sum()), (per_pair_day <= 3).all()),
        ("hi_won consistent with games", int((d.hi_won != (d.hi_games == 3).astype(int)).sum()), (d.hi_won == (d.hi_games == 3)).all()),
    ]
    return pd.DataFrame(rows, columns=["check", "count", "pass"])


def trend_upto(d, side, k=TREND_MONTHS):
    """k-month trend, else the longest shorter window available, else 0; also returns the window used (0-k)."""
    t = pd.Series(np.nan, index=d.index)
    w = pd.Series(0, index=d.index)
    for j in range(1, k + 1):
        v = d["%s_trend%d" % (side, j)]
        t = t.where(v.isna(), v)
        w = w.where(v.isna(), j)
    return t.fillna(0.0), w


def prepare(d, seed=SEED):
    """Random 50/50 orientation (fixed seed) and per-side columns name1/name2, rating1/rating2, ..."""
    d = d.copy()
    d["pair"] = d[["hi_id", "lo_id"]].min(1).astype(str) + "_" + d[["hi_id", "lo_id"]].max(1).astype(str)
    if not all(c in d for c in ("hi_t4", "hi_tw", "lo_t4", "lo_tw")):     # written by build_dataset since 2026-11-28
        d["hi_t4"], d["hi_tw"] = trend_upto(d, "hi")
        d["lo_t4"], d["lo_tw"] = trend_upto(d, "lo")
    flip = np.random.default_rng(seed).random(len(d)) < 0.5          # True -> player 1 is the higher-rated player
    for c in ["id", "name", "rating", "W", "t4", "tw", "games", "days_since_last", "n12"]:
        d[c + "1"] = np.where(flip, d["hi_" + c], d["lo_" + c])
        d[c + "2"] = np.where(flip, d["lo_" + c], d["hi_" + c])
    d["margin"] = d.games1 - d.games2
    d["y"] = d.margin.map({-3: 0, -2: 1, -1: 2, 1: 3, 2: 4, 3: 5}).astype(int)
    d["win"] = (d.margin > 0).astype(int)
    d["month"] = d.match_date.dt.to_period("M")
    return d


def arrays(df):
    """Model inputs as numpy arrays (plus extra columns used only for candidate terms)."""
    fb1, fb2 = df.tw1.between(1, TREND_MONTHS - 1).astype(float), df.tw2.between(1, TREND_MONTHS - 1).astype(float)
    inact1, inact2 = np.log1p(df.days_since_last1.astype(float).fillna(365)), np.log1p(df.days_since_last2.astype(float).fillna(365))
    A = {"g": df.rating1 - df.rating2, "L": (df.rating1 + df.rating2) / 2 - 4,
         "U": 1 / (df.W1 + 1) + 1 / (df.W2 + 1), "R": df.t41 - df.t42,
         "T": 1 / (df.W1 + 1) - 1 / (df.W2 + 1), "Rfb": df.t41 * fb1 - df.t42 * fb2,
         "INACT": inact1 - inact2, "N12": np.log1p(df.n121.astype(float)) - np.log1p(df.n122.astype(float))}
    A = {k: np.asarray(v, float) for k, v in A.items()}
    return A | {"y": df.y.to_numpy(int), "win": df.win.to_numpy(int), "margin": df.margin.to_numpy(float)}


def subset(A, mask):
    return {k: v[mask] for k, v in A.items()}


def split_months(d, n_test_months):
    """Train = all but the last n full calendar months present; test = the last n months."""
    months = sorted(d.month.unique())
    test_start = months[-n_test_months]
    return test_start, months

# ----------------------------------------------------------------------------------------------- model
EXTRAS = {   # name: (where, column). "num" multiplies g inside the flattened part; "add" shifts eta sideways
    "gap^3": ("num", lambda A: A["g"] ** 2),
    "L^2 in slope": ("num", lambda A: A["L"] ** 2),
    "tilt T": ("add", lambda A: A["T"]),
    "trend^3": ("add", lambda A: A["R"] ** 3),
    "trend x L": ("add", lambda A: A["R"] * A["L"]),
    "fallback-trend own delta": ("add", lambda A: A["Rfb"]),
    "inactivity gap": ("add", lambda A: A["INACT"]),
    "match-count gap (n12)": ("add", lambda A: A["N12"]),
    "trend decay": ("decay", None),         # trend weight delta * exp(-lambda U), lambda >= 0 (never negative)
}


def eta(th, A, extras=()):
    b1, b2, tau, delta = th[:NC]
    slope, add, lam = b1 + b2 * A["L"], 0.0, 0.0
    for t, x in zip(th[NC:NC + len(extras)], extras):
        where, f = EXTRAS[x]
        if where == "num":
            slope = slope + t * f(A)
        elif where == "decay":
            lam = t
        else:
            add = add + t * f(A)
    return A["g"] * slope / np.sqrt(1 + tau * A["U"]) + delta * np.exp(-lam * A["U"]) * A["R"] + add


def cutpoints(th, nx=0, free=False):
    c = th[NC + nx:]
    if free:
        return np.concatenate([[c[0]], c[0] + np.cumsum(np.exp(c[1:]))])
    a, b = np.exp(c[:2])
    return np.array([-(a + b), -a, 0.0, a, a + b])


def probs6(th, A, extras=(), free=False, link="logit"):
    e = eta(th, A, extras)
    cdf = expit if link == "logit" else stats.norm.cdf
    F = cdf(cutpoints(th, len(extras), free)[None, :] - e[:, None])
    F = np.hstack([np.zeros((len(e), 1)), F, np.ones((len(e), 1))])
    return np.clip(np.diff(F, axis=1), 1e-12, 1)


def ll_obs(th, A, **kw):
    return np.log(probs6(th, A, **kw)[np.arange(len(A["y"])), A["y"]])


def fit(A, extras=(), free=False, link="logit", fix=(), x0=None, se=False, df=None):
    """Maximum likelihood. extras: candidate terms; fix: core parameters held at 0 (by name prefix,
    e.g. "delta"); free: 5 free cut points instead of mirrored a, b."""
    extras = tuple(extras)
    nx = len(extras)
    names = CORE + list(extras) + (["cut 1", "log inc 2", "log inc 3", "log inc 4", "log inc 5"] if free else ["log a", "log b"])
    x = np.zeros(len(names))
    x[:NC] = [6.5 if link == "logit" else 3.8, 0.0, 3.0, 2.0]
    x[NC + nx:] = [-1.6, 0.0, np.log(0.6), np.log(0.6), 0.0] if free else np.log([0.6, 1.0])
    if x0 is not None:
        x0 = np.asarray(x0, float)
        if len(x0) == NC + 2 and nx and not free:     # core-model start -> insert zeros for the extras
            x0 = np.r_[x0[:NC], np.zeros(nx), x0[NC:]]
        if len(x0) == len(x):
            x = x0.copy()
    bounds = [(None, None)] * len(names)
    bounds[2] = (-0.49, None)                         # keeps 1 + tau*U > 0 (U <= 2)
    for j, x_ in enumerate(extras):
        if EXTRAS[x_][0] == "decay":                  # lambda >= 0: trend weight only decays with uncertainty
            bounds[NC + j] = (0.0, None)
            if x0 is None or x[NC + j] == 0:
                x[NC + j] = 10.0
    fixed = [CORE.index(c) for c in CORE if any(c.startswith(f) for f in fix)]
    for i in fixed:
        x[i], bounds[i] = 0.0, (0.0, 0.0)
    kw = dict(extras=extras, free=free, link=link)
    r = minimize(lambda t: -ll_obs(t, A, **kw).mean(), x, method="L-BFGS-B", bounds=bounds,
                 options=dict(maxiter=5000, ftol=1e-12, gtol=1e-8))
    th = r.x
    out = dict(th=th, names=names, llf=ll_obs(th, A, **kw).sum(), k=len(th) - len(fixed), kw=kw, ok=bool(r.success), fixed=fixed)
    if se:
        out |= sandwich(th, A, kw, fixed, df, names)
    return out


def predict(f, A):
    return probs6(f["th"], A, **f["kw"])


def sandwich(th, A, kw, fixed, df, names):
    """Plain (inverse Hessian) and two-way clustered (player 1 x player 2) standard errors."""
    free_i = [i for i in range(len(th)) if i not in fixed]

    def full(v):
        t = th.copy(); t[free_i] = v; return t
    H = approx_hess3(th[free_i], lambda v: -ll_obs(full(v), A, **kw).sum())
    Hi = np.linalg.inv(H)
    eps = 1e-5
    S = np.column_stack([(ll_obs(full(th[free_i] + eps * e), A, **kw) - ll_obs(full(th[free_i] - eps * e), A, **kw)) / (2 * eps)
                         for e in np.eye(len(free_i))])
    meat = lambda g: (lambda s: s.T @ s)(pd.DataFrame(S).groupby(np.asarray(g)).sum().to_numpy())
    V1, V2, V12 = Hi @ meat(df.id1) @ Hi, Hi @ meat(df.id2) @ Hi, Hi @ meat(df.pair) @ Hi
    V = V1 + V2 - V12
    if np.any(np.diag(V) <= 0):
        V = np.maximum(V1, V2)
    se_c, se_p = np.full(len(th), np.nan), np.full(len(th), np.nan)
    se_c[free_i], se_p[free_i] = np.sqrt(np.diag(V)), np.sqrt(np.diag(Hi))
    tab = pd.DataFrame({"coef": th, "se (two-way clustered)": se_c, "z": th / se_c,
                        "p-value": 2 * stats.norm.sf(np.abs(th / se_c)), "se (plain)": se_p}, index=names)
    return dict(tab=tab, V=V, H=H, free_i=free_i)


# comparison models (all special cases of the same code)
SPEC = {"gap only": dict(fix=("beta2", "tau", "delta")),
        "model D": dict(extras=("L^2 in slope", "tilt T"), fix=("delta",)),
        "final": dict()}

# ----------------------------------------------------------------------------------------------- metrics
def win_metrics(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    if np.unique(p).size < 10:
        ece = abs(p.mean() - np.mean(y))
    else:
        q = pd.qcut(p, 10, labels=False, duplicates="drop")
        t = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q")[["p", "y"]].agg(["mean", "size"])
        ece = float((t[("p", "size")] * (t[("p", "mean")] - t[("y", "mean")]).abs()).sum() / len(p))
    return {"win log loss": -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)), "win Brier": np.mean((p - y) ** 2),
            "win accuracy": np.mean((p > 0.5) == (y == 1)), "win AUC": roc_auc_score(y, p) if np.unique(p).size > 1 else 0.5,
            "win calib error": ece}


def score_metrics(P, y, margin):
    n = len(y)
    obs = np.zeros_like(P); obs[np.arange(n), y] = 1
    em = P @ OUT
    return {"score log loss": -np.mean(np.log(P[np.arange(n), y])),
            "score RPS": np.mean(np.sum((np.cumsum(P, 1) - np.cumsum(obs, 1))[:, :5] ** 2, 1) / 5),
            "score top-pick acc": np.mean(P.argmax(1) == y),
            "margin RMSE": np.sqrt(np.mean((em - margin) ** 2)), "margin MAE": np.mean(np.abs(em - margin))}


def all_metrics(P, A):
    return win_metrics(P[:, 3:].sum(1), A["win"]) | score_metrics(P, A["y"], A["margin"])


def per_match(P, A):
    pw = np.clip(P[:, 3:].sum(1), 1e-9, 1 - 1e-9)
    return {"score log loss": -np.log(P[np.arange(len(P)), A["y"]]),
            "win log loss": -(A["win"] * np.log(pw) + (1 - A["win"]) * np.log(1 - pw)),
            "margin MAE": np.abs(P @ OUT - A["margin"])}


def paired_ci(diff, n_boot=2000, seed=7):
    idx = np.random.default_rng(seed).integers(0, len(diff), (n_boot, len(diff)))
    bs = diff[idx].mean(1)
    return diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fav_view(P, A):
    """Predicted and actual win of the higher-rated player."""
    fav = A["g"] >= 0
    pw = P[:, 3:].sum(1)
    return np.where(fav, pw, 1 - pw), np.where(fav, A["win"], 1 - A["win"])


def psi(x_tr, x_te, bins=10):
    """Population stability index: < 0.1 no shift, 0.1-0.25 moderate, > 0.25 large."""
    edges = np.unique(np.percentile(x_tr, np.linspace(0, 100, bins + 1)))
    if len(edges) < 3:
        return np.nan
    e_ = np.clip(np.histogram(x_tr, edges)[0] / len(x_tr), 1e-4, None)
    a_ = np.clip(np.histogram(np.clip(x_te, edges[0], edges[-1]), edges)[0] / len(x_te), 1e-4, None)
    return float(np.sum((a_ - e_) * np.log(a_ / e_)))
