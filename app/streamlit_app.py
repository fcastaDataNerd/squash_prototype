"""Squash match analytics - prototype.

    streamlit run app/streamlit_app.py

Data: app/data (built by app/build_app_data.py from the local dataset - the app makes no API calls).
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v2   # noqa: F401  (the clickable bracket)

try:
    APP = Path(__file__).resolve().parent
except NameError:
    APP = Path.cwd()
import sys
sys.path.insert(0, str(APP))
from engine import DATA, MARGIN, SCORES, Engine, summarize   # noqa: E402
from unrated import quantiles, unrated_state                 # noqa: E402

st.set_page_config(page_title="Squash Match Analytics", page_icon="🎾", layout="wide")
WIN_C, LOSS_C, NEUTRAL_C = "#2a6fdb", "#e0703a", "#8a8f98"


# ------------------------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Loading the model...")
def engine():
    return Engine()


@st.cache_data(show_spinner="Loading matches...")
def predictions():
    return pd.read_pickle(DATA / "match_predictions.pkl")


@st.cache_data
def player_matches(pid):
    """All dataset matches of one player, seen from that player's side, newest first."""
    p = predictions()
    hi, lo = p[p.hi_id == pid], p[p.lo_id == pid]
    pcols = ["p_" + s for s in SCORES]
    rows = []
    for sub, me in ((hi, "hi"), (lo, "lo")):
        op = "lo" if me == "hi" else "hi"
        P = sub[pcols].to_numpy()
        if me == "lo":
            P = P[:, ::-1]
        r = pd.DataFrame({
            "date": sub.match_date.to_numpy(), "event": (sub.event.fillna("") + " " + sub.division.fillna("")).str.strip().to_numpy(),
            "opponent": sub[op + "_name"].to_numpy(), "opp_id": sub[op + "_id"].to_numpy(),
            "my_rating": sub[me + "_rating"].to_numpy(), "opp_rating": sub[op + "_rating"].to_numpy(),
            "games_won": sub[me + "_games"].to_numpy(), "games_lost": sub[op + "_games"].to_numpy()})
        for k, s in enumerate(SCORES):
            r["p_" + s] = P[:, k]
        rows.append(r)
    m = pd.concat(rows, ignore_index=True)
    P = m[["p_" + s for s in SCORES]].to_numpy()
    sm = summarize(P)
    m["win_chance"], m["exp_games_won"], m["exp_games_lost"], m["exp_margin"], m["likely"] = (
        sm["win"], sm["games_won"], sm["games_lost"], sm["margin"], sm["likely"])
    m["won"] = (m.games_won > m.games_lost).astype(int)
    m["margin"] = m.games_won - m.games_lost
    m["result"] = np.where(m.won == 1, "W ", "L ") + m.games_won.astype(int).astype(str) + "-" + m.games_lost.astype(int).astype(str)
    m["p_actual"] = [row["p_%d-%d" % (gw, gl)] for gw, gl, (_, row) in zip(m.games_won.astype(int), m.games_lost.astype(int), m.iterrows())]
    return m.sort_values("date", ascending=False).reset_index(drop=True)


@st.cache_data
def player_options():
    p = predictions()
    names = pd.concat([p[["hi_id", "hi_name", "match_date"]].set_axis(["pid", "name", "d"], axis=1),
                       p[["lo_id", "lo_name", "match_date"]].set_axis(["pid", "name", "d"], axis=1)])
    g = names.sort_values("d").groupby("pid").agg(name=("name", "last"), n=("d", "size"))
    return g.sort_values("name")


def all_rated_players():
    e = engine()
    return sorted(e.H.keys(), key=lambda x: e.names.get(x, str(x)))


def label(pid):
    return "%s  (#%d)" % (engine().names.get(int(pid), str(pid)), int(pid))


def pct(x):
    return "%.0f%%" % (100 * x)


def snapshot_table(states, cols):
    """Plain-language model inputs for one or more players (columns)."""
    rows = [("Rating", lambda s: "%.2f" % s["rating"]),
            ("Rating published", lambda s: s["rating_date"].strftime("%b %d, %Y")),
            ("Rating change, last month", lambda s: "-" if np.isnan(s["trend1"]) else "%+.3f" % s["trend1"]),
            ("Rating change, last 4 months", lambda s: ("%+.3f" % s["t4"]) + ("" if s["tw"] in (0, 4) else " (%d mo)" % s["tw"])),
            ("Matches in the last 12 months", lambda s: "%d" % s["n12"]),
            ("Rating confidence (weighted matches)", lambda s: "%.1f" % s["W"]),
            ("Days since last match", lambda s: "-" if np.isnan(s["dsl"]) else "%d" % s["dsl"]),
            ("Junior player", lambda s: "Yes" if s["jrp"] else "No")]
    return pd.DataFrame({c: [f(s) if s else "-" for _, f in rows] for c, s in zip(cols, states)},
                        index=[r for r, _ in rows])


CONFIDENCE_HELP = ("Rating confidence counts the matches behind the rating, with recent matches counting more "
                   "(last month 0.97, 12 months ago 0.46, 15 months ago 0.10). Low numbers mean the rating could still move a lot. "
                   "Activity is measured on the date the rating was published, the same way the model was trained.")


def scoreline_chart(P, title, actual=None, p1="Player 1"):
    df = pd.DataFrame({"score": SCORES, "prob": P, "outcome": ["%s loses" % p1] * 3 + ["%s wins" % p1] * 3})
    df["text"] = df.prob.map(pct)
    df["is_actual"] = df.score == actual
    base = alt.Chart(df).encode(x=alt.X("score:N", sort=SCORES, title=None, axis=alt.Axis(labelAngle=0)),
                                y=alt.Y("prob:Q", title=None, axis=alt.Axis(format="%", grid=True, tickCount=4)))
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width=alt.RelativeBandSize(0.6)).encode(
        color=alt.Color("outcome:N", scale=alt.Scale(domain=["%s loses" % p1, "%s wins" % p1], range=[LOSS_C, WIN_C]),
                        legend=alt.Legend(title=None, orient="top")),
        stroke=alt.condition("datum.is_actual", alt.value("#111"), alt.value(None)),
        strokeWidth=alt.condition("datum.is_actual", alt.value(2), alt.value(0)),
        tooltip=[alt.Tooltip("score:N", title="Score"), alt.Tooltip("prob:Q", title="Chance", format=".1%")])
    txt = base.mark_text(dy=-8, fontSize=12).encode(text="text:N")
    return (bars + txt).properties(height=240, title=title)


# ------------------------------------------------------------------------------------------- pages
def page_player():
    st.title("Player profile")
    opts = player_options()
    default = opts.index.get_loc(opts.n.idxmax())
    pid = st.selectbox("Player", opts.index.tolist(), index=default,
                       format_func=lambda x: "%s  (%d matches)" % (opts.loc[x, "name"], opts.loc[x, "n"]))
    m = player_matches(pid)
    e = engine()
    today = pd.Timestamp.today().normalize()
    s = e.state(pid, today)

    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader("Right now")
        st.caption(CONFIDENCE_HELP)
        st.table(snapshot_table([s], ["Today"]))
    with c2:
        h = e.H.get(int(pid))
        if h is not None:
            rh = pd.DataFrame({"date": pd.to_datetime(h[0], unit="D"), "rating": h[1]})
            rh = rh[rh.date >= "2025-11-01"]
            st.subheader("Rating history")
            ch = alt.Chart(rh).mark_line(strokeWidth=2, color=WIN_C, point=alt.OverlayMarkDef(size=40, color=WIN_C)).encode(
                x=alt.X("date:T", title=None), y=alt.Y("rating:Q", title=None, scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("date:T", format="%b %d, %Y"), alt.Tooltip("rating:Q", format=".2f")])
            st.altair_chart(ch.properties(height=260), width="stretch")

    st.divider()
    st.subheader("How did they do against expectations?")
    choice = st.segmented_control("Matches", ["Last 5", "Last 10", "Last 15", "Last 20", "All"], default="Last 10")
    n = len(m) if choice in (None, "All") else min(int(choice.split()[1]), len(m))
    w = m.head(n)
    st.caption("%d matches, %s to %s. Every prediction uses only what was known before the match: both players' "
               "latest published ratings before the match day, their activity and trends. Each match was "
               "predicted by a model that never saw that month's results." % (
                   n, w.date.min().strftime("%b %d, %Y"), w.date.max().strftime("%b %d, %Y")))
    k = st.columns(4)
    k[0].metric("Wins", "%d" % w.won.sum(), "%+.1f vs %.1f expected" % (w.won.sum() - w.win_chance.sum(), w.win_chance.sum()))
    k[1].metric("Games won", "%d" % w.games_won.sum(), "%+.1f vs %.1f expected" % (w.games_won.sum() - w.exp_games_won.sum(), w.exp_games_won.sum()))
    k[2].metric("Game margin", "%+d" % w.margin.sum(), "%+.1f vs %+.1f expected" % (w.margin.sum() - w.exp_margin.sum(), w.exp_margin.sum()))
    beat = int((w.margin > w.exp_margin).sum())
    k[3].metric("Beat the expected margin", "%d of %d" % (beat, n), "%d%% of matches" % round(100 * beat / max(n, 1)), delta_color="off")

    cw = w.sort_values("date").reset_index(drop=True)
    cw["match"] = np.arange(1, len(cw) + 1)
    cw["over"] = (cw.won - cw.win_chance).cumsum()
    cw["tip"] = cw.date.dt.strftime("%b %d") + " vs " + cw.opponent + ": " + cw.result + " (win chance " + cw.win_chance.map(pct) + ")"
    line = alt.Chart(cw).mark_line(strokeWidth=2, color=WIN_C, point=alt.OverlayMarkDef(size=50, color=WIN_C)).encode(
        x=alt.X("match:Q", title="Match (oldest to newest)", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("over:Q", title="Wins above expected (running total)"),
        tooltip=[alt.Tooltip("tip:N", title="Match"), alt.Tooltip("over:Q", title="Running total", format="+.2f")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=NEUTRAL_C, strokeDash=[4, 4]).encode(y="y:Q")
    st.altair_chart((zero + line).properties(height=240), width="stretch")

    st.subheader("Every match")
    tbl = w[["date", "event", "opponent", "my_rating", "opp_rating", "win_chance", "likely", "exp_margin", "result",
             "margin"] + ["p_" + s for s in SCORES[::-1]]].copy()
    tbl["vs_expected"] = tbl.margin - tbl.exp_margin
    tbl = tbl.drop(columns="margin")
    cfg = {"date": st.column_config.DateColumn("Date", format="MMM D, YYYY"),
           "event": st.column_config.TextColumn("Event", width="medium"),
           "opponent": "Opponent", "my_rating": st.column_config.NumberColumn("Rating", format="%.2f"),
           "opp_rating": st.column_config.NumberColumn("Opp. rating", format="%.2f"),
           "win_chance": st.column_config.ProgressColumn("Win chance", format="percent", min_value=0, max_value=1),
           "likely": "Most likely score", "exp_margin": st.column_config.NumberColumn("Expected margin", format="%+.2f"),
           "result": "Result", "vs_expected": st.column_config.NumberColumn("Margin vs expected", format="%+.2f")}
    for s_ in SCORES:
        cfg["p_" + s_] = st.column_config.NumberColumn(s_, format="percent")
    st.dataframe(tbl, column_config=cfg, hide_index=True, width="stretch")

    st.subheader("Look at one match")
    i = st.selectbox("Match", list(range(len(w))), format_func=lambda j: "%s  vs %s  (%s)" % (
        w.date[j].strftime("%b %d, %Y"), w.opponent[j], w.result[j]))
    r = w.loc[i]
    a, b = st.columns([2, 1])
    with a:
        P = r[["p_" + s for s in SCORES]].to_numpy(float)
        me = opts.loc[pid, "name"].split()[0] if pid in opts.index else "Player"
        st.altair_chart(scoreline_chart(P, "Chance of each score (%s's games first). Outlined: what happened" % me,
                                        actual="%d-%d" % (r.games_won, r.games_lost), p1=me), width="stretch")
    with b:
        st.metric("Win chance", pct(r.win_chance))
        st.metric("Expected margin", "%+.2f games" % r.exp_margin)
        st.metric("Result", r.result, "%+.2f vs expected" % (r.margin - r.exp_margin))
        st.caption("Ratings: %.2f vs %.2f  ·  %s" % (r.my_rating, r.opp_rating, r.event))


def page_h2h():
    st.title("Head to head")
    e = engine()
    ids = all_rated_players()
    pos = {p: i for i, p in enumerate(ids)}
    opts = player_options()
    top = [p for p in (418779, 168296) if p in pos] or opts.sort_values("n", ascending=False).index[:2].tolist()   # two close pros
    c1, c2, c3 = st.columns([2, 2, 1])
    a = c1.selectbox("Player 1", ids, index=pos.get(top[0], 0), format_func=label)
    b = c2.selectbox("Player 2", ids, index=pos.get(top[1], 1), format_func=label)
    when = c3.date_input("Match date", pd.Timestamp.today().date())
    if a == b:
        st.info("Pick two different players."); return
    P, sa, sb = e.predict(a, b, when)
    if P is None:
        st.warning("One of these players has no published rating before %s." % when); return
    na, nb = sa["name"], sb["name"]
    sm = summarize(P)
    for s_ in (sa, sb):
        if s_["stale_days"] > 45:
            st.warning("%s's latest rating is %d days old (published %s), so this prediction is less reliable."
                       % (s_["name"], s_["stale_days"], s_["rating_date"].date()))
    k = st.columns(4)
    k[0].metric("%s wins" % na.split()[0], pct(sm["win"][0]))
    k[1].metric("%s wins" % nb.split()[0], pct(1 - sm["win"][0]))
    k[2].metric("Expected margin", "%+.2f games" % sm["margin"][0], "%s's view" % na.split()[0], delta_color="off")
    k[3].metric("Most likely score", sm["likely"][0])
    l, r = st.columns([3, 2])
    with l:
        st.altair_chart(scoreline_chart(P, "Chance of each score (%s's games first)" % na.split()[0], p1=na.split()[0]),
                        width="stretch")
    with r:
        st.markdown("**What the model is using**")
        st.table(snapshot_table([sa, sb], [na, nb]))
        st.caption(CONFIDENCE_HELP)
    p = predictions()
    past = p[((p.hi_id == a) & (p.lo_id == b)) | ((p.hi_id == b) & (p.lo_id == a))]
    if len(past):
        st.subheader("Previous meetings in the data")
        pm = player_matches(a)
        pm = pm[pm.opp_id == b][["date", "event", "my_rating", "opp_rating", "win_chance", "likely", "result"]]
        st.dataframe(pm, hide_index=True, width="stretch", column_config={
            "date": st.column_config.DateColumn("Date", format="MMM D, YYYY"), "event": "Event",
            "my_rating": st.column_config.NumberColumn("%s rating" % na.split()[0], format="%.2f"),
            "opp_rating": st.column_config.NumberColumn("%s rating" % nb.split()[0], format="%.2f"),
            "win_chance": st.column_config.ProgressColumn("%s win chance then" % na.split()[0], format="percent", min_value=0, max_value=1),
            "likely": "Most likely score", "result": "Result (%s first)" % na.split()[0]})


# ------------------------------------------------------------------------------------------- tournament
def bracket_order(size):
    order = [1, 2]
    while len(order) < size:
        m = 2 * len(order)
        order = [x for s in order for x in (s, m + 1 - s)]
    return order


@st.cache_data
def unrated_formula():
    return json.load(open(DATA / "unrated_formula.json"))


@st.cache_data
def even_scores():
    """Score chances between evenly matched players: actual scores of dataset matches with a rating gap under 0.05,
    made symmetric."""
    p = predictions()
    g = p[(p.hi_rating - p.lo_rating) < 0.05]
    idx = (g.hi_games.astype(int).astype(str) + "-" + g.lo_games.astype(int).astype(str)).map({s: k for k, s in enumerate(SCORES)})
    c = np.bincount(idx.dropna().astype(int), minlength=6) / len(idx.dropna())
    return (c + c[::-1]) / 2


ROUND_NAMES = {64: "Round of 64", 32: "Round of 32", 16: "Round of 16", 8: "Quarterfinal", 4: "Semifinal", 2: "Final"}


def draw_entrants(tid):
    """Entrants in the draw. Before Club Locker builds the draw nobody is flagged isInDraw, so for a division whose draw
    is not created yet, everyone marked 'Playing' counts (withdrawn entries are 'NotPlaying')."""
    ent = pd.DataFrame(json.load(open(DATA / "tournaments" / ("%d_entrants.json" % tid))))
    divs = pd.DataFrame(json.load(open(DATA / "tournaments" / ("%d_divisions.json" % tid))))
    no_draw = set(divs.loc[divs.isDrawCreated.astype(str).str.upper() != "Y", "id"])
    keep = ent.isInDraw.fillna(False).astype(bool) | (ent.divisionId.isin(no_draw) & (ent.playerDrawStatus == "Playing"))
    return ent[keep]


@st.cache_data(show_spinner="Setting up the draw...")
def draw_setup(tid, division_id):
    """Players (seeded), pairwise win chances PW, expected margins PM and the first-round slots. Slow part (model calls);
    the simulation itself (run_sims) is fast so the bracket can re-simulate on every click."""
    e = engine()
    F = unrated_formula()
    info = json.load(open(DATA / "tournaments" / ("%d_info.json" % tid)))
    ent = draw_entrants(tid)
    ent = ent[ent.divisionId == division_id].drop_duplicates("playerId")
    divs = pd.DataFrame(json.load(open(DATA / "tournaments" / ("%d_divisions.json" % tid))))
    junior_div = int(divs.loc[divs.id == division_id, "isJunior"].fillna(0).max() or 0)
    start = pd.Timestamp(info["Start_Date"][:10])
    players = []
    for _, r in ent.iterrows():
        s = e.state(r.playerId, start)
        name = " ".join(r.playerName.split())
        if s is not None:
            s = dict(s, name=name, seed_rating=r.playerSeedingRating if pd.notna(r.playerSeedingRating) else s["rating"], note="")
        elif pd.notna(r.playerSeedingRating):    # Club Locker entry rating but no rating history: that rating, least-info inputs
            s = dict(unrated_state(r.playerSeedingRating, F, junior_div, name), seed_rating=r.playerSeedingRating,
                     note="Entry rating only (no rating history)")
        else:                                    # no rating at all: estimated below
            s = dict(unrated_state(np.nan, F, junior_div, name), seed_rating=np.nan, unrated=True, note="Unrated")
        players.append(s)
    # seeding: entry rating, unrated players last
    players.sort(key=lambda s: (np.isnan(s["seed_rating"]), -np.nan_to_num(s["seed_rating"])))
    n = len(players)
    size = 1 << (n - 1).bit_length()
    unr = np.array([bool(p.get("unrated")) for p in players])
    rated_r = [p["rating"] for p in players if not p.get("unrated")]
    use_draw = len(rated_r) >= F["draw"]["min_rated"]
    draw_mu = F["draw"]["a"] + F["draw"]["b"] * float(np.median(rated_r)) if use_draw else np.nan
    for p in players:
        if p.get("unrated"):
            if use_draw:
                lo, hi = draw_mu - 1.2816 * F["width"] * F["draw"]["sd"], draw_mu + 1.2816 * F["width"] * F["draw"]["sd"]
                p["rating"] = draw_mu
                p["note"] = "Unrated: estimated %.2f from the draw's ratings (80%% range %.1f-%.1f)" % (draw_mu, lo, hi)
            else:
                p["note"] = "Unrated: estimated from each opponent (fewer than %d rated players in the draw)" % F["draw"]["min_rated"]
    # pairwise win chances (symmetric model -> P[j, i] = 1 - P[i, j]). One unrated player: average the model over 50
    # bell-curve ratings for them. Two unrated players: 50/50 with the scores of evenly matched players.
    rows, owner = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if unr[i] and unr[j]:
                continue
            if not unr[i] and not unr[j]:
                rows.append((players[i], players[j])); owner.append((i, j, False))
                continue
            u_, r_ = (i, j) if unr[i] else (j, i)
            if use_draw:
                mu, sd = draw_mu, F["draw"]["sd"]
            else:
                mu, sd = F["opponent"]["a"] + F["opponent"]["b"] * players[r_]["rating"], F["opponent"]["sd"]
            for x in quantiles(mu, sd, F["width"], F["points"]):
                rows.append((players[i] if i != u_ else dict(players[i], rating=x),
                             players[j] if j != u_ else dict(players[j], rating=x)))
                owner.append((i, j, True))
    probs = e.predict_states(rows, start.month)
    acc = {}
    for (i, j, _), pr in zip(owner, probs):
        acc.setdefault((i, j), []).append(pr)
    even = even_scores()
    PW, PM, PS = np.full((n, n), 0.5), np.zeros((n, n)), np.zeros((n, n, 6))
    for i in range(n):
        for j in range(i + 1, n):
            P = np.mean(acc[(i, j)], axis=0) if (i, j) in acc else even
            PW[i, j] = P[3:].sum(); PW[j, i] = 1 - PW[i, j]
            PM[i, j] = P @ MARGIN; PM[j, i] = -PM[i, j]
            PS[i, j] = P; PS[j, i] = P[::-1]
    slots = [sd - 1 if sd <= n else -1 for sd in bracket_order(size)]
    rounds, k = [], size
    while k > 1:
        rounds.append(ROUND_NAMES.get(k, "Round of %d" % k)); k //= 2
    return {"info": info, "players": players, "PW": PW, "PM": PM, "PS": PS, "slots": slots, "size": size, "n": n,
            "rounds": rounds, "stages": rounds[1:] + ["Champion"], "start": start}


def bracket_state(slots, picks):
    """Who is known to stand in each slot of each round, given the byes and the user's picks.
    occ[r] = list of player index / -1 (bye, round 1 only) / None (not decided yet). Picks that no longer fit
    (an earlier pick changed) are dropped; returns (occ, cleaned picks)."""
    occ, clean = [list(slots)], {}
    while len(occ[-1]) > 1:
        cur, nxt = occ[-1], []
        r = len(occ) - 1
        for m in range(len(cur) // 2):
            a, b = cur[2 * m], cur[2 * m + 1]
            w = None
            if a is not None and b is not None:
                if b == -1:
                    w = a
                elif a == -1:
                    w = b
                elif picks.get((r, m)) in (a, b):
                    w = picks[(r, m)]; clean[(r, m)] = w
            nxt.append(w)
        occ.append(nxt)
    return occ, clean


@st.cache_data(show_spinner=False, max_entries=200)
def run_sims(tid, division_id, picks_key, n_sims=10000, seed=1):
    """Monte Carlo of the draw with the user's picks forced. Returns reach[r] = chance each player wins round r,
    and the most likely occupant of every not-yet-decided slot."""
    D = draw_setup(tid, division_id)
    PW, n = D["PW"], D["n"]
    picks = dict(((r, m), w) for r, m, w in picks_key)
    rng = np.random.default_rng(seed)
    cur = np.tile(np.array(D["slots"]), (n_sims, 1))
    reach, likely = [], []
    while cur.shape[1] > 1:
        r = len(reach)
        a, b = cur[:, 0::2], cur[:, 1::2]
        pa = np.where(b < 0, 1.0, np.where(a < 0, 0.0, PW[np.maximum(a, 0), np.maximum(b, 0)]))
        cur = np.where(rng.random(a.shape) < pa, a, b)
        for (rr, m), w in picks.items():
            if rr == r:
                cur[:, m] = w
        reach.append(np.bincount(cur[cur >= 0], minlength=n) / n_sims)
        lk = []
        for s in range(cur.shape[1]):
            c = np.bincount(cur[:, s], minlength=n) / n_sims
            lk.append((int(c.argmax()), float(c.max())))
        likely.append(lk)                  # likely[r][s]: occupant of slot s in round r + 1
    return reach, likely


def simulate(tid, division_id, picks):
    D = draw_setup(tid, division_id)
    players = D["players"]
    occ, picks = bracket_state(D["slots"], picks)
    reach, likely = run_sims(tid, division_id, tuple(sorted((r, m, w) for (r, m), w in picks.items())))
    res = pd.DataFrame({"seed": np.arange(1, D["n"] + 1), "player": [p["name"] for p in players],
                        "seed_rating": [p["seed_rating"] for p in players], "rating": [p["rating"] for p in players],
                        "note": [p["note"] for p in players]})
    for st_, r_ in zip(D["stages"], reach):
        res[st_] = r_
    return dict(D, results=res, occ=occ, picks=picks, likely=likely)


def bracket_payload(sim):
    """Everything the bracket component draws (it only renders and reports clicks)."""
    P, PW, PM, occ, likely = sim["players"], sim["PW"], sim["PM"], sim["occ"], sim["likely"]

    PS = sim["PS"]

    def ent(i, opp):
        if i == -1:
            return {"kind": "bye"}
        if i is None:
            return {"kind": "tbd"}            # not decided yet: shown empty
        e_ = {"kind": "player", "idx": int(i), "seed": i + 1, "name": P[i]["name"],
              "rating": None if np.isnan(P[i]["rating"]) else round(float(P[i]["rating"]), 2),
              "est": P[i]["note"]}
        if opp is not None and opp >= 0:
            e_["win"] = float(PW[i, opp])
        return e_

    def matchup(a, b, rname):
        """The info-icon popup: both players, ratings, win chances, expected margin, most likely scores."""
        S = PS[a, b]
        top = np.argsort(-S)[:3]
        return {"round": rname, "a": ent(a, b), "b": ent(b, a), "margin": float(PM[a, b]),
                "scores": [{"score": SCORES[k], "p": float(S[k])} for k in top]}

    rounds = []
    for r, (name, cur) in enumerate(zip(sim["rounds"], occ[:-1])):
        ms = []
        for m in range(len(cur) // 2):
            a, b = cur[2 * m], cur[2 * m + 1]
            both = a is not None and b is not None
            real = both and -1 not in (a, b)          # a head-to-head match with both players known
            ms.append({"top": ent(a, b if real else None), "bottom": ent(b, a if real else None),
                       "winner": occ[r + 1][m] if both else None,
                       "bye": -1 in (a, b), "clickable": real, "info": matchup(a, b, name) if real else None})
        rounds.append({"name": name, "matches": ms})
    champ = occ[-1][0]
    champ_e = None if champ is None else {"seed": champ + 1, "name": P[champ]["name"]}
    return {"rounds": rounds, "champion": champ_e}


BRACKET_CSS = """
.wrap { overflow-x: auto; padding: 4px 0 8px 0; font-family: inherit; color: inherit; }
.board { position: relative; }
.rhead { position: absolute; top: 0; font-size: 12px; font-weight: 600; opacity: .65; text-transform: uppercase; letter-spacing: .04em; }
.match { position: absolute; border: 1px solid rgba(128,128,128,.35); border-radius: 6px; overflow: hidden;
         background: rgba(128,128,128,.06); }
.row { display: flex; align-items: center; height: 26px; padding: 0 6px; gap: 6px; font-size: 12.5px; white-space: nowrap; }
.row + .row { border-top: 1px solid rgba(128,128,128,.25); }
.row.click { cursor: pointer; }
.row.click:hover { background: rgba(42,111,219,.14); }
.seed { width: 18px; text-align: right; opacity: .6; font-size: 11px; flex: none; }
.name { flex: 1; overflow: hidden; text-overflow: ellipsis; }
.pct { flex: none; font-variant-numeric: tabular-nums; font-size: 12px; opacity: .85; }
.row.win { background: rgba(42,111,219,.20); font-weight: 600; }
.row.win .pct::before { content: "\\2713  "; }
.row.lose { opacity: .4; text-decoration: line-through; }
.row.tbd { opacity: .35; }
.row.bye { opacity: .45; font-style: italic; }
.flag { font-size: 10px; border: 1px solid currentColor; border-radius: 3px; padding: 0 3px; opacity: .7; }
.champ { position: absolute; border: 2px solid #2a6fdb; border-radius: 8px; padding: 8px 10px; font-size: 13px; }
.champ.empty { border: 1px dashed rgba(128,128,128,.6); opacity: .6; }
.champ .lbl { font-size: 11px; opacity: .65; text-transform: uppercase; letter-spacing: .04em; }
.champ .nm { font-weight: 700; margin-top: 2px; }
.info { position: absolute; width: 16px; height: 16px; border-radius: 50%; border: 1px solid rgba(128,128,128,.7);
        background: var(--st-background-color, #fff); font: 600 10.5px/15px Georgia, serif; text-align: center;
        cursor: help; z-index: 2; opacity: .8; user-select: none; }
.info:hover { opacity: 1; border-color: #2a6fdb; color: #2a6fdb; }
.pop { position: absolute; z-index: 10; width: 270px; display: none; padding: 10px 12px; border-radius: 8px;
       background: var(--st-background-color, #fff); color: inherit; border: 1px solid rgba(128,128,128,.45);
       box-shadow: 0 6px 24px rgba(0,0,0,.18); font-size: 12.5px; pointer-events: none; }
.pop .t { font-size: 11px; opacity: .65; text-transform: uppercase; letter-spacing: .04em; margin-bottom: 6px; }
.pop table { width: 100%; border-collapse: collapse; }
.pop th { font-weight: 500; opacity: .6; font-size: 11px; text-align: right; padding: 0 0 3px 6px; }
.pop th:first-child { text-align: left; padding-left: 0; }
.pop td { padding: 3px 0 3px 6px; text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.pop td:first-child { text-align: left; padding-left: 0; max-width: 150px; overflow: hidden; text-overflow: ellipsis; }
.pop tr.fav td { font-weight: 700; }
.pop .bar { height: 6px; border-radius: 3px; background: rgba(224,112,58,.85); overflow: hidden; margin: 6px 0 8px 0; }
.pop .bar > div { height: 100%; background: #2a6fdb; }
.pop .ln { margin-top: 3px; }
.pop .note { margin-top: 6px; font-size: 11px; opacity: .7; white-space: normal; }
svg.lines { position: absolute; left: 0; top: 0; pointer-events: none; }
svg.lines path { fill: none; stroke: rgba(128,128,128,.55); stroke-width: 1.2; }
"""

BRACKET_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  let root = parentElement.querySelector('.wrap');
  if (!root) { root = document.createElement('div'); root.className = 'wrap'; parentElement.appendChild(root); }
  root.innerHTML = '';
  if (!data) return;
  const COLW = 182, GAP = 22, MH = 53, PITCH0 = 62, TOP = 26;
  const R = data.rounds, n0 = R[0].matches.length;
  const H = TOP + n0 * PITCH0, W = (R.length + 1) * (COLW + GAP);
  const board = document.createElement('div'); board.className = 'board';
  board.style.width = W + 'px'; board.style.height = H + 'px'; root.appendChild(board);
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('class', 'lines'); svg.setAttribute('width', W); svg.setAttribute('height', H); board.appendChild(svg);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const pc = x => (100 * x).toFixed(x > 0.995 || x < 0.005 ? 1 : 0) + '%';
  const centre = (r, m) => TOP + (m + 0.5) * PITCH0 * Math.pow(2, r);
  function row(e, mt, r, m, side) {
    const d = document.createElement('div'); d.className = 'row';
    if (e.kind === 'bye') { d.classList.add('bye'); d.innerHTML = '<span class="seed"></span><span class="name">bye</span>'; return d; }
    if (e.kind === 'tbd') { d.classList.add('tbd'); d.innerHTML = '<span class="seed"></span><span class="name">&nbsp;</span>'; return d; }
    const flag = e.est ? ' <span class="flag">est.</span>' : '';
    const pct = mt.bye ? '' : (e.win !== undefined ? pc(e.win) : '');
    d.innerHTML = '<span class="seed">' + e.seed + '</span><span class="name">' + esc(e.name) + flag + '</span><span class="pct">' + pct + '</span>';
    if (mt.winner !== null && mt.winner !== undefined) d.classList.add(mt.winner === e.idx ? 'win' : 'lose');
    if (mt.clickable) {
      d.classList.add('click');
      d.onclick = () => setTriggerValue('pick', r + ':' + m + ':' + e.idx + ':' + Date.now());
    }
    return d;
  }
  const pop = document.createElement('div'); pop.className = 'pop';
  function popHtml(I) {
    const fa = I.a.win >= 0.5, fav = fa ? I.a : I.b, mg = Math.abs(I.margin);
    const tr = (e, f) => '<tr' + (f ? ' class="fav"' : '') + '><td>(' + e.seed + ') ' + esc(e.name) + '</td><td>' +
      (e.rating === null ? '-' : e.rating.toFixed(2) + (e.est ? '*' : '')) + '</td><td>' + pc(e.win) + '</td></tr>';
    let h = '<div class="t">' + esc(I.round) + '</div><table><tr><th>Player</th><th>Rating</th><th>Win</th></tr>' +
      tr(I.a, fa) + tr(I.b, !fa) + '</table>' +
      '<div class="bar"><div style="width:' + (100 * I.a.win).toFixed(1) + '%"></div></div>' +
      '<div class="ln">Expected game margin: <b>' + (mg < 0.005 ? 'even' : '+' + mg.toFixed(2) + ' ' + esc(fav.name.split(' ')[0])) + '</b></div>' +
      '<div class="ln">Most likely scores (' + esc(I.a.name.split(' ')[0]) + ' first): ' +
      I.scores.map(s => s.score + ' <span style="opacity:.7">' + pc(s.p) + '</span>').join(', ') + '</div>';
    const notes = [I.a, I.b].filter(e => e.est).map(e => '* ' + esc(e.name) + ': ' + esc(e.est));
    if (notes.length) h += '<div class="note">' + notes.join('<br>') + '</div>';
    return h;
  }
  function infoIcon(I, x, c) {
    const ic = document.createElement('div'); ic.className = 'info'; ic.textContent = 'i';
    ic.style.left = (x + COLW + 3) + 'px'; ic.style.top = (c - 8) + 'px';
    ic.onmouseenter = () => {
      pop.innerHTML = popHtml(I); pop.style.display = 'block';
      const pw = 270, ph = pop.offsetHeight;
      let left = x + COLW + 24;
      if (left + pw > W) left = x - pw - 6;
      if (left < 0) left = Math.max(0, W - pw);
      pop.style.left = left + 'px';
      pop.style.top = Math.max(0, Math.min(H - ph, c - ph / 2)) + 'px';
    };
    ic.onmouseleave = () => { pop.style.display = 'none'; };
    board.appendChild(ic);
  }
  let paths = '';
  R.forEach((rd, r) => {
    const x = r * (COLW + GAP);
    const h = document.createElement('div'); h.className = 'rhead'; h.style.left = x + 'px'; h.textContent = rd.name; board.appendChild(h);
    rd.matches.forEach((mt, m) => {
      const c = centre(r, m);
      const box = document.createElement('div'); box.className = 'match';
      box.style.left = x + 'px'; box.style.top = (c - MH / 2) + 'px'; box.style.width = COLW + 'px';
      box.appendChild(row(mt.top, mt, r, m, 0)); box.appendChild(row(mt.bottom, mt, r, m, 1));
      board.appendChild(box);
      if (mt.info) infoIcon(mt.info, x, c);
      const nc = r === R.length - 1 ? c : centre(r + 1, Math.floor(m / 2)), x1 = x + COLW, xm = x1 + GAP / 2, x2 = x1 + GAP;
      paths += 'M' + x1 + ' ' + c + 'H' + xm + 'V' + nc + 'H' + x2;
    });
  });
  const xc = R.length * (COLW + GAP), cc = centre(R.length - 1, 0);
  const h = document.createElement('div'); h.className = 'rhead'; h.style.left = xc + 'px'; h.textContent = 'Champion'; board.appendChild(h);
  const ch = document.createElement('div'); ch.className = 'champ'; ch.style.left = xc + 'px'; ch.style.width = (COLW - 20) + 'px';
  ch.style.top = (cc - 30) + 'px';
  const ce = data.champion;
  if (ce) ch.innerHTML = '<div class="lbl">Champion</div><div class="nm">(' + ce.seed + ') ' + esc(ce.name) + '</div>';
  else { ch.classList.add('empty'); ch.innerHTML = '<div class="lbl">Champion</div><div class="nm">&nbsp;</div>'; }
  board.appendChild(ch);
  board.appendChild(pop);
  const p = document.createElementNS('http://www.w3.org/2000/svg', 'path'); p.setAttribute('d', paths); svg.appendChild(p);
}
"""

_bracket = st.components.v2.component("squash_bracket", css=BRACKET_CSS, js=BRACKET_JS)


def _on_pick(key, pkey):
    v = st.session_state[key]["pick"]
    if not v:
        return
    r, m, w = (int(x) for x in v.split(":")[:3])
    picks = dict(st.session_state.get(pkey, {}))
    if picks.get((r, m)) == w:
        del picks[(r, m)]          # clicking the picked winner again undoes it
    else:
        picks[(r, m)] = w
    st.session_state[pkey] = picks


def page_tournament():
    st.title("Tournament simulator")
    tfiles = sorted((DATA / "tournaments").glob("*_info.json"))
    if not tfiles:
        st.info("No tournaments cached."); return
    infos = {int(f.stem.split("_")[0]): json.load(open(f)) for f in tfiles}
    tid = st.selectbox("Tournament", list(infos), format_func=lambda t: "%s  (%s)" % (infos[t]["Tournament_Name"], infos[t]["Start_Date"][:10]))
    ent = draw_entrants(tid)
    cnt = ent.drop_duplicates(["divisionId", "playerId"]).groupby(["divisionId", "division"]).size().reset_index(name="n")
    cnt = cnt[cnt.n >= 2]
    names = dict(zip(cnt.divisionId, cnt.division + "  (" + cnt.n.astype(str) + " players)"))
    pro = [d for d in cnt.divisionId if "Pro Men" in names[d] or "Men's Open" in names[d]]
    did = st.selectbox("Division", list(names), index=list(names).index(pro[0]) if pro else 0, format_func=names.get)
    pkey = "picks_%d_%d" % (tid, int(did))
    sim = simulate(tid, int(did), st.session_state.get(pkey, {}))
    st.session_state[pkey] = sim["picks"]          # drops picks an earlier change made impossible
    info = sim["info"]
    n_byes = sim["size"] - sim["n"]
    byes = (" (top %d seed%s get byes into the %s)" % (n_byes, "" if n_byes == 1 else "s", sim["rounds"][1])) if n_byes else ""
    where = ", ".join(x for x in [info["Tournament_Name"], info.get("Site_City")] if x)
    st.caption("%s, %s - %s.  The draw is not published yet, so it is seeded 1-%d by entry rating%s, standard bracket "
               "(1 v %d, 2 v %d, ...). Each match uses the players' latest published ratings before %s. Simulated 10,000 times." % (
                   where, info["Start_Date"][:10], info["End_Date"][:10], sim["n"], byes, sim["size"], sim["size"] - 1,
                   sim["start"].strftime("%b %d")))

    c1, c2 = st.columns([5, 1], vertical_alignment="center")
    c1.markdown("**Click a player to advance them** (click again to undo). Every pick re-simulates the rest of the "
                "event. Percentages are each player's chance of winning that match; hover the **i** beside a match for "
                "the full matchup.")
    if c2.button("Reset bracket", disabled=not sim["picks"], width="stretch"):
        st.session_state[pkey] = {}
        st.rerun()
    bkey = "bracket_%d_%d" % (tid, int(did))
    _bracket(data=bracket_payload(sim), key=bkey, on_pick_change=lambda: _on_pick(bkey, pkey))
    if sim["picks"]:
        st.caption("%d result%s picked - the chances below assume them." % (len(sim["picks"]), "" if len(sim["picks"]) == 1 else "s"))
    res = sim["results"]
    flagged = res[res.note != ""]
    if len(flagged):
        st.info("**Players without a usable rating**\n\n" + "\n".join("- %s: %s" % (r.player, r.note) for r in flagged.itertuples()) +
                "\n\nAn unrated player's rating is estimated from the ratings of the rated players in this draw (learned from "
                "real matches of brand-new players), and each of their matches averages the model over that whole likely "
                "range, so their chances stay appropriately uncertain. Two unrated players are a 50/50 match.")
    st.subheader("Chance of reaching each round")
    cfg = {"seed": st.column_config.NumberColumn("Seed", format="%d"), "player": "Player",
           "seed_rating": st.column_config.NumberColumn("Entry rating", format="%.2f"),
           "rating": st.column_config.NumberColumn("Model rating", format="%.2f", help="Latest published rating before the event (estimated for unrated players)"),
           "note": st.column_config.TextColumn("Note", width="medium")}
    for s_ in sim["stages"]:
        cfg[s_] = st.column_config.ProgressColumn("Win event" if s_ == "Champion" else "Reach " + s_.lower(),
                                                  format="percent", min_value=0, max_value=1)
    st.dataframe(res, column_config=cfg, hide_index=True, width="stretch",
                 height=min(38 * (len(res) + 1), 1100))

    st.subheader("Title chances")
    tc = res[res.Champion >= 0.005].sort_values("Champion", ascending=False).copy()
    tc["label"] = "(" + tc.seed.astype(str) + ") " + tc.player
    tc["text"] = tc.Champion.map(lambda x: "%.1f%%" % (100 * x))
    base = alt.Chart(tc).encode(y=alt.Y("label:N", sort="-x", title=None), x=alt.X("Champion:Q", title=None, axis=alt.Axis(format="%")))
    ch = base.mark_bar(color=WIN_C, cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height=alt.RelativeBandSize(0.6)).encode(
        tooltip=[alt.Tooltip("label:N", title="Player"), alt.Tooltip("Champion:Q", title="Win event", format=".1%")])
    st.altair_chart((ch + base.mark_text(align="left", dx=4).encode(text="text:N")).properties(height=24 * len(tc) + 20),
                    width="stretch")
    st.caption("Pro-level matches (ratings around 6.5 and up) are where the model is least sure: it tends to give the "
               "favourite a little too much. Treat the top of this table as a rough guide.")


# ------------------------------------------------------------------------------------------- accuracy
def page_accuracy():
    st.title("Is it accurate?")
    p = predictions()
    P = p[["p_" + s for s in SCORES]].to_numpy()
    pwin_hi = P[:, 3:].sum(1)
    y = p.hi_won.to_numpy()
    eps = 1e-12
    ll = lambda q: -np.mean(y * np.log(np.clip(q, eps, 1)) + (1 - y) * np.log(np.clip(1 - q, eps, 1)))
    yi = (p.hi_games.astype(int).astype(str) + "-" + p.lo_games.astype(int).astype(str)).map({s: k for k, s in enumerate(SCORES)}).to_numpy()
    score_ll = -np.mean(np.log(P[np.arange(len(P)), yi]))
    st.caption("All %s matches in the data (%s to %s). Every match was predicted by a model trained on the other months "
               "only, so none of these numbers comes from a model that saw the result." % (
                   f"{len(p):,}", p.match_date.min().strftime("%b %Y"), p.match_date.max().strftime("%b %Y")))
    k = st.columns(4)
    k[0].metric("Favourite won", pct(np.mean(np.where(pwin_hi >= .5, y, 1 - y))))
    k[1].metric("Win prediction error (log loss)", "%.3f" % ll(pwin_hi), "%.3f better than rating gap alone" % (ll(p.p_gap_only) - ll(pwin_hi)),
                help="Lower is better. 'Rating gap alone' turns only the rating difference into a win chance, which is "
                     "what a ratings table can do on its own.")
    k[2].metric("Exact-score error (log loss)", "%.3f" % score_ll, help="Lower is better. Guessing all six scores equally would score %.3f." % np.log(6))
    k[3].metric("Average win chance given to the winner", pct(np.mean(np.where(y == 1, pwin_hi, 1 - pwin_hi))))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("When it says X%, does X% happen?")
        fav = np.maximum(pwin_hi, 1 - pwin_hi)
        yf = np.where(pwin_hi >= .5, y, 1 - y)
        bins = np.array([.5, .55, .6, .65, .7, .75, .8, .85, .9, .95, 1.0001])
        bi = np.digitize(fav, bins) - 1
        cal = pd.DataFrame({"pred": fav, "act": yf, "b": bi}).groupby("b").agg(predicted=("pred", "mean"), actual=("act", "mean"),
                                                                               matches=("act", "size")).reset_index()
        diag = alt.Chart(pd.DataFrame({"x": [.5, 1], "y": [.5, 1]})).mark_line(color=NEUTRAL_C, strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
        pts = alt.Chart(cal).mark_line(color=WIN_C, strokeWidth=2, point=alt.OverlayMarkDef(size=70, color=WIN_C)).encode(
            x=alt.X("predicted:Q", title="Favourite's predicted win chance", scale=alt.Scale(domain=[.5, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("actual:Q", title="How often the favourite won", scale=alt.Scale(domain=[.5, 1]), axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("predicted:Q", format=".1%", title="Predicted"), alt.Tooltip("actual:Q", format=".1%", title="Actual"),
                     alt.Tooltip("matches:Q", format=",", title="Matches")])
        st.altair_chart((diag + pts).properties(height=340), width="stretch")
        st.caption("Points on the dashed line mean the chances are honest: matches given 80% were won about 80% of the time.")
    with c2:
        st.subheader("Exact scores: predicted vs what happened")
        sc = pd.DataFrame({"score": SCORES * 2, "share": np.r_[P.mean(0), np.bincount(yi, minlength=6) / len(yi)],
                           "series": ["Predicted"] * 6 + ["Actual"] * 6})
        ch = alt.Chart(sc).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("score:N", sort=SCORES, title="Score (higher-rated player's games first)", axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("series:N", sort=["Predicted", "Actual"]),
            y=alt.Y("share:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("series:N", scale=alt.Scale(domain=["Predicted", "Actual"], range=[WIN_C, NEUTRAL_C]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=[alt.Tooltip("score:N"), alt.Tooltip("series:N"), alt.Tooltip("share:Q", format=".1%")])
        st.altair_chart(ch.properties(height=340), width="stretch")

    st.subheader("Month by month")
    mm = p.assign(m=p.match_date.dt.to_period("M").astype(str), pw=pwin_hi, ll_m=-(y * np.log(pwin_hi) + (1 - y) * np.log(1 - pwin_hi)),
                  ll_g=-(y * np.log(p.p_gap_only) + (1 - y) * np.log(1 - p.p_gap_only)))
    mt = mm.groupby("m").agg(matches=("hi_won", "size"), model=("ll_m", "mean"), gap_only=("ll_g", "mean")).reset_index()
    mt["better by"] = mt.gap_only - mt.model
    st.dataframe(mt, hide_index=True, width="stretch", column_config={
        "m": "Month", "matches": st.column_config.NumberColumn("Matches", format="%d"),
        "model": st.column_config.NumberColumn("Model error", format="%.3f"),
        "gap_only": st.column_config.NumberColumn("Rating gap alone", format="%.3f"),
        "better by": st.column_config.NumberColumn("Model better by", format="%.3f")})


# ------------------------------------------------------------------------------------------- nav
import os   # noqa: E402
import hmac   # noqa: E402


def _password_ok():
    """Hosted copy only: if a password is set in Streamlit secrets (app_password), ask for it once per session.
    Locally there is no secrets file -> no gate."""
    try:
        pw = st.secrets.get("app_password")
    except Exception:
        pw = None
    if not pw or st.session_state.get("_auth"):
        return True
    st.title("Squash match analytics")
    st.caption("Private prototype. Enter the password you were given.")
    got = st.text_input("Password", type="password")
    if got:
        if hmac.compare_digest(got, str(pw)):
            st.session_state["_auth"] = True
            st.rerun()
        st.error("Incorrect password.")
    return False


if not _password_ok():
    st.stop()
_first = os.environ.get("SQ_APP_PAGE", "player")          # lets a test open any page first
pg = st.navigation([st.Page(page_player, title="Player profile", icon="👤", url_path="player", default=_first == "player"),
                    st.Page(page_h2h, title="Head to head", icon="⚔️", url_path="h2h", default=_first == "h2h"),
                    st.Page(page_tournament, title="Tournament simulator", icon="🏆", url_path="tournament", default=_first == "tournament"),
                    st.Page(page_accuracy, title="Is it accurate?", icon="🎯", url_path="accuracy", default=_first == "accuracy")])
st.sidebar.caption("Prototype. Built from US Squash ratings and match results, Dec 2025 - Nov 2026.")
pg.run()
