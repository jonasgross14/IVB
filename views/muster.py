"""Seite · Muster: Abpraller an Levels mit Toleranz und Bestätigung – gegen Zufallslevels geprüft."""
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ivb import app_state as A
from ivb.charts import LEVEL_STYLE, session_chart
from ivb.patterns import LEVEL_ROLES, PatternParams, edge_score, edge_table, scan, with_controls
from ivb.stats import wilson

A.data_panel()
sp, lp, sc = A.sidebar_params(show_scenario=True)
hist = A.load_hist()
if not len(hist):
    st.stop()
live, _ = A.load_live(hist)
bars = A.all_bars(hist, live)
lv, ev, mx = A.analysis(sp, lp, sc, bars, live)
tz, length = A.session_tz_and_len(sp)
dtz = A.display_tz()
split = pd.Timestamp(A.get_cfg()["backtest"]["in_sample_end"])

st.title("🔍 Muster an Levels")
st.caption("Prüft Abpraller: Preis läuft an ein Level (mit Toleranz), eine Kerze bestätigt die Drehung, "
           "Entry zum Close, SL hinter dem Extrem. Gemessen wird, wie oft 1R bzw. 2R vor dem SL kommt – "
           "und dasselbe an **Zufallslevels** (Level ± 0,25 / 0,5 IVB-Breiten) in denselben Sessions. "
           "Nur wenn das echte Level klar besser ist, hat es einen Vorteil.")

# ------------------------------------------------------------------ Einstellungen
c = st.columns([1.3, 1.2, 1, 1, 1])
level_keys = list(LEVEL_ROLES)
col = c[0].selectbox("Level", level_keys, format_func=lambda k: LEVEL_STYLE[k][0], key="p_lvl")
mode = c[1].radio("Erwartete Drehung", ["res", "sup"], index=0 if LEVEL_ROLES[col] == "res" else 1, horizontal=True,
                  format_func={"res": "nach unten (Short)", "sup": "nach oben (Long)"}.get, key=f"p_mode_{col}")
tol = c[2].number_input("Toleranz (% vom Preis)", 0.0, 1.0, 0.05, 0.01, format="%.2f", key="p_tol",
                        help="Zone = Level ± Toleranz. 0,05 % ≈ 30–50 $ bei BTC.")
tf = c[3].selectbox("Bestätigung", [0, 1, 5, 15], index=2, key="p_tf",
                    format_func=lambda x: "keine (Limit am Level)" if x == 0 else f"{x}m-Close zurück")
wait = c[4].number_input("max. Warten (min)", 1, 180, 30, 5, key="p_wait")
c2 = st.columns([1, 1, 1, 1.4])
buf = c2[0].number_input("SL-Puffer (IVB-Breiten)", 0.0, 1.0, 0.05, 0.01, key="p_buf")
cost = c2[1].number_input("Kosten hin+zurück (%)", 0.0, 0.5, 0.05, 0.005, format="%.3f", key="p_cost")
end_h = c2[2].number_input("Berührung bis Minute", 30, length, 360, 15, key="p_end",
                           help="Session-Minute (360 = 30 min vor Ende).")
basis = c2[3].radio("Datenbasis", ["mmt", "all"], horizontal=True, key="p_basis",
                    index=0 if A.mmt_only() else 1,
                    format_func={"all": "ganze Historie", "mmt": "nur MMT-Sessions"}.get,
                    help="IVB- und PD-IVB-Levels sind in der ganzen Historie exakt. PROT/EXT/STD sind außerhalb "
                         "der MMT-Tage angenähert (an den MMT-Tagen 100 % gleiche Berührungen).")

if basis == "mmt":
    days = A.basis(lv, ev) if A.mmt_only() else lv.index[lv["level_src"].astype(str).str.startswith("MMT")
                                                          & lv["complete"]]
else:
    days = ev.index[ev["complete"].to_numpy(bool) & lv[col].reindex(ev.index).notna().to_numpy()]
if len(days) == 0:
    st.warning("Keine Sessions.")
    st.stop()

if basis == "mmt":
    split = days[(len(days) - 1) // 2]   # wenige Tage: erste Hälfte In-Sample, zweite Out-of-Sample
p = PatternParams(mode=mode, tol_pct=tol, confirm_tf=tf, wait=int(wait), buffer_w=buf, end_m=int(end_h),
                  cost_pct=cost)


@st.cache_data(show_spinner="Suche Muster …", max_entries=32)
def _pat(key, p: PatternParams, col: str, _days, _mx, _lv):
    sub = _mx.rows(_days)
    L = _lv.loc[_days]
    return with_controls(sub, L[col].to_numpy(float), (L["ivb_high"] - L["ivb_low"]).to_numpy(float), p)


key = (A.hist_version(), A._ref_version(), A.use_mmt(), sp, lp, basis, tuple(days[[0, -1]]), len(days))
real, ctrl = _pat(key, p, col, days, mx, lv)

# ------------------------------------------------------------------ Urteil
n = len(real)
k1 = int((real["out1"] == "Ziel").sum()) if n else 0
p_c = (ctrl["out1"] == "Ziel").mean() if len(ctrl) else np.nan
d, z = edge_score(real, ctrl)
lo, hi = wilson(k1, n)
name = LEVEL_STYLE[col][0]
if n < 30:
    verdict, colr = "zu wenige Fälle für ein Urteil", "#FFB74D"
elif np.isfinite(z) and z >= 2:
    verdict, colr = "besser als Zufall", "#81C784"
elif np.isfinite(z) and z <= -2:
    verdict, colr = "schlechter als Zufall", "#E57373"
else:
    verdict, colr = "kein nachweisbarer Vorteil gegenüber Zufall", "#B0B7C3"
st.markdown(
    f"### Am {name} kommt 1R vor dem SL in **{k1 / n * 100 if n else 0:.0f} %** der Fälle "
    f"<span style='color:#7A8290;font-size:1rem'>(95 %: {lo * 100:.0f}–{hi * 100:.0f} %, n={n})</span>",
    unsafe_allow_html=True)
st.markdown(f"<div style='font-size:1.25rem;color:#9AA4B2'>An Zufallslevels: <b>{p_c * 100:.0f} %</b> "
            f"(n={len(ctrl)}) → Unterschied {d:+.1f} Prozentpunkte · "
            f"<b style='color:{colr}'>{verdict}</b></div>", unsafe_allow_html=True)
st.caption(f"{len(days)} Sessions ({days.min():%d.%m.%Y} – {days.max():%d.%m.%Y}). z = {z:.1f} "
           "(ab |z| ≥ 2 kein Zufall mehr wahrscheinlich).")

st.dataframe(A.fmt_table(edge_table(real, ctrl),
                         {"1R vor SL %": "{:.1f}", "2R vor SL %": "{:.1f}", "Ø R (Ziel 1R)": "{:+.3f}",
                          "Ø R (Ziel 2R)": "{:+.3f}", "Ø R brutto (1R)": "{:+.3f}", "Median MFE R": "{:.2f}",
                          "Median Risiko (Breiten)": "{:.2f}"}), hide_index=True, width="stretch")
st.caption("Ø R nach Kosten, „brutto“ ohne. Bei kleinem Risiko (enger SL) fressen die Kosten viel von 1 R. "
           "MFE = größte Bewegung in Zielrichtung bis SL oder Session-Ende.")

# ------------------------------------------------------------------ Stabilität
cA, cB = st.columns(2)
with cA:
    yrs = sorted(set(real.index.year) | set(ctrl.index.year))
    fig = go.Figure()
    for nm, e, colr_ in (("am Level", real, "#7FA7FF"), ("Zufall", ctrl, "#6B7280")):
        vals = [(e[e.index.year == y]["out1"] == "Ziel").mean() * 100 if (e.index.year == y).any() else None
                for y in yrs]
        cnt = [int((e.index.year == y).sum()) for y in yrs]
        fig.add_bar(x=[str(y) for y in yrs], y=vals, name=nm, marker_color=colr_,
                    text=[f"n={c_}" for c_ in cnt], textposition="outside")
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117", height=330,
                      barmode="group", title="1R vor SL je Jahr", yaxis=dict(ticksuffix=" %"),
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
with cB:
    if n:
        fig = go.Figure()
        fig.add_histogram(x=real["mfe_R"].clip(upper=6), nbinsx=30, name="am Level", marker_color="#7FA7FF",
                          opacity=0.8, histnorm="percent")
        fig.add_histogram(x=ctrl["mfe_R"].clip(upper=6), nbinsx=30, name="Zufall", marker_color="#6B7280",
                          opacity=0.6, histnorm="percent")
        fig.update_layout(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117", height=330,
                          barmode="overlay", title="Größte Bewegung in Zielrichtung (MFE, in R, gekappt bei 6)",
                          margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ------------------------------------------------------------------ Beispiele
with st.expander(f"Fälle ansehen ({n})"):
    if n:
        v = real.copy()
        v["Datum"] = [A.fmt_day(x) for x in v.index]
        v["Berührung"] = [f"{(lv.at[x, 'open_utc'] + pd.Timedelta(minutes=int(m))).tz_convert(dtz):%H:%M}"
                          for x, m in zip(v.index, v["t_touch"])]
        v["Entry-Zeit"] = [f"{(lv.at[x, 'open_utc'] + pd.Timedelta(minutes=int(m))).tz_convert(dtz):%H:%M}"
                           for x, m in zip(v.index, v["t_entry"])]
        show = v[["Datum", "Berührung", "Entry-Zeit", "entry", "stop", "out1", "R1", "out2", "R2"]].iloc[::-1]
        show = show.rename(columns={"entry": "Entry", "stop": "SL", "out1": "Ziel 1R", "out2": "Ziel 2R"})
        e_ = st.dataframe(A.fmt_table(show, {"Entry": "{:,.1f}", "SL": "{:,.1f}", "R1": "{:+.2f}", "R2": "{:+.2f}"}),
                          hide_index=True, width="stretch", height=320, on_select="rerun",
                          selection_mode="single-row", key="p_tbl")
        sel = e_.selection.rows if e_ and e_.selection else []
        if sel:
            d0 = show.index[sel[0]]
            r0, row = real.loc[d0], lv.loc[d0]

            def x(m):
                return (row["open_utc"] + pd.Timedelta(minutes=int(m))).tz_convert(dtz).tz_localize(None)
            risk = abs(r0["stop"] - r0["entry"])
            tgt = r0["entry"] - risk if mode == "res" else r0["entry"] + risk
            fig = session_chart(bars, row, dtz, length, tf=1, before_min=15, height=520,
                                levels=["ivb_high", "ivb_mid", "ivb_low", col],
                                title=f"{A.fmt_day(d0)} · {name} · {r0['out1']} ({r0['R1']:+.2f} R)",
                                markers=[{"x": x(r0["t_touch"]), "y": row[col], "text": "Berührung",
                                          "color": "#FFB74D"},
                                         {"x": x(r0["t_entry"]), "y": r0["entry"], "text": "Entry",
                                          "color": "#4FC3F7"}])
            for y, cl, nm in [(r0["stop"], "#E57373", "SL"), (tgt, "#81C784", "1R")]:
                fig.add_shape(type="line", x0=x(r0["t_entry"]), x1=x(min(r0["t_entry"] + 90, length - 1)),
                              y0=y, y1=y, line=dict(color=cl, width=2))
            st.plotly_chart(fig, width="stretch", config={"scrollZoom": True, "displaylogo": False})

# ------------------------------------------------------------------ Muster-Suche
st.subheader("Muster-Suche")
st.caption("Probiert alle Kombinationen aus Level × Bestätigung (keine/1m/5m/15m) × Toleranz (0 / 0,05 / 0,1 %) "
           f"durch, getrennt nach In-Sample (bis {split:%d.%m.%Y}) und Out-of-Sample. **Achtung:** Bei 120 Kombinationen "
           "liegen einige allein durch Zufall bei |z| ≥ 2. Ernst nehmen nur, was in-Sample auffällt **und** "
           "Out-of-Sample bestätigt wird.")
if st.button("🔎 Muster-Suche starten (ca. 20 s)"):
    with st.spinner("Rechne alle Kombinationen …"):
        st.session_state["p_scan"] = scan(mx, lv, days if basis == "mmt" else
                                          ev.index[ev["complete"].to_numpy(bool)
                                                   & lv["ext_avg_up"].reindex(ev.index).notna().to_numpy()],
                                          split, replace(p, mode="res"))
res = st.session_state.get("p_scan")
if res is not None:
    r = res.copy()
    r["Level"] = r["level"].map(lambda k: LEVEL_STYLE[k][0])
    r["Bestätigung"] = r["tf"].map(lambda t: "keine" if t == 0 else f"{t}m")
    r["Toleranz %"] = r["tol"]
    r["bestätigt"] = np.where((r["IS z"] >= 2) & (r["OOS z"] >= 2), "✅ IS + OOS",
                              np.where((r["IS z"] >= 2), "nur IS", ""))
    cols = ["Level", "Bestätigung", "Toleranz %", "IS n", "IS 1R %", "IS Vorteil pp", "IS z", "OOS n", "OOS 1R %",
            "OOS Vorteil pp", "OOS z", "OOS Ø R brutto", "OOS Ø R", "bestätigt"]
    r = r.sort_values("IS z", ascending=False)[cols]
    st.dataframe(A.fmt_table(r, {"Toleranz %": "{:.2f}", "IS 1R %": "{:.1f}", "IS Vorteil pp": "{:+.1f}",
                                 "IS z": "{:+.1f}", "OOS 1R %": "{:.1f}", "OOS Vorteil pp": "{:+.1f}",
                                 "OOS z": "{:+.1f}", "OOS Ø R brutto": "{:+.3f}", "OOS Ø R": "{:+.3f}"}),
                 hide_index=True, width="stretch", height=460)
    nb = int((r["bestätigt"] == "✅ IS + OOS").sum())
    st.markdown(f"**{nb} Kombination(en)** sind in beiden Zeiträumen besser als Zufall (z ≥ 2).")
