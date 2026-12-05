"""Seite 3 · Backtest der Regeln B, C, D (1m-Ausführung, In-Sample vs. Out-of-Sample)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ivb import app_state as A
from ivb.backtest import BTParams, metrics, run
from ivb.charts import session_chart

A.data_panel()
sp, lp, sc = A.sidebar_params(show_scenario=True)
hist = A.load_hist()
if not len(hist):
    st.stop()
live, _ = A.load_live(hist)
bars = A.all_bars(hist, live)
lv, ev, mx = A.analysis(sp, lp, sc, bars, live)
cfg = A.get_cfg()["backtest"]
tz, length = A.session_tz_and_len(sp)
dtz = A.display_tz()

st.title("🧪 Backtest")
st.info("**Parameter nur anhand In-Sample wählen.** Out-of-Sample ist die Prüfung – "
        "wer dort nachjustiert, misst nur noch Glück.")

# ------------------------------------------------------------------ Regeln & Regler
with st.sidebar.expander("🧪 Backtest", expanded=True):
    rules = st.multiselect("Regeln", ["B", "C", "D"], default=["B", "C", "D"], key="b_rules",
                           format_func={"B": "B · Ausbruch (Retest PROT)", "C": "C · Gescheiterter Ausbruch",
                                        "D": "D · Fade an EXT AVG"}.get)
    b_stop = st.radio("B: SL", ["edge", "mid"], horizontal=True, key="b_bs",
                      format_func={"edge": "IVB-Rand", "mid": "IVB-Mitte"}.get)
    c_tp = st.radio("C: TP", ["mid", "opposite"], horizontal=True, key="b_ct",
                    format_func={"mid": "IVB-Mitte", "opposite": "Gegenseite"}.get)
    d_tp = st.radio("D: TP", ["prot", "edge"], horizontal=True, key="b_dt",
                    format_func={"prot": "PROT", "edge": "IVB-Rand"}.get)
    rr_on = st.toggle("Mindest-CRV", value=bool(cfg["min_rr_enabled"]), key="b_rron")
    rr = st.slider("Mindest-CRV (R)", 0.5, 5.0, float(cfg["min_rr"]), 0.25, key="b_rr", disabled=not rr_on)
    fee = st.number_input("Gebühr pro Seite (%)", 0.0, 0.2, float(cfg["fee_pct"]), 0.005, format="%.3f", key="b_fee")
    slip = st.number_input("Slippage pro Seite (%)", 0.0, 0.2, float(cfg["slippage_pct"]), 0.005, format="%.3f",
                           key="b_slip")
    is_end = pd.Timestamp(cfg["in_sample_end"])

h, mnt = map(int, cfg["last_entry"].split(":"))
o_h, o_m = map(int, (sp.fixed_utc_open if sp.mode == "fixed_utc" else sp.open).split(":"))
last_entry_m = (h * 60 + mnt) - (o_h * 60 + o_m) if sp.mode == "new_york" else 360
p = BTParams(rules=tuple(rules), b_stop=b_stop, c_target=c_tp, d_target=d_tp, min_rr=rr, min_rr_enabled=rr_on,
             fee_pct=fee, slippage_pct=slip, last_entry_m=last_entry_m)
st.caption(f"Aktuell: PROT-Faktor {lp.prot_factor} · Lookback N {lp.lookback} · Akzeptanz K {sc.accept_bars} "
           f"(links unter ⚙️ Definitionen) · keine Entries nach Minute {last_entry_m} der Session · "
           f"Kosten hin+zurück {2 * (fee + slip):.3f} %.")


@st.cache_data(show_spinner="Backtest läuft …", max_entries=24)
def _run(key, p: BTParams, _mx, _lv, _ev, _days):
    return run(_mx, _lv, _ev, p, sp.ivb_minutes, days=_days)


days = A.basis(lv, ev)
st.caption(A.basis_caption(days))
if len(days) == 0:
    st.warning("Keine Sessions in der Datenbasis.")
    st.stop()
if A.mmt_only():
    # wenige Sessions: erste Hälfte In-Sample, zweite Hälfte Out-of-Sample
    is_end = days[(len(days) - 1) // 2]
    st.caption(f"In-Sample: bis {is_end:%d.%m.%Y} · Out-of-Sample: danach. Bei so wenigen Trades sind die Zahlen "
               "nur ein erster Eindruck, keine Statistik.")
key = (A.hist_version(), A._ref_version(), A.use_mmt(), A.mmt_only(), sp, lp, sc)
tr = _run(key, p, mx, lv, ev, days)
if tr.empty:
    st.warning("Keine Trades mit diesen Einstellungen.")
    st.stop()
tr["Phase"] = np.where(tr["session"] <= is_end, "In-Sample", "Out-of-Sample")

# ------------------------------------------------------------------ Kennzahlen
rows = []
for rule in ["Alle", *rules]:
    t = tr if rule == "Alle" else tr[tr["rule"] == rule]
    for ph in ["In-Sample", "Out-of-Sample"]:
        mt = metrics(t[t["Phase"] == ph])
        rb = t.loc[t["Phase"] == ph, "R_brutto"]
        rows.append({"Regel": rule, "Phase": ph, **mt, "Ø R brutto": rb.mean() if len(rb) else np.nan})
mt = pd.DataFrame(rows)
mt = mt.astype({c: float for c in mt.columns if c not in ("Regel", "Phase")})
st.dataframe(A.fmt_table(mt, {"Trades": "{:.0f}", "Trefferquote %": "{:.1f}", "Ø R": "{:+.3f}",
                             "Ø R brutto": "{:+.3f}", "Summe R": "{:+.1f}", "Profit-Faktor": "{:.2f}",
                             "Max. Drawdown R": "{:.1f}", "Längste Verlustserie": "{:.0f}"}),
             hide_index=True, width="stretch")
st.caption("R = Ergebnis / Risiko (Entry ↔ SL), nach Kosten. „Ø R brutto“ = ohne Gebühren und Slippage. "
           "Bei schmaler IVB fressen die Kosten einen großen Teil von 1 R.")

# ------------------------------------------------------------------ Equity
fig = go.Figure()
for rule in rules:
    t = tr[tr["rule"] == rule]
    fig.add_trace(go.Scatter(x=t["session"], y=t["R"].cumsum(), mode="lines", name=f"Regel {rule}"))
fig.add_trace(go.Scatter(x=tr["session"], y=tr["R"].cumsum(), mode="lines", name="Alle",
                         line=dict(color="#E6E6E6", width=2)))
fig.add_vrect(x0=is_end, x1=tr["session"].max(), fillcolor="rgba(120,160,255,0.06)", line_width=0,
              annotation_text="Out-of-Sample", annotation_position="top left")
fig.update_layout(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117", height=380,
                  title="Equity in R (kumuliert)", margin=dict(l=10, r=10, t=40, b=10),
                  legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

# ------------------------------------------------------------------ Trade-Liste
st.subheader("Trades")
view = tr.copy()
view["Datum"] = [A.fmt_day(d) for d in view["session"]]
view["Entry-Zeit"] = [f"{(lv.at[d, 'open_utc'] + pd.Timedelta(minutes=int(m))).tz_convert(dtz):%H:%M}"
                      for d, m in zip(view["session"], view["entry_m"])]
view["Dauer min"] = view["exit_m"] - view["entry_m"]
cols = ["Datum", "Phase", "rule", "side", "Entry-Zeit", "entry", "sl", "tp", "exit", "exit_reason", "crv",
        "R", "R_brutto", "Dauer min"]
view = view[cols].iloc[::-1].rename(columns={"rule": "Regel", "side": "Richtung", "entry": "Entry", "sl": "SL",
                                            "tp": "TP", "exit": "Exit", "exit_reason": "Ausstieg", "crv": "CRV"})
evt = st.dataframe(view.style.format({"Entry": "{:,.1f}", "SL": "{:,.1f}", "TP": "{:,.1f}", "Exit": "{:,.1f}",
                                      "CRV": "{:.2f}", "R": "{:+.2f}", "R_brutto": "{:+.2f}"}),
                   hide_index=True, width="stretch", height=380, on_select="rerun", selection_mode="single-row",
                   key="b_tbl")
st.download_button("Trades als CSV", view.to_csv(sep=";", decimal=",", index=False), "ivb_backtest_trades.csv",
                   "text/csv")

sel = evt.selection.rows if evt and evt.selection else []
if sel:
    t = tr.iloc[::-1].iloc[sel[0]]
    row = lv.loc[t["session"]]
    o = row["open_utc"]

    def x(m):
        return (o + pd.Timedelta(minutes=int(m))).tz_convert(dtz).tz_localize(None)

    fig = session_chart(bars, row, dtz, length, tf=1, before_min=15, height=520,
                        levels=["ivb_high", "ivb_mid", "ivb_low", "prot_up", "prot_dn", "ext_avg_up", "ext_avg_dn",
                                "std1_up", "std1_dn"],
                        title=f"{A.fmt_day(t['session'])} · Regel {t['rule']} · {t['side']} · {t['R']:+.2f} R",
                        markers=[{"x": x(t["entry_m"]), "y": t["entry"], "text": "Entry", "color": "#4FC3F7",
                                  "symbol": "triangle-up" if t["side"] == "Long" else "triangle-down"},
                                 {"x": x(t["exit_m"]), "y": t["exit"], "text": t["exit_reason"],
                                  "color": "#81C784" if t["R"] > 0 else "#E57373", "symbol": "x"}])
    for y, c, name in [(t["sl"], "#E57373", "SL"), (t["tp"], "#81C784", "TP")]:
        fig.add_shape(type="line", x0=x(t["entry_m"]), x1=x(t["exit_m"]), y0=y, y1=y,
                      line=dict(color=c, width=2))
        fig.add_annotation(x=x(t["entry_m"]), y=y, text=name, showarrow=False, xanchor="right",
                           font=dict(color=c))
    st.plotly_chart(fig, width="stretch", config={"scrollZoom": True, "displaylogo": False})
else:
    st.caption("Zeile anklicken → Mini-Chart mit Entry, SL und TP (1m).")
