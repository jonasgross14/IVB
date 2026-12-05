"""Seite 1 · Heute: Levels, Live-Status und bedingte Quoten aus vergleichbaren Sessions."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ivb import app_state as A
from ivb.charts import LEVEL_STYLE, add_fan, session_chart
from ivb.scenarios import SCENARIOS, conditional, fan, status_text, touch_probability
from ivb.stats import analogs, wilson

A.data_panel()
sp, lp, sc = A.sidebar_params(show_scenario=True)
hist = A.load_hist()
if not len(hist):
    st.title("📈 Heute")
    st.warning("Noch keine Daten – links unter „Daten“ auf „Daten aktualisieren“ klicken.")
    st.stop()
live, live_err = A.load_live(hist)
bars = A.all_bars(hist, live)
lv, ev, mx = A.analysis(sp, lp, sc, bars, live)
tz, length = A.session_tz_and_len(sp)
dtz = A.display_tz()
MIN_CASES = int(A.stats_params().get("min_cases", 30))
IVB = sp.ivb_minutes


def clock(day, m: int) -> str:
    t = lv.at[day, "open_utc"] + pd.Timedelta(minutes=int(m))
    return f"{t.tz_convert(dtz):%H:%M}"


# ------------------------------------------------------------------ Auswahl Tag / Uhrzeit
top = st.columns([1.3, 2.2, 1.2])
days = list(lv.index[::-1][:400])
day = top[0].selectbox("Session", days, format_func=A.fmt_day, key="h_day")
row = lv.loc[day]
is_live = (day == lv.index[-1]) and not bool(row["complete"])
avail = int(row["last_m"]) + 1 if pd.notna(row["last_m"]) else 0
if is_live:
    M = max(0, (avail // 5) * 5)
    top[1].markdown(f"**Live** · Stand {clock(day, M)} ({dtz}) · letzte abgeschlossene 5m-Kerze")
    ghost = False
else:
    steps = list(range(IVB + 5, length + 1, 5))
    if st.session_state.get("h_M") not in steps:
        st.session_state["h_M"] = min(120, steps[-1])
    M = top[1].select_slider("Stand (Uhrzeit, Rückblick ohne Blick in die Zukunft)", steps,
                             format_func=lambda m: clock(day, m), key="h_M")
    ghost = top[2].toggle("Rest der Session zeigen", value=False, key="h_ghost")
if live_err and day == lv.index[-1]:
    st.caption(f"ℹ️ {live_err}")

st.title(f"📈 {A.fmt_day(day)}")
if M < IVB:
    st.info(f"IVB bildet sich noch (bis {clock(day, IVB)}). Quoten gibt es ab IVB-Ende.")
    st.plotly_chart(session_chart(bars, row, dtz, length, tf=5), width="stretch")
    st.stop()

e = ev.loc[day]
w = float(row["ivb_width"])
price = float(mx.close[mx.index.get_loc(day), M - 1]) if np.isfinite(mx.close[mx.index.get_loc(day), M - 1]) \
    else float(row["close"])

# ------------------------------------------------------------------ Vergleichsfälle
with st.sidebar.expander("🔎 Vergleichsfälle", expanded=True):
    few_basis = A.mmt_only()
    uq = st.checkbox("gleiches Breiten-Quintil", not few_basis, key="h_uq")
    upd = st.checkbox("gleiche Lage zur Vortags-IVB", not few_basis, key="h_upd")
    ust = st.checkbox("gleicher Status zur selben Uhrzeit", True, key="h_ust")
pool = A.basis(lv, ev)
idx, me = analogs(lv, ev, day, M, use_quintile=uq, use_pd=upd, use_status=ust, pool=pool)
sub = ev.loc[idx]
cond = conditional(sub, M)
n = cond["n"]
few = n < MIN_CASES


def pct(p) -> str:
    return "–" if p is None or not np.isfinite(p) else f"{p * 100:.0f} %"


def ci(p) -> str:
    """95-%-Bereich zur Quote p bei n Vergleichsfällen."""
    if p is None or not np.isfinite(p) or not n:
        return ""
    lo, hi = wilson(round(p * n), n)
    return f"{lo * 100:.0f}–{hi * 100:.0f} %"


# ------------------------------------------------------------------ Schlagzeile
def where_text() -> str:
    hi, lo = row["ivb_high"], row["ivb_low"]
    if price > hi:
        return f"Preis {price:,.0f} liegt **{(price - hi) / w:.2f} Breiten über** dem IVB-High"
    if price < lo:
        return f"Preis {price:,.0f} liegt **{(lo - price) / w:.2f} Breiten unter** dem IVB-Low"
    return f"Preis {price:,.0f} liegt **in der IVB** ({(price - lo) / w * 100:.0f} % der Breite)"


# nächstes noch nicht erreichtes Ziel in Bewegungsrichtung
side = "up" if price >= row["ivb_mid"] else "dn"
target = None
for k in ("prot", "ext_avg", "std1", "std2", "std3"):
    col = f"{k}_{side}"
    if pd.notna(row.get(col)) and not (0 <= e[f"t_{col}"] < M):
        target = col
        break
st.markdown(f"### {where_text()}.")
if target and n:
    p, med, _ = touch_probability(sub, target, M)
    lab = LEVEL_STYLE[target][0]
    st.markdown(f"<div style='font-size:1.35rem;color:#9AA4B2'>{lab} ({row[target]:,.0f}) bis Session-Ende: "
                f"<b style='color:#E6E6E6'>{pct(p)}</b> <span style='font-size:1rem'>(95 %: {ci(p)})</span>"
                f"{' · Median ' + str(int(med)) + ' min' if np.isfinite(med) else ''} "
                f"<span style='font-size:0.95rem'>· aus {n} vergleichbaren Sessions"
                f"{' ⚠️ unter ' + str(MIN_CASES) + ' Fälle' if few else ''}</span></div>",
                unsafe_allow_html=True)

# ------------------------------------------------------------------ Kennzahlen
k = st.columns(5)
k[0].metric("IVB-Breite", f"{w:,.0f} $", f"{row['ivb_width_pct']:.2f} % vom Preis", delta_color="off")
k[1].metric("Breiten-Perzentil", "–" if pd.isna(row["width_pctile"]) else f"{row['width_pctile']:.0f}",
            "–" if pd.isna(row["width_quintile"]) else f"Quintil {int(row['width_quintile'])}", delta_color="off")
k[2].metric("Lage zur Vortags-IVB", row["pd_position"] or "–")
k[3].metric("Status", status_text(me).split(" · ")[0], " · ".join(status_text(me).split(" · ")[1:]) or None,
            delta_color="off")
k[4].metric("Levels", row.get("level_src", "berechnet"),
            "aus MMT eingetragen" if str(row.get("level_src", "")).startswith("MMT") else "eigene Annäherung",
            delta_color="off")

# ------------------------------------------------------------------ Level-Liste + Chart
left, right = st.columns([1, 2.6])
order = ["std3_up", "std2_up", "std1_up", "ext_avg_up", "prot_up", "ivb_high", "ivb_mid", "ivb_low",
         "prot_dn", "ext_avg_dn", "std1_dn", "std2_dn", "std3_dn", "pd_ivb_high", "pd_ivb_mid", "pd_ivb_low"]
extra = {}
cards = []
for col in order:
    v = row.get(col)
    if v is None or pd.isna(v):
        continue
    label, color, *_ = LEVEL_STYLE[col]
    dist = (v - price) / price * 100
    tcol = f"t_{col}"
    if col in ("ivb_high", "ivb_low"):
        right_txt = ""
    elif tcol in e and 0 <= e[tcol] < M:
        right_txt = f"<span style='color:#81C784'>✓ {clock(day, e[tcol])}</span>"
        extra[col] = "  ✓"
    elif tcol in sub:
        p, med, _ = touch_probability(sub, col, M)
        right_txt = (f"<b style='font-size:1.1rem'>{pct(p)}</b>"
                     f"<br><span style='color:#7A8290;font-size:0.75rem'>{ci(p)}"
                     f"{' · Median ' + str(int(med)) + ' min' if np.isfinite(med) else ''}</span>")
        extra[col] = f"  · {pct(p)}"
    else:
        right_txt = ""
    cards.append(
        f"<div style='display:flex;justify-content:space-between;align-items:center;padding:5px 10px;"
        f"border-left:3px solid {color};margin:3px 0;background:#151922;border-radius:4px'>"
        f"<div><span style='color:{color};font-weight:600'>{label}</span>"
        f"<br><span style='color:#C9CED6'>{v:,.1f}</span> "
        f"<span style='color:#7A8290;font-size:0.8rem'>{dist:+.2f} %</span></div>"
        f"<div style='text-align:right'>{right_txt}</div></div>")
with left:
    st.markdown(f"**Levels · Berührung bis Session-Ende**  \n"
                f"<span style='color:#7A8290;font-size:0.85rem'>aus {n} Sessions"
                f"{' ⚠️' if few else ''} · ✓ = schon erreicht</span>", unsafe_allow_html=True)
    st.markdown("".join(cards), unsafe_allow_html=True)

with right:
    fig = session_chart(bars, row, dtz, length, tf=5, upto_m=M, ghost_rest=ghost, label_extra=extra,
                        height=720, title=f"BTCUSDT 5m · Stand {clock(day, M)} ({dtz})")
    fz = fan(mx, lv, idx, M) if n >= 5 else None
    if fz is not None:
        add_fan(fig, fz, row["open_utc"], dtz, price, w, tf=5)
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.06, x=0, bgcolor="rgba(0,0,0,0)"))
    st.plotly_chart(fig, width="stretch", config={"scrollZoom": True, "displaylogo": False})
    if fz is None:
        st.caption("Fächer erst ab 5 Vergleichsfällen.")
    else:
        st.caption("Fächer: weiterer Verlauf der Vergleichs-Sessions ab jetzt, in IVB-Breiten auf den heutigen "
                   "Preis übertragen. Dunkel = Hälfte war hier (25–75 %), hell = meist (10–90 %).")

# ------------------------------------------------------------------ Bedingte Quoten
st.subheader("Was passierte in vergleichbaren Sessions?")
crit = [x for x, on in [("gleiches Quintil", uq), ("gleiche PD-Lage", upd),
                        (f"Status „{status_text(me)}“ um {clock(day, M)}", ust)] if on]
msg = (f"**{n} Sessions** vor {A.fmt_day(day)} · " + (" · ".join(crit) or "keine Zusatzbedingung")
       + (" · nur Sessions mit MMT-Werten" if A.mmt_only() else " · ganze Historie"))
if few:
    st.warning(f"⚠️ Nur {n} Fälle (< {MIN_CASES}). Quoten sind unsicher – Bedingungen links lockern.")
else:
    st.caption(msg)
if n == 0:
    st.stop()
if few:
    st.caption(msg)

c1, c2 = st.columns([1.2, 1])
with c1:
    sc_ = pd.Series(cond["scenarios"]).rename(index=SCENARIOS)
    cnt = sub["scenario"].value_counts().reindex(list(SCENARIOS)).fillna(0).astype(int)
    fig = go.Figure(go.Bar(x=sc_.values * 100, y=sc_.index, orientation="h",
                           marker_color=["#5C6BC0", "#26A69A", "#FFA726", "#EF5350", "#AB47BC", "#8D6E63", "#78909C"],
                           text=[f"{v * 100:.0f} %  ({ci(v)}, n={c})" for v, c in zip(sc_.values, cnt.values)],
                           textposition="outside"))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117", height=300,
                      margin=dict(l=10, r=60, t=30, b=10), title="Szenario bis Session-Ende",
                      xaxis=dict(range=[0, 110], ticksuffix=" %", gridcolor="#262A33"),
                      yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
with c2:
    rows = []
    for key, name in [("ext_avg", "EXT AVG"), ("std1", "STD-1"), ("std2", "STD-2")]:
        for s_, sn in [("up", "UP"), ("dn", "DN")]:
            done = 0 <= e[f"t_{key}_{s_}"] < M
            pk = cond[f"p_{key}_{s_}"]
            rows.append({"Ziel": f"{name} {sn}", "Wahrscheinlichkeit": "✓ erreicht" if done else pct(pk),
                         "95 %-Bereich": "" if done else ci(pk),
                         "Median bis Ziel": "–" if done or not np.isfinite(cond[f"med_{key}_{s_}"])
                         else f"{cond[f'med_{key}_{s_}']:.0f} min"})
    rows.append({"Ziel": "Rücklauf in IVB", "Wahrscheinlichkeit": pct(cond["p_return"]),
                 "95 %-Bereich": ci(cond["p_return"]), "Median bis Ziel": ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Fallzahl je Zeile: {n}. Zeit = Minuten ab {clock(day, M)} (nur Sessions, die das Ziel "
               "erst danach erreichten).")

with st.expander(f"Die {n} Vergleichs-Sessions"):
    t = pd.DataFrame({"Szenario": sub["scenario"].map(SCENARIOS),
                      "Breite": lv.loc[idx, "ivb_width"].round(0),
                      "PD-Lage": lv.loc[idx, "pd_position"]}, index=idx)[::-1]
    t.index = [A.fmt_day(d) for d in t.index]
    st.dataframe(t, width="stretch", height=300)
