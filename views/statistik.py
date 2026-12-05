"""Seite 2 · Statistik: Szenarien, Trefferquoten und Verhalten an den Levels über die Historie."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ivb import app_state as A
from ivb.scenarios import SCENARIOS
from ivb.patterns import level_vs_random
from ivb.stats import confluence, fade_at_ext, level_reactions, time_to_targets, wilson

A.data_panel()
sp, lp, sc = A.sidebar_params(show_scenario=True)
hist = A.load_hist()
if not len(hist):
    st.stop()
live, _ = A.load_live(hist)
bars = A.all_bars(hist, live)
lv, ev, mx = A.analysis(sp, lp, sc, bars, live)
MIN_CASES = int(A.stats_params().get("min_cases", 30))

st.title("📊 Statistik")
st.caption("Jede Kennzahl mit Fallzahl. Datenbasis umschaltbar unter ⚙️ Definitionen "
           "(„Nur Sessions mit MMT-Werten“).")

base = A.basis(lv, ev)
if len(base) == 0:
    st.warning("Keine Sessions mit MMT-Werten. Werte auf der Seite Validierung eintragen "
               "oder unter ⚙️ Definitionen „Nur Sessions mit MMT-Werten“ ausschalten.")
    st.stop()
L = lv.loc[base]

# ------------------------------------------------------------------ Filter
with st.sidebar.expander("🔎 Filter", expanded=True):
    d0, d1 = base.min().date(), base.max().date()
    rng = st.date_input("Zeitraum", (d0, d1), min_value=d0, max_value=d1, key="s_rng")
    qs = st.multiselect("IVB-Breiten-Quintil", [1, 2, 3, 4, 5], key="s_q",
                        help="1 = schmal … 5 = breit (Perzentil nur aus früheren Sessions)")
    wds = st.multiselect("Wochentag", list(range(7)), format_func=lambda i: A.WOCHENTAGE[i], key="s_wd")
    pds = st.multiselect("Lage zur Vortags-IVB", ["darüber", "überlappend", "darunter"], key="s_pd")
    conf_usd = st.number_input("Konfluenz: PD-Level innerhalb X $ von EXT AVG", 0, 5000,
                               int(A.stats_params().get("confluence_usd", 150)), 25, key="s_cx")
    conf = st.radio("Konfluenz", ["egal", "ja", "nein"], horizontal=True, key="s_conf")

m = pd.Series(True, index=base)
if isinstance(rng, tuple) and len(rng) == 2:
    m &= (base >= pd.Timestamp(rng[0])) & (base <= pd.Timestamp(rng[1]))
if qs:
    m &= L["width_quintile"].isin(qs)
if wds:
    m &= L["weekday"].isin(wds)
if pds:
    m &= L["pd_position"].isin(pds)
if conf != "egal":
    cf = confluence(L, conf_usd)
    m &= cf if conf == "ja" else ~cf
sel = base[m.to_numpy()]
E = ev.loc[sel]
n = len(E)
if n == 0:
    st.warning("Keine Sessions für diese Filter.")
    st.stop()
(st.warning if n < MIN_CASES else st.caption)(A.basis_caption(sel)
                                              + (f" ⚠️ unter {MIN_CASES} Fällen" if n < MIN_CASES else ""))

DARK = dict(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117")

# ------------------------------------------------------------------ Szenarien
c1, c2 = st.columns([1.1, 1])
with c1:
    cnt = E["scenario"].value_counts().reindex(list(SCENARIOS)).fillna(0).astype(int)
    fig = go.Figure(go.Bar(x=cnt.values / n * 100, y=[SCENARIOS[k] for k in cnt.index], orientation="h",
                           text=[f"{v / n * 100:.1f} %  (n={v})" for v in cnt.values], textposition="outside",
                           marker_color="#5C6BC0"))
    fig.update_layout(**DARK, height=330, title="Szenario-Häufigkeit", margin=dict(l=10, r=70, t=40, b=10),
                      xaxis=dict(ticksuffix=" %", range=[0, max(cnt.values / n * 100) * 1.35 + 1]),
                      yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
with c2:
    st.markdown("**Szenario-Definition**")
    st.caption("A: PROT auf keiner Seite berührt · B: PROT mit Akzeptanz gebrochen, kein Rücklauf in die IVB · "
               "C: PROT gestochen ohne Akzeptanz, 15m-Close zurück in der IVB · D: STD-2 erreicht · "
               "E: PROT auf beiden Seiten berührt · F: Akzeptanz, danach Rücklauf in die IVB · "
               "G: gestochen, weder Akzeptanz noch Rücklauf. Priorität E › A › D › B › F › C › G.")
    st.caption(f"Akzeptanz = {sc.accept_bars} aufeinanderfolgende {sc.accept_tf_minutes}m-Closes jenseits PROT. "
               f"Rücklauf = {dict(close_1m='1m-Close', touch='Berührung', close_15m='15m-Close')[sc.reentry]} "
               "in der IVB.")

# ------------------------------------------------------------------ Level-Verhalten
st.subheader("Funktionieren die Levels? – Verhalten bei Berührung")
lr = level_reactions(E)
cA, cB = st.columns([1.25, 1])
with cA:
    st.dataframe(A.fmt_table(lr, {"Berührt n": "{:.0f}", "Berührt %": "{:.1f}", "Weiter zum nächsten %": "{:.1f}",
                                  "Zurück in IVB %": "{:.1f}", "Median Minute": "{:.0f}"}),
                 hide_index=True, width="stretch", height=390)
    st.caption("Berührt = Anteil aller Sessions. „Weiter“ und „Zurück in IVB“ beziehen sich auf die Sessions, "
               "die das Level berührt haben (Fallzahl = Berührt n). Median Minute = Minuten ab Session-Open.")
with cB:
    t = lr.copy()
    t["Level "] = t["Seite"] + " " + t["Level"]
    fig = go.Figure()
    fig.add_bar(y=t["Level "], x=t["Weiter zum nächsten %"], name="weiter zum nächsten Level",
                orientation="h", marker_color="#26A69A")
    fig.add_bar(y=t["Level "], x=t["Zurück in IVB %"], name="zurück in die IVB", orientation="h",
                marker_color="#EF5350")
    fig.update_layout(**DARK, height=420, barmode="group", margin=dict(l=10, r=10, t=40, b=10),
                      title="Nach Berührung: weiter oder zurück?", xaxis=dict(ticksuffix=" %"),
                      yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.12))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ------------------------------------------------------------------ Level gegen Zufall
st.subheader("Halten die Levels besser als Zufall?")
r_w = st.slider("Drehung / Durchbruch messen ab (IVB-Breiten)", 0.1, 1.0, 0.25, 0.05, key="s_rw",
                help="Gehalten = nach der ersten Berührung dreht der Preis diese Strecke zurück, bevor er dieselbe "
                     "Strecke durch das Level läuft.")


@st.cache_data(show_spinner="Vergleiche mit Zufallslevels …", max_entries=16)
def _lvr(key, r_w, _mx, _lv, _sel):
    return level_vs_random(_mx, _lv, _sel, r_w)


lvr = _lvr((A.hist_version(), A._ref_version(), A.use_mmt(), sp, lp, tuple(sel[[0, -1]]), len(sel)), r_w, mx, lv, sel)
st.dataframe(A.fmt_table(lvr, {"Berührungen": "{:.0f}", "hält %": "{:.1f}", "Zufall hält %": "{:.1f}",
                               "Vorteil pp": "{:+.1f}", "z": "{:+.1f}"}), hide_index=True, width="stretch")
st.caption("Zufall = dieselbe Messung an Level ± 0,25 / 0,5 IVB-Breiten in denselben Sessions. "
           "Vorteil = Differenz in Prozentpunkten. Erst ab |z| ≥ 2 ist der Unterschied wahrscheinlich kein Zufall.")

# ------------------------------------------------------------------ Fade / Zeit bis Ziel
c3, c4 = st.columns([1, 1.3])
with c3:
    st.markdown("**Fade-Quote an EXT AVG**")
    st.dataframe(A.fmt_table(fade_at_ext(E), {"Fade zurück in IVB %": "{:.1f}", "weiter bis STD-1 %": "{:.1f}"}),
                 hide_index=True, width="stretch")
    st.caption("Fade = nach der ersten Berührung von EXT AVG schließt eine 1m-Kerze wieder in der IVB.")
with c4:
    tt = time_to_targets(E)
    if len(tt):
        fig = px.box(tt, x="Minuten", y="Ziel", color="Seite", points=False,
                     color_discrete_map={"UP": "#26A69A", "DN": "#EF5350"})
        fig.update_layout(**DARK, height=300, margin=dict(l=10, r=10, t=40, b=10),
                          title="Zeit vom PROT-Stich bis zum Ziel (Minuten)")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        med = tt.groupby(["Seite", "Ziel"])["Minuten"].agg(["count", "median"]).reset_index()
        st.caption(" · ".join(f"{r.Seite} {r.Ziel}: Median {r['median']:.0f} min (n={r['count']})"
                              for _, r in med.iterrows()))

# ------------------------------------------------------------------ Stabilität nach Jahr
st.subheader("Stabilität über die Jahre")
yr = E.index.year
rows = []
for y in sorted(set(yr)):
    e = E[yr == y]
    rows.append({"Jahr": y, "Sessions": len(e),
                 **{SCENARIOS[k].split(" · ")[0]: (e["scenario"] == k).mean() * 100 for k in SCENARIOS},
                 "EXT AVG berührt %": ((e["t_ext_avg_up"] >= 0) | (e["t_ext_avg_dn"] >= 0)).mean() * 100,
                 "STD-1 berührt %": ((e["t_std1_up"] >= 0) | (e["t_std1_dn"] >= 0)).mean() * 100,
                 "STD-2 berührt %": ((e["t_std2_up"] >= 0) | (e["t_std2_dn"] >= 0)).mean() * 100})
st.dataframe(pd.DataFrame(rows).style.format(precision=1), hide_index=True, width="stretch")
st.caption("Szenario-Spalten in % der Sessions des Jahres. Schwanken die Werte stark, ist die Kennzahl "
           "nicht stabil genug, um darauf zu handeln.")
