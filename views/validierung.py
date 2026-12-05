"""Seite 5 · Validierung: letzte 10 Sessions mit allen Levels + Abgleich mit MMT-Referenzwerten."""
import pandas as pd
import streamlit as st

from ivb import app_state as A
from ivb.charts import session_chart
from ivb.validation import (LABELS, REF_PATH, compare, delete_entry, load_reference, mmt_factors,
                            save_entry, variant_scan)

A.data_panel()
sp, lp, sc = A.sidebar_params()

st.title("✅ Validierung")
st.caption("Levels der letzten Sessions zum Abgleich mit dem MMT-Indikator. "
           "Alle EXT-Werte nutzen nur abgeschlossene Sessions *vor* der jeweiligen Session.")

hist = A.load_hist()
if not len(hist):
    st.stop()
live, live_err = A.load_live(hist)
bars = A.all_bars(hist, live)
lv = A.sessions_and_levels(sp, lp, bars, live)
tz, length = A.session_tz_and_len(sp)
if live_err:
    st.info(f"ℹ️ {live_err} – angezeigt wird der Stand der Historie.")

n_show = st.slider("Anzahl Sessions", 5, 30, 10)
cols = ["ivb_high", "ivb_mid", "ivb_low", "prot_up", "prot_dn", "ext_avg_up", "ext_avg_dn",
        "std1_up", "std1_dn", "std2_up", "std2_dn", "std3_up", "std3_dn",
        "pd_ivb_high", "pd_ivb_mid", "pd_ivb_low"]
t = lv[cols].tail(n_show).iloc[::-1].copy()
t.insert(0, "Breite", lv["ivb_width"])
t.insert(1, "Status", lv["complete"].map({True: "abgeschlossen", False: "läuft"}))
t.index = [A.fmt_day(d) for d in t.index]
t = t.rename(columns=LABELS)
st.dataframe(t.style.format(precision=1, thousands=".", decimal=","), width="stretch", height=420)
st.download_button("CSV exportieren", t.to_csv(sep=";", decimal=","), "ivb_levels_letzte_sessions.csv", "text/csv")

with st.expander("Statistik-Basis je Session (Mittelwert/Std der Extensions)"):
    b = lv[["avg_up", "std_up", "n_up", "avg_dn", "std_dn", "n_dn", "stat_through"]].tail(n_show).iloc[::-1]
    b.index = [f"{d:%d.%m.%Y}" for d in b.index]
    unit = "Breiten" if lp.ext_unit == "width" else "$"
    st.caption(f"Einheit: {unit}. „stat_through“ = letzte Session, die in die Statistik eingeht.")
    st.dataframe(b, width="stretch")

# ------------------------------------------------------------------ MMT-Abgleich
st.subheader("Abgleich mit MMT-Referenzwerten")
ref = load_reference()
if not ref:
    st.info("Keine Referenzwerte in reference/mmt_reference.yaml.")
else:
    if sp.mode != "fixed_utc":
        st.caption("Hinweis: MMT rechnet mit fester UTC-Zeit (14:30–21:00). Im Winter identisch mit "
                   "09:30–16:00 New York, im Sommer nicht.")
    c = compare(lv, ref)
    show = c.drop(columns="key")
    st.dataframe(
        show.style.format({"MMT": "{:,.1f}", "Berechnet": "{:,.1f}", "Diff $": "{:+,.1f}", "Diff %": "{:+.2f}"})
        .map(lambda v: "color:#81C784" if isinstance(v, float) and abs(v) < 0.05 else
             ("color:#FFB74D" if isinstance(v, float) and abs(v) < 0.5 else "color:#E57373"),
             subset=["Diff %"]),
        width="stretch", hide_index=True, height=min(36 * (len(show) + 1) + 4, 900))
    missing = sorted({str(d.date()) for d in ref if d not in lv.index})
    if missing:
        st.caption(f"Für {', '.join(missing)} sind noch keine Kursdaten vorhanden "
                   "(Tagesdatei erscheint am Folgetag, heute nur über Live-API).")

    with st.expander("Welche EXT-Variante liegt am nächsten an MMT?"):
        st.caption("Mittlere absolute Abweichung der EXT-Levels (AVG, STD-1/2/3) zu den Referenzwerten. "
                   "Die Tabelle ist nur eine Orientierung – die Varianten sind links unter „Definitionen“ einstellbar.")
        lbs = st.multiselect("Lookbacks prüfen", list(range(5, 21)), default=[lp.lookback])
        sessions = A.sessions_and_levels(sp, lp, bars, live)
        st.dataframe(variant_scan(sessions, ref, lp, lbs or [lp.lookback]).head(20)
                     .style.format({"Ø |Diff| $": "{:,.0f}", "Ø |Diff| %": "{:.2f}", "max |Diff| $": "{:,.0f}"}),
                     width="stretch", hide_index=True)

# ------------------------------------------------------------------ Annäherung vs. MMT
with st.expander("Reicht die eigene Annäherung für die Statistik?", expanded=False):
    from ivb.scenarios import build_matrices, session_events
    from ivb.stats import source_agreement
    from ivb.validation import apply_mmt
    lvm = apply_mmt(lv, ref) if ref else None
    if lvm is None:
        st.info("Noch keine MMT-Werte.")
    else:
        mdays = lvm.index[lvm["level_src"].str.startswith("MMT") & lvm["complete"]]
        if len(mdays):
            mxs = build_matrices(bars, sp, mdays)
            ag, same = source_agreement(session_events(mxs, lv.loc[mdays], sc), session_events(mxs, lvm.loc[mdays], sc),
                                        mdays)
            st.markdown(f"An **{len(mdays)} MMT-Tagen**: gleiches Szenario an **{same * 100:.0f} %** der Tage.")
            st.dataframe(A.fmt_table(ag, {"gleich (ja/nein) %": "{:.0f}", "Ø Zeitdifferenz min": "{:.1f}"}),
                         hide_index=True, width="stretch")
            st.caption("„gleich“ = an wie viel % der Tage beide Varianten übereinstimmen, ob das Level berührt "
                       "wurde. Liegt das dauerhaft nahe 100 %, ist die ganze Historie mit angenäherten Levels "
                       "für Statistik brauchbar.")

# ------------------------------------------------------------------ MMT-Werte eintragen
st.subheader("MMT-Werte eintragen")
st.caption("Täglich die Werte aus dem MMT-Indikator ablesen und hier eintragen. Eine Seite genügt – "
           "MMT zeichnet PROT und EXT symmetrisch. Die App nutzt die Werte für Chart und Levels "
           "(Schalter unter ⚙️ Definitionen) und jeder Tag verbessert die Datenbasis für den Formel-Abgleich.")
ref_now = load_reference()
days = list(lv.index[::-1][:30])
c1, c2 = st.columns([2, 1])
day = c1.selectbox("Session", days, format_func=lambda d: A.fmt_day(d) + ("  ✓ eingetragen" if d in ref_now else ""),
                   key="mmt_day")
side = c2.radio("Seite", ["up", "dn"], horizontal=True, format_func={"up": "UP (über IVB)", "dn": "DN (unter IVB)"}.get,
                key="mmt_side")
r = lv.loc[day]
st.caption(f"IVB (berechnet): High {r['ivb_high']:,.1f} · Mid {r['ivb_mid']:,.1f} · Low {r['ivb_low']:,.1f} · "
           f"Breite {r['ivb_width']:,.1f} – sollte exakt mit MMT übereinstimmen.")
old = ref_now.get(day, {})
cols_in = st.columns(4)
vals = {}
for col, (key, lab) in zip(cols_in, [("prot", "PROT"), ("ext_avg", "EXT AVG"), ("std1", "STD-1"), ("std2", "STD-2")]):
    k = f"{key}_{side}"
    vals[k] = col.number_input(f"{lab} {side.upper()}", value=old.get(k), step=0.1, format="%.1f",
                               key=f"mmt_{k}_{day.date()}")
f = mmt_factors({k: v for k, v in vals.items() if v is not None}, r["ivb_high"], r["ivb_low"])
if f:
    st.caption("Faktoren in IVB-Breiten: " + " · ".join(f"{n} {v:.4f}" for n, v in
               [("PROT", f.get("prot")), ("EXT AVG", f.get("avg")), ("STD-Abstand", f.get("std"))] if v is not None))
b1, b2, b3 = st.columns(3)
if b1.button("💾 Speichern", type="primary", disabled=not any(v is not None for v in vals.values())):
    save_entry(day, {**{k: v for k, v in vals.items() if v is not None},
                     "ivb_high": r["ivb_high"], "ivb_mid": r["ivb_mid"], "ivb_low": r["ivb_low"]})
    st.success(f"Gespeichert für {A.fmt_day(day)}.")
    st.rerun()
if day in ref_now and b2.button("🗑️ Eintrag löschen"):
    delete_entry(day)
    st.rerun()
if REF_PATH.exists():
    b3.download_button("⬇️ Referenzdatei", REF_PATH.read_bytes(), "mmt_reference.yaml", "text/yaml",
                       help="Datei mit allen eingetragenen MMT-Werten – z. B. zum Weitergeben an Claude.")
st.caption(f"{len(ref_now)} Tage mit MMT-Werten in reference/mmt_reference.yaml.")

# ------------------------------------------------------------------ Chart
st.subheader("Chart einer Session")
dates = list(lv.index[::-1][:60])
sel = st.selectbox("Session", dates, format_func=A.fmt_day)
row = A.levels_for_display(sp, lp, bars, live).loc[sel]
if row.get("level_src", "berechnet") != "berechnet":
    st.caption(f"Levels im Chart: {row['level_src']}")
fig = session_chart(bars, row, A.display_tz(), length, tf=A.get_cfg()["display"]["chart_tf_minutes"],
                    title=f"BTCUSDT · {A.fmt_day(sel)} · Zeitachse {A.display_tz()}")
st.plotly_chart(fig, width="stretch", config={"scrollZoom": True, "displaylogo": False})
