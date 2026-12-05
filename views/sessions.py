"""Seite 4 · Sessions: alle Sessions mit Werten und Szenario, filter- und sortierbar."""
import pandas as pd
import streamlit as st

from ivb import app_state as A
from ivb.charts import session_chart
from ivb.scenarios import LADDER_NAMES, SCENARIOS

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

st.title("🗂️ Sessions")
t = pd.DataFrame(index=lv.index)
t["Datum"] = lv.index.date
t["Tag"] = [A.WOCHENTAGE[d.weekday()] for d in lv.index]
t["Szenario"] = ev["scenario"].map(SCENARIOS)
t["Status"] = lv["complete"].map({True: "fertig", False: "läuft"})
t["Levels"] = lv.get("level_src", "berechnet")
for c, n in [("ivb_high", "IVB High"), ("ivb_mid", "IVB Mid"), ("ivb_low", "IVB Low"), ("ivb_width", "Breite"),
             ("width_pctile", "Perzentil"), ("width_quintile", "Quintil"), ("pd_position", "PD-Lage"),
             ("prot_up", "PROT UP"), ("prot_dn", "PROT DN"), ("ext_avg_up", "EXT AVG UP"),
             ("ext_avg_dn", "EXT AVG DN"), ("std1_up", "STD-1 UP"), ("std1_dn", "STD-1 DN"),
             ("std2_up", "STD-2 UP"), ("std2_dn", "STD-2 DN"), ("std3_up", "STD-3 UP"), ("std3_dn", "STD-3 DN"),
             ("ext_up_w", "Ext UP (Breiten)"), ("ext_dn_w", "Ext DN (Breiten)"), ("open", "Open"),
             ("close", "Close")]:
    t[n] = lv[c]
t["max. Level UP"] = ev["ext_level_up"].map(LADDER_NAMES)
t["max. Level DN"] = ev["ext_level_dn"].map(LADDER_NAMES)
t["Quintil"] = t["Quintil"].astype("Int64")
t = t.loc[t.index.isin(A.basis(lv, ev)) | ~lv["complete"].reindex(t.index).astype(bool)] if A.mmt_only() else t
t = t.iloc[::-1]

f = st.columns([1.4, 2, 1, 1])
d0, d1 = t["Datum"].min(), t["Datum"].max()
rng = f[0].date_input("Zeitraum", (d0 if A.mmt_only() else max(d0, d1 - __import__("datetime").timedelta(days=90)), d1),
                      min_value=d0, max_value=d1)
scn = f[1].multiselect("Szenario", list(SCENARIOS.values()))
qs = f[2].multiselect("Quintil", [1, 2, 3, 4, 5])
pdl = f[3].multiselect("PD-Lage", ["darüber", "überlappend", "darunter"])
m = pd.Series(True, index=t.index)
if isinstance(rng, tuple) and len(rng) == 2:
    m &= (t["Datum"] >= rng[0]) & (t["Datum"] <= rng[1])
if scn:
    m &= t["Szenario"].isin(scn)
if qs:
    m &= t["Quintil"].isin(qs)
if pdl:
    m &= t["PD-Lage"].isin(pdl)
show = t[m]
st.caption(f"{A.basis_caption(A.basis(lv, ev))} · {len(show)} angezeigt · Spaltenkopf klicken zum Sortieren · Zeile anklicken öffnet den Chart")
evt = st.dataframe(show.drop(columns=[]).style.format(precision=1, thousands=".", decimal=",",
                                                     subset=[c for c in show.columns if show[c].dtype.kind == "f"]),
                   hide_index=True, width="stretch", height=460, on_select="rerun", selection_mode="single-row",
                   key="s_tbl")
st.download_button("CSV exportieren", show.to_csv(sep=";", decimal=",", index=False), "ivb_sessions.csv", "text/csv")

sel = evt.selection.rows if evt and evt.selection else []
day = show.index[sel[0]] if sel else show.index[0] if len(show) else None
if day is not None:
    row = lv.loc[day]
    st.plotly_chart(session_chart(bars, row, dtz, length, tf=A.get_cfg()["display"]["chart_tf_minutes"],
                                  title=f"{A.fmt_day(day)} · {SCENARIOS.get(ev.at[day, 'scenario'], '')}"
                                        f" · Levels: {row.get('level_src', 'berechnet')}"),
                    width="stretch", config={"scrollZoom": True, "displaylogo": False})
