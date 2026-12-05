"""Exportiert das Dashboard als eine statische, interaktive HTML-Seite (ohne Server, ohne Plotly).

    python scripts/export_html.py --site site        # Website: site/index.html + site/data/<Monat>.json
    python scripts/export_html.py export/index.html  # eine einzelne Datei (alles eingebettet)

Der Chart-Reiter rechnet im Browser: Tag und Uhrzeit wählen → Status, Vergleichs-Sessions,
Wahrscheinlichkeiten je Level und Prognose-Fächer werden sofort neu bestimmt (nur Ereignisse
vor der gewählten Uhrzeit, nur Vergleichs-Sessions vor dem gewählten Tag).

Nutzt dieselben Module und Einstellungen wie die App (config.yaml, MMT-Werte aus reference/).
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ivb import data as D  # noqa: E402
from ivb.backtest import BTParams, metrics, run  # noqa: E402
from ivb.charts import LEVEL_STYLE  # noqa: E402
from ivb.config import LevelParams, ScenarioParams, SessionParams, data_dir, load_config  # noqa: E402
from ivb.levels import compute_levels  # noqa: E402
from ivb.patterns import PatternParams, level_vs_random, with_controls  # noqa: E402
from ivb.scenarios import SCENARIOS, TOUCH_LEVELS, build_matrices, session_events  # noqa: E402
from ivb.sessions import build_sessions, session_bounds  # noqa: E402
from ivb.stats import fade_at_ext, level_reactions, wilson  # noqa: E402
from ivb.validation import apply_mmt, compare, load_reference  # noqa: E402

WT = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]
LKEYS = ["std3_up", "std2_up", "std1_up", "ext_avg_up", "prot_up", "ivb_high", "ivb_mid", "ivb_low",
         "prot_dn", "ext_avg_dn", "std1_dn", "std2_dn", "std3_dn", "pd_ivb_high", "pd_ivb_mid", "pd_ivb_low"]
TCOLS = [*TOUCH_LEVELS, "acc_up", "acc_dn"]


def esc(x) -> str:
    return html.escape(str(x))


def day(d) -> str:
    d = pd.Timestamp(d)
    return f"{WT[d.weekday()]} {d:%d.%m.%Y}"


def table(df: pd.DataFrame, fmts: dict | None = None, rowattr=None) -> str:
    fmts = fmts or {}
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        cells = []
        for c in df.columns:
            v = r[c]
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                s, num = "–", False
            elif c in fmts:
                s, num = fmts[c].format(v).replace(",", " "), True
            elif isinstance(v, (int, float, np.integer, np.floating)):
                s, num = (f"{v:.1f}" if isinstance(v, (float, np.floating)) else f"{v}"), True
            else:
                s, num = str(v), False
            cells.append(f"<td class='{'n' if num else ''}'>{esc(s)}</td>")
        attr = rowattr(i) if rowattr else ""
        rows.append(f"<tr {attr}>" + "".join(cells) + "</tr>")
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"


def hbars(items: list[tuple[str, float, str]], color: str = "#5C6BC0") -> str:
    """Einfache horizontale Balken: (Label, Anteil 0..1, rechter Text)."""
    out = []
    for lab, v, txt in items:
        out.append(f"<div class='hb'><span>{esc(lab)}</span><div><i style='width:{max(v, 0) * 100:.1f}%;"
                   f"background:{color}'></i></div><em>{esc(txt)}</em></div>")
    return "<div class='hbars'>" + "".join(out) + "</div>"


def equity_svg(series: dict[str, list[float]]) -> str:
    colors = {"B": "#42A5F5", "C": "#FFB74D", "D": "#BA68C8"}
    allv = [0.0] + [x for s in series.values() for x in np.cumsum(s)]
    lo, hi = min(allv), max(allv)
    n = max((len(s) for s in series.values()), default=1)
    W, H, P = 600, 180, 8
    sy = (H - 2 * P) / ((hi - lo) or 1)
    sx = (W - 2 * P) / max(n, 1)
    y0 = H - P - (0 - lo) * sy
    parts = [f"<line x1='{P}' x2='{W - P}' y1='{y0:.1f}' y2='{y0:.1f}' stroke='#3a3f4a' stroke-dasharray='3 3'/>"]
    for k, s in series.items():
        if not s:
            continue
        eq = np.r_[0, np.cumsum(s)]
        pts = " ".join(f"{P + i * sx:.1f},{H - P - (v - lo) * sy:.1f}" for i, v in enumerate(eq))
        parts.append(f"<polyline points='{pts}' fill='none' stroke='{colors[k]}' stroke-width='2'/>")
    leg = " ".join(f"<span style='color:{colors[k]}'>■ Regel {k} ({sum(s):+.1f} R)</span>" for k, s in series.items() if s)
    return (f"<svg viewBox='0 0 {W} {H}' class='eq' preserveAspectRatio='none'>{''.join(parts)}</svg>"
            f"<div class='note'>{leg} · x = Trade-Nr., y = kumuliert R nach Kosten (Linie = 0)</div>")


def main(out: Path, site: bool = False) -> None:
    cfg = load_config()
    sp, lp, sc = SessionParams.from_cfg(cfg), LevelParams.from_cfg(cfg), ScenarioParams.from_cfg(cfg)
    df = D.load_history(data_dir(cfg))
    sess = build_sessions(df, sp)
    lv0 = compute_levels(sess, lp)
    ref = load_reference()
    lv = apply_mmt(lv0, ref)
    mx = build_matrices(df, sp, lv.index)
    ev = session_events(mx, lv, sc, sp.ivb_minutes)
    ok = ev["complete"].to_numpy(bool) & lv["ext_avg_up"].notna().to_numpy() & (mx.length == 390)
    pool = lv.index[ok]
    basis = lv.index[lv["level_src"].str.startswith("MMT") & lv["complete"]]
    E = ev.loc[basis]
    n_b = len(basis)
    rng = f"{basis.min():%d.%m.%Y} – {basis.max():%d.%m.%Y}"

    # ------------------------------------------------------------------ Daten für den Chart (im Browser)
    P = lv.loc[pool]
    w = P["ivb_width"].to_numpy(float)
    mid = P["ivb_mid"].to_numpy(float)
    c5 = pd.DataFrame(mx.rows(pool).close).ffill(axis=1).to_numpy()[:, 4::5]
    rel = np.round((c5 - mid[:, None]) / w[:, None] * 100)
    path = [[None if not np.isfinite(x) else int(x) for x in r] for r in rel]
    T = {}
    for c in TCOLS:
        T[c] = ev.loc[pool, f"t_{c}"].astype(int).tolist()
    T["ivb_high"] = ev.loc[pool, "t_out_up"].astype(int).tolist()
    T["ivb_low"] = ev.loc[pool, "t_out_dn"].astype(int).tolist()
    R = {k: [None if not np.isfinite(v) else int(round(v)) for v in ((P[k] - P["ivb_mid"]) / P["ivb_width"] * 100)]
         for k in LKEYS}

    p_bt = BTParams(min_rr=float(cfg["backtest"]["min_rr"]), min_rr_enabled=bool(cfg["backtest"]["min_rr_enabled"]),
                    fee_pct=float(cfg["backtest"]["fee_pct"]), slippage_pct=float(cfg["backtest"]["slippage_pct"]))
    p_all = BTParams(**{**p_bt.__dict__, "min_rr_enabled": False})
    tr_all = run(mx, lv, ev, p_all, sp.ivb_minutes, days=basis)
    tr_rr = run(mx, lv, ev, p_bt, sp.ivb_minutes, days=basis)

    charts, m1 = {}, {}
    for d in basis:
        i = mx.index.get_loc(d)
        o, h, l, c = mx.open[i], mx.high[i], mx.low[i], mx.close[i]
        bars = []
        for k in range(78):
            s = slice(5 * k, 5 * k + 5)
            if not np.isfinite(h[s]).any():
                bars.append(None)
                continue
            oo = o[s][np.isfinite(o[s])][0]
            cc = c[s][np.isfinite(c[s])][-1]
            bars.append([round(float(oo), 1), round(float(np.nanmax(h[s])), 1), round(float(np.nanmin(l[s])), 1),
                         round(float(cc), 1)])
        row = lv.loc[d]
        trades = []
        if len(tr_all):
            for _, t in tr_all[tr_all["session"] == d].iterrows():
                trades.append({"r": t["rule"], "s": t["side"], "em": int(t["entry_m"]), "xm": int(t["exit_m"]),
                               "e": round(float(t["entry"]), 1), "sl": round(float(t["sl"]), 1),
                               "tp": round(float(t["tp"]), 1), "x": round(float(t["exit"]), 1),
                               "R": round(float(t["R"]), 2), "why": t["exit_reason"]})
        m1[f"{d:%Y-%m-%d}"] = [None if not np.isfinite(h[m]) else [round(float(o[m]), 1), round(float(h[m]), 1),
                                round(float(l[m]), 1), round(float(c[m]), 1)] for m in range(len(c))]
        charts[f"{d:%Y-%m-%d}"] = {
            "o": int(row["open_utc"].timestamp() * 1000), "src": row["level_src"], "scen": ev.at[d, "scenario"],
            "lv": {k: (None if pd.isna(row.get(k)) else round(float(row[k]), 1)) for k in LKEYS},
            "c": bars, "tr": trades}

    # Sessions je Monat (die Website lädt sie einzeln; alte Monate ändern sich nicht mehr)
    # abgeschlossene Jahre als eine Datei, das laufende Jahr je Monat
    ym = pd.Index(pool).strftime("%Y-%m")
    months = np.where(pool.year < pool.year.max(), pd.Index(pool).strftime("%Y"), ym)
    POOL = {}
    for m in sorted(set(months)):
        ix = np.flatnonzero(months == m)
        POOL[m] = {"days": [f"{pool[i]:%Y-%m-%d}" for i in ix], "mmt": [int(pool[i] in basis) for i in ix],
                   "scen": [ev.at[pool[i], "scenario"] for i in ix], "P": [path[i] for i in ix],
                   "T": {k: [v[i] for i in ix] for k, v in T.items()}, "R": {k: [v[i] for i in ix] for k, v in R.items()}}

    # Parameter, damit der Browser die laufende Session selbst rechnet (wie ivb.levels / ivb.scenarios)
    assert sp.mode == "fixed_utc", "Live-Teil der Website setzt session.mode = fixed_utc voraus"
    _, open_min, length = session_bounds(sp)
    cs = sess[sess["complete"]]
    last = sess.index[-1]
    LIVE = {"open_min": open_min, "len": length, "ivb": sp.ivb_minutes, "acc": [sc.accept_bars, sc.accept_tf_minutes],
            "reentry": sc.reentry, "lookback": lp.lookback, "prot": lp.prot_factor, "zero": bool(lp.ext_include_zero),
            "ddof": lp.ext_ddof, "pooled": lp.ext_pool == "pooled", "unit": lp.ext_unit,
            "ext": [[f"{d:%Y-%m-%d}", round(float(u), 4), round(float(v), 4)]
                    for d, u, v in zip(cs.index[-40:], cs["ext_up_w"].iloc[-40:], cs["ext_dn_w"].iloc[-40:])],
            "last": [f"{last:%Y-%m-%d}", float(sess.at[last, "ivb_high"]), float(sess.at[last, "ivb_low"]),
                     bool(sess.at[last, "complete"])],
            "ref": {f"{d:%Y-%m-%d}": v for d, v in ref.items() if d > last}}
    if not site:
        for k, v in m1.items():
            charts[k]["m1"] = v
    META = {"charts": charts, "months": sorted(POOL), "live": LIVE, "lazy1": site,
            "style": {k: [v[0], v[1], v[2]] for k, v in LEVEL_STYLE.items()}, "scenarios": SCENARIOS}

    sec = {"chart": CHART_HTML}

    # ------------------------------------------------------------------ Statistik
    def ci(k, n):
        lo, hi = wilson(k, n)
        return f"{lo * 100:.0f}–{hi * 100:.0f} %" if n else "–"

    cnt = E["scenario"].value_counts().reindex(list(SCENARIOS)).fillna(0).astype(int)
    scen_bars = hbars([(SCENARIOS[k], v / n_b, f"{v / n_b * 100:.0f} % · n={v} · {ci(v, n_b)}") for k, v in cnt.items()])
    lr = level_reactions(E)
    lvr = level_vs_random(mx, lv, basis)
    rows = []
    sub_mx = mx.rows(basis)
    L = lv.loc[basis]
    W = L["ivb_width"].to_numpy(float)
    for col, mode in [("ivb_high", "res"), ("ivb_low", "sup"), ("prot_up", "res"), ("prot_dn", "sup"),
                      ("ext_avg_up", "res"), ("ext_avg_dn", "sup"), ("pd_ivb_high", "res"), ("pd_ivb_low", "sup")]:
        for tf in (0, 5, 15):
            r, c = with_controls(sub_mx, L[col].to_numpy(float), W, PatternParams(mode=mode, tol_pct=0.05, confirm_tf=tf))
            k = int((r["out1"] == "Ziel").sum())
            rows.append({"Level": LEVEL_STYLE[col][0], "Drehung": "Short" if mode == "res" else "Long",
                         "Bestätigung": "keine" if tf == 0 else f"{tf}m-Close", "Fälle": len(r),
                         "1R vor SL %": k / len(r) * 100 if len(r) else np.nan, "95 %-Bereich": ci(k, len(r)),
                         "Zufall %": (c["out1"] == "Ziel").mean() * 100 if len(c) else np.nan,
                         "Ø R nach Kosten": r["R1"].mean() if len(r) else np.nan})
    sec["statistik"] = f"""
<h2>Statistik · {n_b} Sessions mit MMT-Werten</h2>
<p class='lead'>{rng}. Unter 30 Fällen sind alle Quoten grob – die 95-%-Bereiche zeigen, wie grob.</p>
<div class='grid2'><div class='card'><h3>Wie verlief die Session? (Szenario)</h3>{scen_bars}
<p class='note'>A keine PROT-Seite berührt · B Ausbruch mit Akzeptanz ({sc.accept_bars}×{sc.accept_tf_minutes}m-Close jenseits PROT), kein Rücklauf · C PROT gestochen, 15m-Close zurück in der IVB · D STD-2 erreicht · E beide PROT-Seiten · F Akzeptanz, danach Rücklauf · G Rest.</p></div>
<div class='card'><h3>Fade an EXT AVG</h3>{table(fade_at_ext(E), {'EXT AVG berührt': '{:.0f}', 'Fade zurück in IVB %': '{:.0f}', 'weiter bis STD-1 %': '{:.0f}'})}
<p class='note'>Fade = nach der ersten Berührung schließt eine 1m-Kerze wieder in der IVB.</p></div></div>
<div class='card'><h3>Verhalten bei Berührung</h3>
{table(lr, {'Berührt n': '{:.0f}', 'Berührt %': '{:.0f}', 'Weiter zum nächsten %': '{:.0f}', 'Zurück in IVB %': '{:.0f}', 'Median Minute': '{:.0f}'})}
<p class='note'>„Weiter“ und „Zurück in IVB“ beziehen sich auf die Sessions, die das Level berührt haben. Median Minute ab Session-Open.</p></div>
<div class='card'><h3>Halten die Levels besser als Zufall?</h3>
{table(lvr, {'Berührungen': '{:.0f}', 'hält %': '{:.0f}', 'Zufall hält %': '{:.0f}', 'Vorteil pp': '{:+.0f}', 'z': '{:+.1f}'})}
<p class='note'>Gehalten = Preis dreht 0,25 IVB-Breiten zurück, bevor er 0,25 Breiten durch das Level läuft. Zufall = dieselbe Messung an Level ± 0,25 / 0,5 Breiten. Erst ab |z| ≥ 2 ist ein Unterschied wahrscheinlich echt.</p></div>
<div class='card'><h3>Muster: Drehung am Level</h3>
{table(pd.DataFrame(rows), {'Fälle': '{:.0f}', '1R vor SL %': '{:.0f}', 'Zufall %': '{:.0f}', 'Ø R nach Kosten': '{:+.2f}'})}
<p class='note'>Preis läuft bis 0,05 % an das Level, optional bestätigt ein Close zurück die Drehung; Entry zum Close, SL hinter dem Extrem + 0,05 Breiten. Zufall = dieselben Regeln an Level ± 0,25 / 0,5 Breiten.</p></div>"""

    # ------------------------------------------------------------------ Backtest
    def mtable(tr):
        mrow = []
        for rule in ["Alle", "B", "C", "D"]:
            t = tr if rule == "Alle" or tr.empty else tr[tr["rule"] == rule]
            mt = metrics(t if len(t) else None)
            mrow.append({"Regel": rule, **mt, "Ø R vor Kosten": t["R_brutto"].mean() if len(t) else np.nan})
        return table(pd.DataFrame(mrow), {"Trades": "{:.0f}", "Trefferquote %": "{:.0f}", "Ø R": "{:+.2f}",
                                          "Summe R": "{:+.1f}", "Profit-Faktor": "{:.2f}", "Max. Drawdown R": "{:.1f}",
                                          "Längste Verlustserie": "{:.0f}", "Ø R vor Kosten": "{:+.2f}"})

    def clock(d, m):
        return f"{(lv.at[d, 'open_utc'] + pd.Timedelta(minutes=int(m))).tz_convert('Europe/Berlin'):%H:%M}"

    tv = pd.DataFrame()
    if len(tr_all):
        tv = pd.DataFrame({"Datum": [day(x) for x in tr_all["session"]], "Regel": tr_all["rule"], "Richtung": tr_all["side"],
                           "Entry": [clock(x, m) for x, m in zip(tr_all["session"], tr_all["entry_m"])],
                           "Preis": tr_all["entry"], "SL": tr_all["sl"], "TP": tr_all["tp"], "CRV": tr_all["crv"],
                           "Ausstieg": tr_all["exit_reason"], "R": tr_all["R"]})
    eq = {k: (tr_all.loc[tr_all["rule"] == k, "R"].tolist() if len(tr_all) else []) for k in "BCD"}
    dkeys = [f"{x:%Y-%m-%d}" for x in tr_all["session"]] if len(tr_all) else []
    sec["backtest"] = f"""
<h2>Backtest · Regeln B, C, D · {n_b} MMT-Sessions</h2>
<div class='rules'>
<div class='card rule'><h3><span class='tag' style='background:#42A5F5'>B</span> Ausbruch mit Akzeptanz</h3>
<dl><dt>Bedingung</dt><dd>{sc.accept_bars} aufeinanderfolgende {sc.accept_tf_minutes}m-Closes jenseits PROT (Akzeptanz)</dd>
<dt>Entry</dt><dd>Limit an PROT beim ersten Retest nach der Akzeptanz, in Ausbruchsrichtung</dd>
<dt>Stop</dt><dd>IVB-Rand (High bei Long, Low bei Short)</dd><dt>Ziel</dt><dd>EXT AVG derselben Seite</dd></dl></div>
<div class='card rule'><h3><span class='tag' style='background:#FFB74D'>C</span> Gescheiterter Ausbruch</h3>
<dl><dt>Bedingung</dt><dd>PROT gestochen, aber <b>keine</b> Akzeptanz; danach schließt eine 15m-Kerze wieder in der IVB</dd>
<dt>Entry</dt><dd>Market zum Close dieser 15m-Kerze, gegen die Ausbruchsrichtung</dd>
<dt>Stop</dt><dd>Extrem des Ausbruchs (Hoch bzw. Tief seit IVB-Ende)</dd><dt>Ziel</dt><dd>IVB-Mitte</dd></dl></div>
<div class='card rule'><h3><span class='tag' style='background:#BA68C8'>D</span> Fade an EXT AVG</h3>
<dl><dt>Bedingung</dt><dd>Preis erreicht EXT AVG</dd><dt>Entry</dt><dd>Limit an EXT AVG, gegen die Bewegung</dd>
<dt>Stop</dt><dd>STD-1 derselben Seite</dd><dt>Ziel</dt><dd>PROT derselben Seite</dd></dl></div>
</div>
<div class='card'><h3>Für alle Regeln</h3><ul class='tight'>
<li>Ausführung auf 1m-Kerzen. Ein Limit gilt als gefüllt, sobald eine Kerze das Level berührt.</li>
<li>In der Entry-Minute zählt nur der Stop; SL und TP in derselben Minute = Stop (Reihenfolge in der Kerze unbekannt → vorsichtig).</li>
<li>Eine Position zur Zeit; je Regel und Seite höchstens ein Trade pro Session; keine neuen Entries ab Minute 360 (21:30 Berliner Zeit); offen am Session-Ende → Close der letzten Minute.</li>
<li>Kosten {p_bt.fee_pct:.3f} % Gebühr + {p_bt.slippage_pct:.3f} % Slippage je Seite, umgerechnet in R (1 R = Abstand Entry → Stop).</li>
<li>Mindest-CRV {p_bt.min_rr:.0f} R (Abstand zum Ziel / Abstand zum Stop) – Trades darunter werden ausgelassen. Unten beide Varianten.</li></ul></div>
<div class='grid2'><div class='card'><h3>Mit Mindest-CRV {p_bt.min_rr:.0f} R</h3>{mtable(tr_rr)}</div>
<div class='card'><h3>Ohne Mindest-CRV</h3>{mtable(tr_all)}{equity_svg(eq)}</div></div>
<div class='card'><h3>Alle Trades (ohne Mindest-CRV) · Zeile antippen → im Chart ansehen</h3>
{table(tv, {"Preis": "{:,.0f}", "SL": "{:,.0f}", "TP": "{:,.0f}", "CRV": "{:.1f}", "R": "{:+.2f}"}, rowattr=lambda i: f"class='go' data-day='{dkeys[i]}'") if len(tv) else '<p>keine Trades</p>'}
<p class='note'>Bei {n_b} Sessions sagt das Ergebnis wenig – ein einzelner Trade verschiebt die Summe deutlich. Auf der ganzen Historie (angenäherte Levels) lag B nach Kosten bei etwa −0,4 R je Trade, C leicht positiv, D um 0.</p></div>"""

    # ------------------------------------------------------------------ Sessions
    srows = pd.DataFrame({"Datum": [day(x) for x in basis], "Szenario": E["scenario"].map(SCENARIOS).values,
                          "Levels": lv.loc[basis, "level_src"].values, "IVB High": lv.loc[basis, "ivb_high"].values,
                          "IVB Low": lv.loc[basis, "ivb_low"].values, "Breite $": lv.loc[basis, "ivb_width"].values,
                          "PROT UP": lv.loc[basis, "prot_up"].values, "PROT DN": lv.loc[basis, "prot_dn"].values,
                          "EXT AVG UP": lv.loc[basis, "ext_avg_up"].values, "EXT AVG DN": lv.loc[basis, "ext_avg_dn"].values,
                          "Lage zum Vortag": lv.loc[basis, "pd_position"].values})[::-1]
    skeys = [f"{x:%Y-%m-%d}" for x in basis[::-1]]
    sec["sessions"] = f"""
<h2>Sessions mit MMT-Werten ({n_b})</h2><p class='lead'>Zeile antippen → Session im Chart.</p>
<div class='card'>{table(srows, {c: '{:,.0f}' for c in ['IVB High', 'IVB Low', 'Breite $', 'PROT UP', 'PROT DN', 'EXT AVG UP', 'EXT AVG DN']}, rowattr=lambda i: f"class='go' data-day='{skeys[i]}'")}</div>"""

    # ------------------------------------------------------------------ Validierung
    cmp_ = compare(lv0, ref).dropna(subset=["Berechnet"])
    cmp_["Gruppe"] = np.where(cmp_["key"].str.startswith(("ivb", "pd")), "IVB / PD IVB",
                              np.where(cmp_["key"].str.startswith("prot"), "PROT", "EXT / STD"))
    agg = cmp_.groupby("Gruppe").apply(lambda g: pd.Series({"Werte": len(g), "Ø |Diff| $": g["Diff $"].abs().mean(),
                                                            "Ø |Diff| %": (g["Diff $"].abs() / g["MMT"] * 100).mean(),
                                                            "exakt (< 0,1 $)": (g["Diff $"].abs() < 0.1).mean() * 100}),
                                       include_groups=False).reset_index()
    sec["validierung"] = f"""
<h2>Validierung · eigene Berechnung gegen MMT</h2>
<div class='card'>{table(agg, {'Werte': '{:.0f}', 'Ø |Diff| $': '{:,.1f}', 'Ø |Diff| %': '{:.2f}', 'exakt (< 0,1 $)': '{:.0f} %'})}
<p class='note'>IVB und Vortags-IVB stimmen exakt. PROT und EXT/STD kalibriert MMT selbst; deshalb nutzt das Dashboard an diesen Tagen die eingetragenen MMT-Werte. In der Historie (Chart-Basis „ganze Historie“) sind PROT/EXT angenähert.</p></div>"""

    tabs = [("chart", "Chart"), ("statistik", "Statistik"), ("backtest", "Backtest"), ("sessions", "Sessions"),
            ("validierung", "Validierung")]
    nav = "".join(f"<a href='#{k}' data-t='{k}'>{v}</a>" for k, v in tabs)
    body = "".join(f"<section id='s-{k}' class='tab'>{sec[k]}</section>" for k, _ in tabs)
    js = lambda x: json.dumps(x, separators=(",", ":")).replace("</", "<\\/")  # noqa: E731
    page = (TEMPLATE.replace("__NAV__", nav).replace("__BODY__", body)
            .replace("__META__", js(META)).replace("__POOL__", "null" if site else js(POOL))
            .replace("__STAND__", f"Daten bis {df['ts'].iloc[-1]:%d.%m.%Y} · {n_b} Sessions mit MMT-Werten"))
    if site:
        (out / "data").mkdir(parents=True, exist_ok=True)
        for m, v in POOL.items():
            f = out / "data" / f"{m}.json"
            txt = json.dumps(v, separators=(",", ":"))
            if not f.exists() or f.read_text() != txt:   # unveränderte Monate nicht anfassen
                f.write_text(txt)
        for f in (out / "data").glob("*.json"):
            if f.stem not in POOL:
                f.unlink()
        (out / "c1").mkdir(exist_ok=True)
        for k, v in m1.items():
            f = out / "c1" / f"{k}.json"
            txt = json.dumps(v, separators=(",", ":"))
            if not f.exists() or f.read_text() != txt:
                f.write_text(txt)
        for f in (out / "c1").glob("*.json"):
            if f.stem not in m1:
                f.unlink()
        out = out / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"geschrieben: {out} ({out.stat().st_size / 1e6:.1f} MB) · Pool {len(pool)} Sessions")


CHART_HTML = """
<div class='hl'><h2 id='h1'></h2><h2 id='h2' class='h2'></h2><p id='h3' class='h3'></p></div>
<div class='main'>
 <aside class='side'>
  <div class='sideh'><b>Nächste Levels</b><button id='allbtn' class='lnk'>alle Levels</button></div>
  <div id='list'></div>
  <div id='detail' class='detail'></div>
  <div class='sidef'><span id='nfan'></span><button id='setbtn' class='lnk'>Einstellungen</button></div>
  <div id='settings' class='settings' hidden>
   <div class='lab'>Vergleichen mit</div>
   <div class='grp seg' id='basis'><button data-v='mmt'>MMT-Sessions</button><button data-v='hist'>ganze Historie</button></div>
   <label class='chk' id='kwrap'>die ähnlichsten <input type='range' id='o_k' min='20' max='300' step='10' value='60'> <b id='kv'>60</b></label>
   <label class='chk'><input type='checkbox' id='o_status'> nur Sessions mit gleichem Status</label>
   <label class='chk'><input type='checkbox' id='o_ghost' checked> Rest der Session blass zeigen</label>
   <label class='chk'><input type='checkbox' id='o_tr'> Backtest-Trades einzeichnen</label>
  </div>
  <details id='mmtbox' class='mmt'></details>
 </aside>
 <div class='chartbox'>
  <div class='chead'>
   <div class='grp'><button id='prev' aria-label='Tag zurück'>‹</button><select id='day'></select><button id='next' aria-label='Tag vor'>›</button></div>
   <span class='leg'><span><i class='sw s1'></i>Hälfte war hier</span><span><i class='sw s2'></i>die meisten waren hier</span></span>
   <span class='grp seg' id='tf'><button data-v='1'>1m</button><button data-v='5'>5m</button></span><span class='grp'><button id='zo' aria-label='herauszoomen'>−</button><button id='zi' aria-label='hineinzoomen'>+</button><button id='zr' aria-label='ganze Session'>⤢</button></span>
   <span class='left'><span class='prog'><i id='progi'></i></span><span id='left'></span></span>
  </div>
  <canvas id='cv'></canvas>
  <div class='scrub'><button id='play' aria-label='Abspielen'>▶</button><button id='mm' aria-label='5 Minuten zurück'>−5</button>
   <input type='range' id='m' min='15' max='390' step='1' value='120' aria-label='Uhrzeit'><button id='mp' aria-label='5 Minuten vor'>+5</button><b id='mt'></b></div>
 </div>
</div>"""

TEMPLATE = r"""<!DOCTYPE html><html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>IVB-Dashboard BTC</title>
<style>
/* VOICE: nüchterner Trading-Desk; Zahlen zuerst, der Satz darüber sagt, was sie bedeuten
   IDEA: eine Session zu jeder Uhrzeit ansehen – was ist schon passiert, was passierte in vergleichbaren Sessions danach
   PICTURE: Session-Kerzen bis „jetzt“, danach Fächer aus Vergleichsfällen, links die Levels als Leiter
   COLOUR and TYPE: dunkles Terminal #0E1117, IVB-Gold, PROT/EXT-Pink, Fächer Türkis; Systemschrift, Ziffern tabellarisch
   LAYOUT: Satz oben, links Level-Leiter mit Quoten, rechts großer Chart mit Zeit-Regler */
:root{color-scheme:dark;--bg:#0E1117;--card:#151922;--card2:#1B2029;--ink:#E6E6E6;--mut:#8A93A2;--line:#262A33;--acc:#F2B705;--fan:38,166,154}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 Inter,system-ui,-apple-system,sans-serif;overflow-x:clip;font-variant-numeric:tabular-nums}
header{position:sticky;top:0;z-index:5;background:#0B0E13ee;backdrop-filter:blur(6px);border-bottom:1px solid var(--line);padding:8px max(2vw,12px);display:flex;gap:6px 16px;align-items:center;flex-wrap:wrap}
header h1{font-size:16px;margin:0}header small{color:var(--mut)}
nav{display:flex;gap:4px;overflow-x:auto;margin-left:auto}nav a{flex:none;color:var(--ink);text-decoration:none;padding:7px 14px;border-radius:8px;min-height:36px;display:flex;align-items:center}
nav a.on{background:var(--acc);color:#111;font-weight:600}
main{padding:14px max(2vw,12px) 60px;max-width:1600px;margin:auto}
h2{font-size:24px;line-height:1.2;margin:4px 0 8px}h3{font-size:16px;margin:0 0 8px}
.lead{color:#C9CED6}.note{color:var(--mut);font-size:13px}.mut{color:var(--mut)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin:12px 0}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:12px}.grid2 .card{margin:0}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;white-space:nowrap}th{color:var(--mut);font-weight:500}
td.n{text-align:right}tr.go{cursor:pointer}tr.go:hover td{background:#1f2530}
.tab{display:none}.tab.on{display:block}
.hbars{display:grid;gap:6px}.hb{display:grid;grid-template-columns:minmax(0,190px) minmax(0,1fr) auto;gap:8px;align-items:center;font-size:13px}
.hb div{background:#0f131a;height:12px;border-radius:6px;overflow:hidden}.hb i{display:block;height:100%}.hb em{font-style:normal;color:var(--mut)}
.rules{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:12px}.rules .card{margin:0}
.tag{display:inline-block;color:#111;font-weight:700;border-radius:6px;padding:0 8px;margin-right:6px}
dl{display:grid;grid-template-columns:auto minmax(0,1fr);gap:4px 12px;margin:0;font-size:14px}dt{color:var(--mut)}dd{margin:0}
ul.tight{margin:0;padding-left:18px}ul.tight li{margin:3px 0}
.eq{width:100%;height:180px;margin-top:10px}
.hl{margin:4px 0 14px}.hl h2{margin:0;font-size:clamp(22px,2.6vw,32px);line-height:1.15;text-wrap:balance}.hl .h2{color:#A6ADB8}.h3{color:var(--mut);margin:8px 0 0;font-size:15px}
.grp{display:flex;align-items:center;gap:4px}
button,select{background:var(--card2);color:var(--ink);border:1px solid var(--line);border-radius:8px;min-height:38px;padding:0 12px;font:inherit;cursor:pointer}
select{max-width:min(380px,62vw)}
.lnk{background:none;border:0;color:#9fb4c8;padding:0 4px;min-height:32px;text-decoration:underline;text-underline-offset:3px}
.seg button.on{background:#2a2f38;border-color:#8a93a2}
.chk{display:flex;align-items:center;gap:8px;color:#C9CED6;font-size:14px;min-height:36px}
.chk input[type=checkbox]{width:18px;height:18px;accent-color:#FF7A3D}.chk input[type=range]{flex:1;accent-color:#FF7A3D}
.main{display:grid;grid-template-columns:minmax(0,360px) minmax(0,1fr);gap:14px}
@media(max-width:980px){.main{grid-template-columns:minmax(0,1fr)}.chartbox{order:-1}}
.side{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;display:flex;flex-direction:column;gap:8px}
.sideh{display:flex;justify-content:space-between;align-items:center;font-size:16px}
.cd{display:block;width:100%;text-align:left;background:transparent;border:1px solid transparent;border-radius:12px;padding:12px 14px;min-height:0}
.cd.sel{background:#1E232C;border-color:#323844}.cd:hover{background:#1b2028}
.cd .r1{display:flex;align-items:baseline;gap:10px}.cd .nm{font-size:16px;font-weight:600}.cd .px{color:var(--mut);font-size:15px}
.cd .big{margin-left:auto;font-size:26px;font-weight:700}
.cd .r2{display:flex;align-items:center;gap:10px;margin-top:4px;font-size:13px;color:var(--mut)}.cd .r2 .mut{margin-left:auto}
.chip{border-radius:6px;padding:1px 8px;font-size:12.5px;font-weight:600;background:#2a2f38;color:#E6E6E6}.chip.hit{background:#1f3b2b;color:#81C784}
.trk{position:relative;height:4px;background:#2a2f38;border-radius:2px;margin:12px 2px 4px}.trk i{position:absolute;top:0;height:100%;background:#9c4a26;border-radius:2px}
.trk b{position:absolute;top:50%;width:14px;height:14px;margin:-7px 0 0 -7px;border-radius:50%;background:#FF7A3D;border:2px solid #151922}
.rowl{display:grid;grid-template-columns:10px minmax(0,1fr) auto auto;gap:8px;align-items:center;width:100%;background:none;border:0;border-radius:6px;padding:4px 6px;min-height:30px;font-size:13px;text-align:left}
.rowl.sel{background:#1E232C}.rowl em{font-style:normal;color:var(--mut)}.rowl b{min-width:44px;text-align:right}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block}
.detail{border-top:1px solid var(--line);padding-top:12px;font-size:15px;color:#D5D9DF}.detail p{margin:8px 0}
.kv{display:flex;justify-content:space-between;align-items:baseline;margin:4px 0 10px}.kv b{font-size:17px}
.sidef{margin-top:auto;border-top:1px solid var(--line);padding-top:10px;display:flex;justify-content:space-between;align-items:center;color:var(--mut);font-size:13.5px}
.settings[hidden]{display:none}.settings{display:flex;flex-direction:column;gap:2px;padding:4px 0}.settings .lab{color:var(--mut);font-size:13px;margin-top:4px}
.chartbox{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 14px;display:flex;flex-direction:column}
.chead{display:flex;flex-wrap:wrap;align-items:center;gap:8px 18px;padding-bottom:6px}
.leg{display:flex;gap:16px;font-size:14px;color:#C9CED6}.sw{display:inline-block;width:16px;height:11px;border-radius:2px;margin-right:7px;vertical-align:-1px}
.s1{background:rgba(255,255,255,.2)}.s2{background:rgba(255,255,255,.08)}
.left{margin-left:auto;display:flex;align-items:center;gap:10px;color:#C9CED6;font-size:14px;white-space:nowrap}
.chead .seg button,.chead .grp button{min-height:34px;padding:0 10px}.seg button.on{background:#2a2f38;border-color:#8a93a2}
.prog{width:120px;height:4px;background:#2a2f38;border-radius:2px;overflow:hidden}.prog i{display:block;height:100%;background:#C9CED6}
#cv{width:100%;display:block;touch-action:none;cursor:crosshair;user-select:none;-webkit-user-select:none}
.scrub{display:flex;align-items:center;gap:8px;padding:8px 2px 0}.scrub input{flex:1;accent-color:#FF7A3D;height:30px}
.scrub b{min-width:100px;text-align:right;font-weight:600}
.price{display:flex;align-items:center;gap:8px;padding:3px 6px;color:#fff;font-weight:600;font-size:13px}.price:before,.price:after{content:"";flex:1;border-top:1px dashed #5d6470}
.mini{display:grid;gap:3px;margin-top:6px}.mini div{display:grid;grid-template-columns:minmax(0,1fr) 70px 38px;gap:6px;align-items:center;font-size:12.5px}
.dotl.off{background:#8A93A2;animation:none}.dotl{display:inline-block;width:8px;height:8px;border-radius:50%;background:#26A69A;margin-right:6px;animation:pl 2s infinite}@keyframes pl{50%{opacity:.3}}@media(prefers-reduced-motion:reduce){.dotl{animation:none}}
#live{color:#9fe0d6}.mmt{border-top:1px solid var(--line);margin-top:8px;padding:8px 6px}.mmt summary{cursor:pointer;color:#C9CED6;min-height:32px}
.mf{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:6px 0}.mf label{font-size:12px;color:var(--mut);display:flex;flex-direction:column}.mf input{background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:8px;font-size:16px}
.mini i{display:block;height:8px;background:#5C6BC0;border-radius:4px}.mini em{font-style:normal;color:var(--mut);text-align:right}
</style></head><body>
<header><h1>IVB-Dashboard · BTCUSDT-Perps</h1><small>__STAND__</small><small id='live'></small><nav>__NAV__</nav></header>
<main>__BODY__</main>
<script>
"use strict";
const META=__META__,INLINE=__POOL__;
const D={days:[],mmt:[],scen:[],T:{},R:{},P:[],charts:META.charts,style:META.style,scenarios:META.scenarios};
const TABS=['chart','statistik','backtest','sessions','validierung'];
function show(t){if(!TABS.includes(t))t='chart';
 document.querySelectorAll('.tab').forEach(s=>s.classList.toggle('on',s.id==='s-'+t));
 document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('on',a.dataset.t===t));
 if(t==='chart')requestAnimationFrame(draw)}
addEventListener('hashchange',()=>show(location.hash.slice(1)));

const $=id=>document.getElementById(id);
let N=0,IDX={},CH=[];
function reindex(){N=D.days.length;IDX={};D.days.forEach((d,i)=>IDX[d]=i);CH=Object.keys(D.charts).sort()}
const fmt=(x,d=0)=>x==null||!isFinite(x)?'–':x.toLocaleString('de-DE',{minimumFractionDigits:d,maximumFractionDigits:d});
const pct=x=>fmt(x*100)+' %';
const WD=['So','Mo','Di','Mi','Do','Fr','Sa'];
function dayLabel(d){const t=new Date(d+'T12:00:00Z');return WD[t.getUTCDay()]+' '+d.slice(8,10)+'.'+d.slice(5,7)+'.'+d.slice(0,4)}
function clock(o,m){return new Date(o+m*60000).toLocaleTimeString('de-DE',{hour:'2-digit',minute:'2-digit',timeZone:'Europe/Berlin'})}
function wilson(k,n){if(!n)return[NaN,NaN];const z=1.96,p=k/n,d=1+z*z/n,c=(p+z*z/(2*n))/d,h=z*Math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return[Math.max(0,c-h),Math.min(1,c+h)]}
function quant(a,q){if(!a.length)return NaN;const s=a.slice().sort((x,y)=>x-y),p=(s.length-1)*q,i=Math.floor(p);return s[i]+(s[Math.min(i+1,s.length-1)]-s[i])*(p-i)}
function words(p){return p<.15?'kaum wahrscheinlich':p<.35?'eher unwahrscheinlich':p<.65?'etwa offen':p<.85?'eher wahrscheinlich':'sehr wahrscheinlich'}
const kn=(t,M)=>t>=0&&t<M;
const LAD=['ext_avg','std1','std2','std3'],LADN=['','EXT AVG','STD-1','STD-2','STD-3'];
const LK=['std3_up','std2_up','std1_up','ext_avg_up','prot_up','ivb_high','ivb_mid','ivb_low','prot_dn','ext_avg_dn','std1_dn','std2_dn','std3_dn','pd_ivb_high','pd_ivb_mid','pd_ivb_low'];
const MAIN=new Set(['ivb_high','ivb_low','prot_up','prot_dn','ext_avg_up','ext_avg_dn','std1_up','std1_dn']);

function status(i,M){const T=D.T;const up=kn(T.prot_up[i],M),dn=kn(T.prot_dn[i],M);
 const side=up&&dn?3:up?1:dn?2:0;const au=kn(T.acc_up[i],M),ad=kn(T.acc_dn[i],M);
 const acc=side==1?au:side==2?ad:(au||ad);
 const lad=s=>{let l=0;LAD.forEach((k,j)=>{if(kn(T[k+'_'+s][i],M))l=j+1});return l};
 const lu=lad('up'),ld=lad('dn');return[side,acc?1:0,side==1?lu:side==2?ld:Math.max(lu,ld)]}
function statusText(s){if(!s[0])return'PROT nicht gebrochen';
 let t=['','PROT UP gebrochen','PROT DN gebrochen','PROT beidseitig gebrochen'][s[0]];
 t+=s[1]?' · Akzeptanz':' · keine Akzeptanz';if(s[2])t+=' · bis '+LADN[s[2]];return t}
function lastPath(i){const p=D.P[i];for(let j=p.length-1;j>=0;j--)if(p[j]!=null)return p[j];return null}

const S={tf:5,view:null,form:null,all:false,day:null,M:120,basis:'mmt',status:false,stTouched:false,K:60,ghost:true,tr:false,sel:null,pinned:false,hover:null};
let C={};

function compute(){
 const d=S.day,ch=D.charts[d],di=IDX[d],M=S.M,k0=Math.floor(M/5)-1,lv=ch.lv,w=lv.ivb_high-lv.ivb_low;
 const m1b=ch.m1&&ch.m1.slice(0,M).filter(Boolean).pop(),bar=ch.c[k0]||ch.c.slice(0,k0+1).filter(Boolean).pop();const price=m1b?m1b[3]:bar[3];
 const me=status(di,M),mePos=(price-lv.ivb_mid)/w*100;
 let an=[];
 for(let i=0;i<N;i++){if(D.days[i]>=d)continue;if(S.basis==='mmt'&&!D.mmt[i])continue;
  if(D.P[i][k0]==null)continue;
  if(S.status){const s=status(i,M);if(s[0]!==me[0]||s[1]!==me[1]||s[2]!==me[2])continue}
  an.push(i)}
 const before=an.length;
 if(S.basis==='hist'&&an.length>S.K){an.sort((a,b)=>Math.abs(D.P[a][k0]-mePos)-Math.abs(D.P[b][k0]-mePos));an=an.slice(0,S.K)}
 let fan=null;
 if(an.length>=3&&k0<77){fan=[[k0,price,price,price,price,price]];for(let j=k0+1;j<78;j++){const v=[];for(const i of an){const a=D.P[i][j],b=D.P[i][k0];if(a!=null&&b!=null)v.push((a-b)/100*w)}
  fan.push([j,...[.1,.25,.5,.75,.9].map(q=>price+quant(v,q))])}}
 const L={};
 for(const k of LK){const v=lv[k];if(v==null)continue;const r={k,v,dist:(v-price)/price,dw:(v-price)/w};
  const t=D.T[k]?D.T[k][di]:undefined;
  r.hit=t!==undefined&&kn(t,M);r.t=t;r.later=t!==undefined&&t>=M;
  if(D.T[k]&&!r.hit){const pool=an.filter(i=>!kn(D.T[k][i],M)),hit=pool.filter(i=>D.T[k][i]>=M);
   r.n=pool.length;r.nk=hit.length;r.p=pool.length?hit.length/pool.length:NaN;r.ci=wilson(r.nk,r.n);
   r.med=hit.length?quant(hit.map(i=>D.T[k][i]-M),.5):NaN;
   const above=v>price;const fc=pool.map(i=>[lastPath(i),D.R[k][i]]).filter(x=>x[0]!=null&&x[1]!=null);
   r.beyond=fc.length?fc.filter(x=>above?x[0]>x[1]:x[0]<x[1]).length/fc.length:NaN}
  L[k]=r}
 const sc={};for(const i of an)sc[D.scen[i]]=(sc[D.scen[i]]||0)+1;
 C={d,ch,di,M,k0,lv,w,price,me,an,before,fan,L,sc};
 if(!S.sel||!L[S.sel]||(!S.pinned&&(L[S.sel].hit||isNaN(L[S.sel].p)))){
  let best=null;for(const r of Object.values(L)){if(r.hit||isNaN(r.p)||r.k==='ivb_mid')continue;if(!best||Math.abs(r.dist)<Math.abs(best.dist))best=r}
  S.sel=best?best.k:'ivb_mid'}
}

function dur(m){m=Math.round(m);return m<60?m+' min':Math.floor(m/60)+' h '+(m%60?m%60+' min':'')}
function render(){compute();const c=C,lv=c.lv,M=c.M,o=c.ch.o,p=c.price,hi=lv.ivb_high,lo=lv.ivb_low,n=c.an.length;
 const where=p>hi?`${fmt((p-hi)/c.w,2)} IVB-Breiten über dem IVB-High`:p<lo?`${fmt((lo-p)/c.w,2)} IVB-Breiten unter dem IVB-Low`:`in der IVB, ${fmt((p-lo)/c.w*100)} % über dem Low`;
 $('h1').textContent=`Preis ${fmt(p)} liegt ${where}.`;
 const r=c.L[S.sel],nm=D.style[S.sel][0];
 const tl=M>=390&&dom(c.d)>390,tpx=tl?tailPrice():null,nx=o+864e5,nxt=Date.now()<nx?`Nächste IVB ${clock(nx,0)}–${clock(nx,LV.ivb)} Uhr (in ${dur((nx-Date.now())/6e4)})`:`Nächste IVB läuft, fertig um ${clock(nx,LV.ivb)} Uhr`;
 if(tpx!=null)$('h1').textContent=`Jetzt ${fmt(tpx)} – ${tpx>hi?`${fmt((tpx-hi)/c.w,2)} IVB-Breiten über dem IVB-High`:tpx<lo?`${fmt((lo-tpx)/c.w,2)} IVB-Breiten unter dem IVB-Low`:`in der IVB, ${fmt((tpx-lo)/c.w*100)} % über dem Low`} der letzten Session.`;
 $('h2').textContent=tl?nxt+'.':M>=390?'Session beendet – Regler zurückziehen, um zu sehen, was vorher absehbar war.':
  r.hit?`${nm} ist schon erreicht (${clock(o,r.t)}).`:isNaN(r.p)||r.n<5?`${nm}: zu wenige Vergleichsfälle für eine Quote.`:
  `${nm} bis Session-Ende: ${words(r.p)} – ${pct(r.p)}.`;
 const bn=S.basis==='mmt'?'MMT-Sessions':'Sessions der Historie';
 $('h3').innerHTML=`${dayLabel(c.d)}, ${clock(o,Math.min(M,389))} · ${statusText(c.me)} · aus ${n} vergleichbaren ${bn}`+(S.status?' mit gleichem Status':'')+'.'+
  (n<30?' <span style="color:#FFB74D">Unter 30 Fällen sind die Quoten grob.</span>':'');
 const rest=390-M;$('left').textContent=rest<=0?(tl?(Date.now()<nx?`nächste IVB in ${dur((nx-Date.now())/6e4)}`:'nächste IVB läuft'):'Session beendet'):`noch ${dur(rest)}`+(c.ch.live&&!c.ch.complete&&M>=liveMax(c.d)?' · live':'');
 $('progi').style.width=(M/390*100)+'%';
 $('mt').textContent=M>=390?'Session-Ende':clock(o,M)+' Uhr';syncTf();
 $('nfan').textContent=`Aus ${n} vergleichbaren ${bn}`;
 // Liste
 const all=Object.values(c.L);
 const open=all.filter(x=>!x.hit&&!isNaN(x.p)&&x.k!=='ivb_mid');
 const up=open.filter(x=>x.v>p).sort((a,b)=>a.v-b.v)[0],dn=open.filter(x=>x.v<p).sort((a,b)=>b.v-a.v)[0];
 C.cards=[up,dn].filter(Boolean).map(x=>x.k);if(!C.cards.includes(S.sel))C.cards.push(S.sel);
 const truth=x=>S.ghost&&!c.ch.live&&!x.hit&&x.t!==undefined&&M<390?(x.later?`erreicht ${clock(o,x.t)}`:'nicht erreicht'):'';
 if(!S.all){$('list').innerHTML=C.cards.map(k=>c.L[k]).sort((a,b)=>b.v-a.v).map(x=>{const st=D.style[x.k],ci=x.ci||[NaN,NaN];
   return `<button class='cd${x.k===S.sel?' sel':''}' data-k='${x.k}'><div class='r1'><span class='nm'>${st[0]}</span><span class='px'>${fmt(x.v)}</span><span class='big'>${x.hit?'✓':isNaN(x.p)?'–':pct(x.p)}</span></div>`+
   `<div class='r2'>${x.hit?`<span class='chip hit'>erreicht ${clock(o,x.t)}</span>`:`<span class='chip'>offen</span>`}<span>${x.dist>=0?'+':''}${fmt(x.dist*100,2)} %</span><span class='mut'>${x.hit?'':'erreichen es'}</span></div>`+
   (isNaN(x.p)?'':`<div class='trk'><i style='left:${ci[0]*100}%;width:${(ci[1]-ci[0])*100}%'></i><b style='left:${x.p*100}%'></b></div>`)+`</button>`}).join('')}
 else{let h='',pp=false;for(const x of all.sort((a,b)=>b.v-a.v)){if(!pp&&x.v<p){h+=`<div class='price'>Preis ${fmt(p)}</div>`;pp=true}
   h+=`<button class='rowl${x.k===S.sel?' sel':''}' data-k='${x.k}'><span class='dot' style='background:${D.style[x.k][1]}'></span><span>${D.style[x.k][0]} <em>${fmt(x.v)}</em></span><em>${x.hit?'✓ '+clock(o,x.t):truth(x)}</em><b>${x.hit?'':isNaN(x.p)?'–':pct(x.p)}</b></button>`}
  if(!pp)h+=`<div class='price'>Preis ${fmt(p)}</div>`;$('list').innerHTML=h}
 $('allbtn').textContent=S.all?'nur die nächsten':'alle Levels';
 // Details zum gewählten Level
 let dt='';
 if(r.hit)dt=`<p>${nm} wurde heute um ${clock(o,r.t)} erreicht.</p>`;
 else if(!isNaN(r.p)){
  if(!isNaN(r.beyond))dt+=`<div class='kv'><span>Session-Close ${r.v>p?'darüber':'darunter'}</span><b>${pct(r.beyond)}</b></div>`;
  if(r.nk)dt+=`<p>Von den Vergleichs-Sessions, die es erreichten, die Hälfte innerhalb von ${dur(r.med)}.</p>`;
  dt+=`<p class='mut'>95-%-Bereich ${fmt(r.ci[0]*100)}–${fmt(r.ci[1]*100)} % · ${r.nk} von ${r.n} Sessions</p>`;
  const t=truth(r);if(t)dt+=`<p class='mut'>An diesem Tag tatsächlich: ${t}.</p>`}
 else dt=`<p class='mut'>Keine passenden Vergleichsfälle.</p>`;
 $('detail').innerHTML=dt;
 draw()}

const cv=$('cv'),cx=cv.getContext('2d');
function geom(W){const narrow=W<560;return{narrow,PL:narrow?42:56,PR:narrow?96:150,PT:18,PB:24}}
function agg(list){const b=list.filter(Boolean);if(!b.length)return null;return[b[0][0],Math.max(...b.map(x=>x[1])),Math.min(...b.map(x=>x[2])),b[b.length-1][3]]}
// Kerzen für die Anzeige: {m: Start-Minute, w: Breite in Minuten, b: [o,h,l,c], past, form}
function candles(ch,M,tf){const out=candles0(ch,M,tf),E=dom();if(E<=390)return out;
 const get=m=>{const t=ch.o+m*6e4;return S.form&&S.form.t===t?S.form.b:bars1[t]},isF=m=>!!(S.form&&S.form.t===ch.o+m*6e4);
 if(tf===1){for(let m=390;m<E;m++){const b=get(m);if(b)out.push({m,w:1,b,past:true,form:isF(m),tail:true})}}
 else for(let a=390;a<E;a+=5){const ms=[];let f=false;for(let m=a;m<a+5&&m<E;m++){ms.push(get(m));f=f||isF(m)}const b=agg(ms);if(b)out.push({m:a,w:5,b,past:true,form:f,tail:true})}
 return out}
// Ende der Zeitachse: beim neuesten Tag nach Session-Ende läuft der Chart live weiter bis jetzt
function lastBarT(){let t=0;for(const k in bars1)if(+k>t)t=+k;if(S.form&&S.form.t>t)t=S.form.t;return t}
function tailOn(d){const ch=D.charts[d];return!!ch&&d===CH[CH.length-1]&&!(ch.live&&!ch.complete)}
function dom(d=S.day){if(!tailOn(d))return 390;const ch=D.charts[d],t=lastBarT();return t?Math.max(390,Math.min(1455,Math.round((t-ch.o)/6e4)+1)):390}
function tailPrice(){const t=lastBarT();return S.form&&S.form.t===t?S.form.b[3]:bars1[t]?bars1[t][3]:null}
function candles0(ch,M,tf){const m1=ch.m1,out=[],form=S.form&&ch.live&&!ch.complete&&M>=liveMax(S.day)?S.form:null;
 const fm=form?Math.round((form.t-ch.o)/6e4):-1;
 if(m1){const get=m=>m===fm?form.b:m1[m];
  if(tf===1){for(let m=0;m<390;m++){const b=get(m);if(b)out.push({m,w:1,b,past:m<M,form:m===fm})}return out}
  for(let k=0;k<78;k++){const a=5*k;if(a>=M&&!(fm>=a&&fm<a+5)){const b=agg(m1.slice(a,a+5));if(b)out.push({m:a,w:5,b,past:false});continue}
   const end=Math.min(a+5,M),ms=[];for(let m=a;m<end;m++)ms.push(m1[m]);if(fm>=a&&fm<a+5)ms.push(form.b);const b=agg(ms);if(b)out.push({m:a,w:5,b,past:true,form:fm>=a&&fm<a+5})}
  return out}
 const k0=Math.floor(M/5)-1;ch.c.forEach((b,k)=>{if(b)out.push({m:5*k,w:5,b,past:k<=k0})});return out}
function viewSpan(){const v=S.view||[0,dom()];return[v[0],v[1]]}
function draw(){if(!C.ch||!cv.offsetParent)return;
 const dpr=devicePixelRatio||1,W=cv.clientWidth,H=Math.max(360,Math.min(640,innerHeight-250));
 cv.style.height=H+'px';cv.width=W*dpr;cv.height=H*dpr;cx.setTransform(dpr,0,0,dpr,0,0);cx.clearRect(0,0,W,H);
 const c=C,lv=c.lv,M=c.M,o=c.ch.o,{narrow,PL,PR,PT,PB}=geom(W),pw=W-PL-PR,ph=H-PT-PB,[va,vb]=viewSpan();
 const keys=S.all?LK.filter(k=>lv[k]!=null):[...new Set(['ivb_high','ivb_low',...(C.cards||[])])];
 const cs=candles(c.ch,M,S.tf).filter(x=>x.m+x.w>va&&x.m<vb&&(S.ghost||x.past||x.form));
 let lo=Infinity,hi=-Infinity;const inc=v=>{if(v!=null&&isFinite(v)){lo=Math.min(lo,v);hi=Math.max(hi,v)}};
 cs.forEach(x=>{inc(x.b[1]);inc(x.b[2])});
 if(c.fan)c.fan.forEach(f=>{const m=f[0]*5+5;if(m>=va&&m<=vb+5){inc(f[1]);inc(f[5])}});
 ['ivb_high','ivb_low',...(C.cards||[])].forEach(k=>inc(lv[k]));
 const pad=(hi-lo)*.05;lo-=pad;hi+=pad;
 const X=m=>PL+(m-va)/(vb-va)*pw,Y=v=>PT+(hi-v)/(hi-lo)*ph;C.geo={PL,PR,pw,va,vb};
 cx.save();
 cx.font='11.5px system-ui';cx.lineWidth=1;
 const step=niceStep((hi-lo)/6);for(let v=Math.ceil(lo/step)*step;v<hi;v+=step){const y=Math.round(Y(v))+.5;cx.strokeStyle='#1c2028';cx.beginPath();cx.moveTo(PL,y);cx.lineTo(PL+pw,y);cx.stroke();cx.fillStyle='#7d8591';cx.textAlign='right';cx.fillText(fmt(v),PL-8,y+4)}
 const span=vb-va,ts=span>900?180:span>480?120:span>240?60:span>120?30:span>50?15:5;cx.textAlign='center';
 for(let m=Math.ceil(va);m<=vb;m++){const t=clock(o,m),mm=+t.slice(0,2)*60+ +t.slice(3);if(mm%ts===0){cx.fillStyle='#7d8591';cx.fillText(t,X(m),H-6)}}
 cx.beginPath();cx.rect(PL,0,pw,H);cx.clip();
 cx.fillStyle='rgba(255,255,255,.025)';cx.fillRect(PL,PT,Math.max(0,X(Math.min(M,390))-PL),ph);
 cx.fillStyle='rgba(242,183,5,.05)';cx.fillRect(PL,Y(lv.ivb_high),pw,Y(lv.ivb_low)-Y(lv.ivb_high));
 if(c.fan){const f=c.fan,xs=f.map((r,i)=>i?X(r[0]*5+5):X(M));
  const band=(a,b,col)=>{cx.beginPath();f.forEach((r,i)=>i?cx.lineTo(xs[i],Y(r[a])):cx.moveTo(xs[i],Y(r[a])));for(let i=f.length-1;i>=0;i--)cx.lineTo(xs[i],Y(f[i][b]));cx.closePath();cx.fillStyle=col;cx.fill()};
  band(1,5,'rgba(255,255,255,.07)');band(2,4,'rgba(255,255,255,.13)')}
 const labels=[];
 for(const k of keys){const v=lv[k];if(v==null)continue;const y=Y(v);if(y<PT-2||y>PT+ph+2)continue;
  const sel=k===S.sel,ivb=k==='ivb_high'||k==='ivb_low',r=c.L[k],st=D.style[k];
  const col=sel?'#FF7A3D':S.all?st[1]:ivb?'rgba(242,183,5,.75)':'#C9CED6';
  cx.strokeStyle=col;cx.lineWidth=sel?2:1;cx.setLineDash(sel||ivb?[]:[5,4]);cx.globalAlpha=r&&r.hit&&!sel?.45:1;
  cx.beginPath();cx.moveTo(PL,Math.round(y)+.5);cx.lineTo(PL+pw,Math.round(y)+.5);cx.stroke();cx.setLineDash([]);cx.globalAlpha=1;
  labels.push({y,tx:st[0]+' '+fmt(v),col,sel})}
 const bw=Math.max(1,pw/span*(S.tf===1?.7:5*.62));
 for(const x of cs){const b=x.b,up=b[3]>=b[0],xc=X(x.m+x.w/2);cx.globalAlpha=x.past||x.form?1:.2;cx.strokeStyle=cx.fillStyle=up?'#D5D9DF':'#6E7683';cx.lineWidth=1;
  cx.beginPath();cx.moveTo(Math.round(xc)+.5,Y(b[1]));cx.lineTo(Math.round(xc)+.5,Y(b[2]));cx.stroke();
  const y1=Y(Math.max(b[0],b[3])),y2=Y(Math.min(b[0],b[3]));
  if(x.form){cx.strokeStyle='#FF7A3D';cx.strokeRect(xc-bw/2+.5,y1+.5,bw-1,Math.max(1,y2-y1))}else cx.fillRect(xc-bw/2,y1,bw,Math.max(1,y2-y1))}
 cx.globalAlpha=1;
 if(S.tr)for(const t of c.ch.tr){if(t.em>=M&&!S.ghost)continue;const x1=X(t.em),x2=X(Math.max(t.xm,t.em+3)),long=t.s==='Long',col=t.R>0?'#81C784':'#E57373';
  cx.strokeStyle=col;cx.lineWidth=1.6;cx.beginPath();cx.moveTo(x1,Y(t.e));cx.lineTo(x2,Y(t.x));cx.stroke();
  const y=Y(t.e);cx.fillStyle=col;cx.beginPath();if(long){cx.moveTo(x1,y);cx.lineTo(x1-6,y+10);cx.lineTo(x1+6,y+10)}else{cx.moveTo(x1,y);cx.lineTo(x1-6,y-10);cx.lineTo(x1+6,y-10)}cx.fill();
  cx.fillStyle='#ddd';cx.font='11px system-ui';cx.textAlign='left';cx.fillText(`${t.r} ${t.s} ${t.R>0?'+':''}${fmt(t.R,2)} R`,x1+7,long?y+20:y-14)}
 const E=dom(),tp=E>390?tailPrice():null;
 if(E>390){const x0=Math.round(X(390))+.5,x1=Math.round(X(E))+.5;cx.fillStyle='rgba(120,160,255,.035)';cx.fillRect(x0,PT,x1-x0,ph);
  cx.strokeStyle='#3a404c';cx.lineWidth=1;cx.beginPath();cx.moveTo(x0,PT);cx.lineTo(x0,PT+ph);cx.stroke();
  cx.fillStyle='#7d8591';cx.textAlign='left';cx.font='11.5px system-ui';cx.fillText('Session-Ende · danach live',x0+6,PT+12);
  if(tp!=null){const yp=Y(tp),lv2=wsOk;cx.strokeStyle='#5d6470';cx.setLineDash([3,4]);cx.beginPath();cx.moveTo(x1,PT);cx.lineTo(x1,PT+ph);cx.moveTo(x1,yp);cx.lineTo(PL+pw,yp);cx.stroke();cx.setLineDash([]);
   cx.fillStyle='#A6ADB8';cx.textAlign='center';cx.font='12px system-ui';cx.fillText(lv2?'jetzt · live':'jetzt',Math.min(x1,PL+pw-30),PT-5);
   cx.fillStyle=lv2?'#FF7A3D':'#fff';cx.beginPath();cx.arc(x1,yp,3.5,0,7);cx.fill()}}
 const live=S.form&&c.ch.live&&!c.ch.complete&&M>=liveMax(S.day),pnow=live?S.form.b[3]:c.price;
 if(M<390){const x=Math.round(X(M))+.5,yp=Y(pnow);cx.strokeStyle='#5d6470';cx.setLineDash([3,4]);cx.lineWidth=1;cx.beginPath();cx.moveTo(x,PT);cx.lineTo(x,PT+ph);cx.stroke();
  cx.beginPath();cx.moveTo(x,yp);cx.lineTo(PL+pw,yp);cx.stroke();cx.setLineDash([]);
  cx.fillStyle='#A6ADB8';cx.textAlign='center';cx.font='12px system-ui';cx.fillText(live?'jetzt · live':'jetzt',x,PT-5);
  cx.fillStyle=live?'#FF7A3D':'#fff';cx.beginPath();cx.arc(x,yp,3.5,0,7);cx.fill()}
 cx.restore();
 // Beschriftungen rechts
 if(M<390)labels.push({y:Y(pnow),tx:fmt(pnow),price:true});else if(tp!=null)labels.push({y:Y(tp),tx:fmt(tp),price:true});
 labels.sort((a,b)=>a.y-b.y);for(let i=1;i<labels.length;i++)if(labels[i].y-labels[i-1].y<17)labels[i].y=labels[i-1].y+17;
 cx.font=(narrow?'10.5px':'12px')+' system-ui';cx.textAlign='left';
 for(const l of labels){const tw=Math.min(cx.measureText(l.tx).width+10,PR-8);cx.fillStyle=l.price?'#fff':l.sel?'#FF7A3D':'#151922';cx.fillRect(PL+pw+6,l.y-9,tw,18);
  if(!l.sel&&!l.price){cx.strokeStyle='#323844';cx.strokeRect(PL+pw+6.5,l.y-8.5,tw-1,17)}
  cx.save();cx.beginPath();cx.rect(PL+pw+6,l.y-9,tw,18);cx.clip();cx.fillStyle=l.sel||l.price?'#111':'#C9CED6';cx.fillText(l.tx,PL+pw+11,l.y+4);cx.restore()}
 if(S.hover){const [hx,hy]=S.hover;if(hx>=PL&&hx<=PL+pw&&hy>=PT&&hy<=PT+ph){
  cx.strokeStyle='rgba(255,255,255,.3)';cx.lineWidth=1;cx.setLineDash([2,3]);cx.beginPath();cx.moveTo(hx,PT);cx.lineTo(hx,PT+ph);cx.moveTo(PL,hy);cx.lineTo(PL+pw,hy);cx.stroke();cx.setLineDash([]);
  const v=hi-(hy-PT)/ph*(hi-lo),m=va+(hx-PL)/pw*(vb-va);tag(fmt(v),2,hy,'left');tag(clock(o,Math.floor(m)),hx,H-12,'center');
  const lines=[];const x=cs.find(q=>m>=q.m&&m<q.m+q.w);
  if(x)lines.push(`${clock(o,x.m)}  O ${fmt(x.b[0])}  H ${fmt(x.b[1])}  T ${fmt(x.b[2])}  C ${fmt(x.b[3])}${x.past||x.form?'':'  (danach)'}`);
  if(c.fan&&m>M&&m<=390){const f=c.fan.find(r=>r[0]*5+5>=m)||c.fan[c.fan.length-1];lines.push(`Um ${clock(o,f[0]*5+5)} war die Hälfte der Vergleichsfälle zwischen ${fmt(f[2])} und ${fmt(f[4])}`)}
  if(lines.length){cx.font='12px system-ui';const tw=Math.max(...lines.map(s=>cx.measureText(s).width))+16,bx=Math.max(PL,Math.min(hx+12,PL+pw-tw)),by=Math.max(PT,hy-24-lines.length*17);
   cx.fillStyle='rgba(20,24,32,.95)';cx.fillRect(bx,by,tw,lines.length*17+8);cx.fillStyle='#E6E6E6';cx.textAlign='left';lines.forEach((s,i)=>cx.fillText(s,bx+8,by+17+i*17))}}}
}
// Zoom / Verschieben: Mausrad, Ziehen, zwei Finger; senkrechtes Wischen scrollt die Seite
function setView(a,b){const E=dom(),s=Math.max(20,Math.min(E,b-a));a=Math.max(0,Math.min(E-s,a));S.view=s>=E?null:[a,a+s];draw()}
function zoomAt(f,mx){const [a,b]=viewSpan(),m=a+(mx-C.geo.PL)/C.geo.pw*(b-a);setView(m-(m-a)*f,m+(b-m)*f)}
const ptr=new Map();let gest=null;
cv.addEventListener('wheel',e=>{if(!C.geo)return;e.preventDefault();const r=cv.getBoundingClientRect();zoomAt(e.deltaY>0?1.15:1/1.15,e.clientX-r.left)},{passive:false});
cv.addEventListener('pointerdown',e=>{cv.setPointerCapture(e.pointerId);const r=cv.getBoundingClientRect();ptr.set(e.pointerId,[e.clientX-r.left,e.clientY-r.top]);
 const v=viewSpan();gest={v,start:[...ptr.values()].map(p=>p.slice()),moved:false,axis:null,sy:e.clientY}});
cv.addEventListener('pointermove',e=>{const r=cv.getBoundingClientRect(),p=[e.clientX-r.left,e.clientY-r.top];
 if(!ptr.has(e.pointerId)){if(e.pointerType==='mouse'){S.hover=p;requestAnimationFrame(draw)}return}
 ptr.set(e.pointerId,p);const g=gest,pts=[...ptr.values()],[a,b]=g.v,per=(b-a)/C.geo.pw;
 if(pts.length>=2&&g.start.length>=2){const d0=Math.abs(g.start[0][0]-g.start[1][0])||1,d1=Math.abs(pts[0][0]-pts[1][0])||1,mid=(g.start[0][0]+g.start[1][0])/2,m=a+(mid-C.geo.PL)*per,f=d0/d1;
  g.moved=true;setView(m-(m-a)*f,m+(b-m)*f);return}
 const dx=p[0]-g.start[0][0],dy=p[1]-g.start[0][1];
 if(!g.axis&&Math.hypot(dx,dy)>8)g.axis=Math.abs(dx)>Math.abs(dy)?'x':'y';
 if(g.axis==='x'){g.moved=true;setView(a-dx*per,b-dx*per)}
 else if(g.axis==='y'&&e.pointerType!=='mouse'){g.moved=true;scrollBy(0,g.sy-e.clientY);g.sy=e.clientY}
 if(e.pointerType==='mouse'){S.hover=p;requestAnimationFrame(draw)}});
const up=e=>{const g=gest;ptr.delete(e.pointerId);if(g&&!g.moved&&e.pointerType!=='mouse'&&e.type==='pointerup'){const r=cv.getBoundingClientRect();S.hover=S.hover?null:[e.clientX-r.left,e.clientY-r.top];draw()}
 if(ptr.size===0)gest=null;else if(gest){gest.v=viewSpan();gest.start=[...ptr.values()].map(p=>p.slice())}};
cv.addEventListener('pointerup',up);cv.addEventListener('pointercancel',up);
cv.addEventListener('pointerleave',e=>{if(e.pointerType==='mouse'){S.hover=null;requestAnimationFrame(draw)}});
cv.addEventListener('dblclick',()=>setView(0,dom()));
function tag(t,x,y,al){cx.font='11px system-ui';const w=cx.measureText(t).width+8;const bx=al==='center'?x-w/2:x;cx.fillStyle='#2b313c';cx.fillRect(bx,y-8,w,16);cx.fillStyle='#fff';cx.textAlign='left';cx.fillText(t,bx+4,y+4)}
function niceStep(r){const p=Math.pow(10,Math.floor(Math.log10(r))),n=r/p;return(n<1.5?1:n<3.5?2:n<7.5?5:10)*p}

const sel=$('day'),mi=$('m');
function fillDays(){const h=CH.slice().reverse().map(d=>{const c=D.charts[d];return`<option value='${d}'>${dayLabel(d)} · ${c.live&&!c.complete?'läuft (live)':D.scenarios[c.scen]||''}${c.live?' · '+c.src:''}</option>`}).join('');if(sel.innerHTML!==h)sel.innerHTML=h;if(S.day)sel.value=S.day}
function tailView(){const E=dom();return E>600?[E-480,E]:null}
function setDay(d){S.day=d;sel.value=d;S.pinned=false;S.sel=null;S.hover=null;S.view=tailView();loadM1(d);const lm=liveMax(d);if(S.M>lm)S.M=lm;mi.max=lm;mi.value=S.M;mmtForm();render()}
sel.onchange=()=>setDay(sel.value);
$('prev').onclick=()=>{const i=CH.indexOf(S.day);if(i>0)setDay(CH[i-1])};
$('next').onclick=()=>{const i=CH.indexOf(S.day);if(i<CH.length-1)setDay(CH[i+1])};
document.querySelectorAll('#basis button').forEach(b=>b.onclick=()=>{S.basis=b.dataset.v;if(!S.stTouched){S.status=S.basis==='hist';$('o_status').checked=S.status}syncCtl();render()});
function syncCtl(){document.querySelectorAll('#basis button').forEach(b=>b.classList.toggle('on',b.dataset.v===S.basis));$('kwrap').style.display=S.basis==='hist'?'flex':'none';
 document.querySelector("#basis [data-v=mmt]").textContent=`MMT-Sessions (${D.mmt.reduce((a,b)=>a+b,0)})`;
 document.querySelector("#basis [data-v=hist]").textContent=`ganze Historie (${N})`}
$('o_status').onchange=e=>{S.status=e.target.checked;S.stTouched=true;render()};
$('o_k').oninput=e=>{S.K=+e.target.value;$('kv').textContent=S.K;render()};
$('o_ghost').onchange=e=>{S.ghost=e.target.checked;render()};
$('o_tr').onchange=e=>{S.tr=e.target.checked;draw()};
mi.oninput=()=>{S.M=+mi.value;render()};
const setM=v=>{S.M=Math.max(15,Math.min(liveMax(S.day),v));mi.value=S.M;render()};
$('mm').onclick=()=>setM(S.M-5);$('mp').onclick=()=>setM(S.M+5);
let timer=null;function stop(){clearInterval(timer);timer=null;$('play').textContent='▶'}
$('play').onclick=()=>{if(timer)return stop();if(S.M>=liveMax(S.day))setM(15);$('play').textContent='❚❚';timer=setInterval(()=>{if(S.M>=liveMax(S.day))return stop();setM(S.M+5)},140)};
function syncTf(){document.querySelectorAll('#tf button').forEach(b=>{b.classList.toggle('on',+b.dataset.v===S.tf);b.disabled=+b.dataset.v===1&&!(C.ch&&C.ch.m1)})}
document.querySelectorAll('#tf button').forEach(b=>b.onclick=()=>{S.tf=+b.dataset.v;syncTf();draw()});
$('zi').onclick=()=>{const [a,b]=viewSpan(),E=dom(),m=Math.min(Math.max(E>390?E:S.M,a),b);setView(m-(m-a)/1.5,m+(b-m)/1.5)};
$('zo').onclick=()=>{const [a,b]=viewSpan(),m=(a+b)/2;setView(m-(b-a)*.75,m+(b-a)*.75)};
$('zr').onclick=()=>setView(0,dom());
function loadM1(d){const ch=D.charts[d];if(!ch||ch.m1||ch.live||!META.lazy1||ch.m1p)return;ch.m1p=fetch('c1/'+d+'.json').then(r=>r.ok?r.json():null).then(a=>{if(a){ch.m1=a;if(S.day===d)render()}}).catch(()=>{})}
$('allbtn').onclick=()=>{S.all=!S.all;render()};
$('setbtn').onclick=()=>{const s=$('settings');s.hidden=!s.hidden};
$('list').onclick=e=>{const b=e.target.closest('.cd,.rowl');if(!b)return;S.sel=b.dataset.k;S.pinned=true;render()};
addEventListener('keydown',e=>{if(location.hash&&location.hash!=='#chart')return;const tg=e.target.tagName;if(tg==='SELECT'||(tg==='INPUT'&&e.target.type!=='range'))return;
 const st=e.shiftKey?5:1;if(e.key==='ArrowRight'){setM(S.M+st);e.preventDefault()}if(e.key==='ArrowLeft'){setM(S.M-st);e.preventDefault()}});
addEventListener('resize',()=>requestAnimationFrame(draw));
document.querySelectorAll('tr.go').forEach(tr=>tr.onclick=()=>{if(D.charts[tr.dataset.day]){S.tr=true;$('o_tr').checked=true;location.hash='chart';setDay(tr.dataset.day)}});
// ---------------------------------------------------------------- Live: laufende Session direkt von Binance
const LV=META.live,TL=['ivb_mid','prot_up','prot_dn','ext_avg_up','ext_avg_dn','std1_up','std1_dn','std2_up','std2_dn','std3_up','std3_dn','pd_ivb_high','pd_ivb_mid','pd_ivb_low'];
const MK=['prot_up','prot_dn','ext_avg_up','ext_avg_dn','std1_up','std1_dn','std2_up','std2_dn','std3_up','std3_dn'];
const SRC=[['https://fapi.binance.com/fapi/v1/klines','Binance Perps'],['https://data-api.binance.vision/api/v3/klines','Binance Spot – Perp-Kurse nicht erreichbar']];
let bars1={},liveSrc=null,liveErr='',liveTimer=null;
const ymd=ms=>new Date(ms).toISOString().slice(0,10);
function store(k,v){try{if(v===undefined)return JSON.parse(localStorage.getItem(k)||'null');localStorage.setItem(k,JSON.stringify(v))}catch(e){return null}}
function liveDays(){const out=[];let d=Date.parse(LV.last[0]+'T00:00:00Z')+864e5;while(d+LV.open_min*6e4<=Date.now()){out.push(d);d+=864e5}return out}
async function pull(){
 const first=Date.parse(LV.last[0]+'T00:00:00Z')+(LV.open_min+(LV.last[3]?LV.len:0))*6e4,have=Object.keys(bars1).map(Number),start=have.length?Math.max(...have)+6e4:first;
 for(const [url,name] of (liveSrc?[SRC.find(s=>s[1]===liveSrc)]:SRC)){
  try{let cur=start;for(let i=0;i<8;i++){const r=await fetch(`${url}?symbol=BTCUSDT&interval=1m&startTime=${cur}&limit=1500`);if(!r.ok)throw Error('HTTP '+r.status);
    const a=await r.json();if(!Array.isArray(a)||!a.length)break;const now=Date.now();
    for(const k of a)if(k[0]+6e4<=now)bars1[k[0]]=[+k[1],+k[2],+k[3],+k[4]];cur=a[a.length-1][0]+6e4;if(a.length<1500)break}
   liveSrc=name;liveErr='';return}catch(e){liveErr=String(e.message||e)}}}
function mmtFactors(e,hi,lo){const w=hi-lo,out={};if(!(w>0))return out;
 for(const [side,sg,edge] of [['up',1,hi],['dn',-1,lo]]){const dist=k=>e[k+'_'+side]==null||e[k+'_'+side]===''?null:sg*(+e[k+'_'+side]-edge)/w;
  if(out.prot==null&&dist('prot')!=null)out.prot=dist('prot');if(out.avg==null&&dist('ext_avg')!=null)out.avg=dist('ext_avg');
  if(out.std==null){const v=LAD.map(dist);for(let i=0;i<3&&out.std==null;i++)for(let j=i+1;j<4;j++)if(v[i]!=null&&v[j]!=null&&out.std==null)out.std=(v[j]-v[i])/(j-i)}}
 return out}
function first(n,from,f){for(let m=from;m<n;m++)if(f(m))return m;return -1}
function sessionFrom(d,prev,extHist){ // eine Live-Session wie ivb.sessions/levels/scenarios
 const L=LV.len,I=LV.ivb,o=d+LV.open_min*6e4,O=[],H=[],Lo=[],C=[];let n=0;
 for(let m=0;m<L;m++){const b=bars1[o+m*6e4];if(b){O[m]=b[0];H[m]=b[1];Lo[m]=b[2];C[m]=b[3];if(n===m)n=m+1}else{O[m]=H[m]=Lo[m]=C[m]=NaN}}
 if(n<I)return{d,o,n,pending:true};
 const hi=Math.max(...H.slice(0,I)),lo=Math.min(...Lo.slice(0,I)),w=hi-lo,mid=(hi+lo)/2;
 // EXT-Statistik der letzten N abgeschlossenen Sessions (gepoolt, ohne Nullen, ddof)
 const win=extHist.slice(-LV.lookback);let vals=[];for(const [,u,v] of win){if(LV.zero||u>0)vals.push(u);if(LV.zero||v>0)vals.push(v)}
 const avg=vals.reduce((a,b)=>a+b,0)/vals.length,sd=Math.sqrt(Math.max(0,vals.reduce((a,b)=>a+(b-avg)**2,0)/(vals.length-LV.ddof)));
 const lv={ivb_high:hi,ivb_mid:mid,ivb_low:lo,prot_up:hi+LV.prot*w,prot_dn:lo-LV.prot*w,ext_avg_up:hi+avg*w,ext_avg_dn:lo-avg*w,
  pd_ivb_high:prev?prev[0]:null,pd_ivb_mid:prev?(prev[0]+prev[1])/2:null,pd_ivb_low:prev?prev[1]:null};
 for(const k of [1,2,3]){lv['std'+k+'_up']=lv.ext_avg_up+k*sd*w;lv['std'+k+'_dn']=lv.ext_avg_dn-k*sd*w}
 const day=ymd(d),man=store('mmt:'+day)||LV.ref[day]||null;let src='berechnet';
 if(man){const f=mmtFactors(man,hi,lo);
  if(f.prot!=null){lv.prot_up=hi+f.prot*w;lv.prot_dn=lo-f.prot*w}
  if(f.avg!=null){lv.ext_avg_up=hi+f.avg*w;lv.ext_avg_dn=lo-f.avg*w;if(f.std!=null)for(const k of [1,2,3]){lv['std'+k+'_up']=lv.ext_avg_up+k*f.std*w;lv['std'+k+'_dn']=lv.ext_avg_dn-k*f.std*w}}
  if(f.prot!=null||f.avg!=null)src=(f.prot!=null&&f.avg!=null&&f.std!=null)?'MMT':'MMT (teilweise)'}
 // Ereignisse (nur aus vorhandenen Minuten)
 const T={};
 for(const k of TL){const v=lv[k];T[k]=v==null?-1:first(n,I,m=>{const p=m?C[m-1]:C[0];return Math.min(Lo[m],p)<=v&&Math.max(H[m],p)>=v})}
 const [K,tf]=LV.acc,c15=[];for(let j=0;I+(j+1)*tf-1<L;j++)c15.push(I+(j+1)*tf-1);
 const acc=(lvl,up)=>{let run=0;for(let j=0;j<c15.length;j++){const c=C[c15[j]];if(!(c15[j]<n))return -1;run=(up?c>lvl:c<lvl)?run+1:0;if(run===K)return c15[j]}return -1};
 T.acc_up=acc(lv.prot_up,true);T.acc_dn=acc(lv.prot_dn,false);
 T.ivb_high=first(n,I,m=>H[m]>hi);T.ivb_low=first(n,I,m=>Lo[m]<lo);
 const inside=m=>m>=I&&C[m]<=hi&&C[m]>=lo;
 const complete=n>=L;let scen='';
 if(complete){const ret=t=>t<0?-1:first(n,t+1,m=>LV.reentry==='touch'?false:LV.reentry==='close_15m'?c15.includes(m)&&inside(m):inside(m));
  const back=t=>t<0?-1:(c15.find(c=>c>t&&inside(c))??-1);
  const up=T.prot_up>=0,dn=T.prot_dn>=0,s=up?'up':'dn',g=k=>T[k+'_'+s];
  const std2=g('std2')>=0,ac=g('acc')>=0,rt=ret(g('acc'))>=0,bk=back(g('prot'))>=0;
  scen=up&&dn?'E':!up&&!dn?'A':std2?'D':ac&&!rt?'B':ac&&rt?'F':bk?'C':'G'}
 const c5=[],P=[];let lastC=null;
 for(let k=0;k<L/5;k++){const ms=[0,1,2,3,4].map(i=>k*5+i).filter(m=>m<n);if(!ms.length){c5.push(null);P.push(lastC==null?null:Math.round((lastC-mid)/w*100));continue}
  c5.push([O[ms[0]],Math.max(...ms.map(m=>H[m])),Math.min(...ms.map(m=>Lo[m])),C[ms[ms.length-1]]].map(x=>Math.round(x*10)/10));lastC=C[ms[ms.length-1]];P.push(Math.round((lastC-mid)/w*100))}
 const post=H.slice(I,n),postL=Lo.slice(I,n),ext=[day,Math.max(0,Math.max(...post)-hi)/w,Math.max(0,lo-Math.min(...postL))/w];
 const R={};for(const k of LK)R[k]=lv[k]==null?null:Math.round((lv[k]-mid)/w*100);
 const m1=[];for(let m=0;m<L;m++)m1.push(m<n?[O[m],H[m],Lo[m],C[m]]:null);
 return{d,o,n,day,lv,src,T,scen,complete,c5,P,R,ext,m1,ivb:[hi,lo],mmt:src.startsWith('MMT')?1:0}}
let histN=0,liveSet=[];
function applyLive(){ // Live-Sessions an D anhängen (vorherige Live-Einträge ersetzen)
 for(const a of ['days','mmt','scen','P'])D[a].length=histN;for(const k in D.T)D.T[k].length=histN;for(const k in D.R)D.R[k].length=histN;
 for(const s of liveSet)if(s.day)delete D.charts[s.day];
 liveSet=[];let prev=[LV.last[1],LV.last[2]],ext=LV.ext.slice();
 for(const d of liveDays()){const s=sessionFrom(d,prev,ext);liveSet.push(s);if(s.pending)break;
  D.days.push(s.day);D.mmt.push(s.mmt);D.scen.push(s.scen||'G');D.P.push(s.P);
  for(const k in D.T)D.T[k].push(s.T[k]??-1);for(const k in D.R)D.R[k].push(s.R[k]??null);
  D.charts[s.day]={o:s.o,src:s.src,scen:s.scen,lv:s.lv,c:s.c5,m1:s.m1,tr:[],live:true,complete:s.complete,n:s.n};
  prev=s.ivb;if(s.complete)ext.push(s.ext)}
 reindex()}
function liveMax(d){const ch=D.charts[d];return ch&&ch.live&&!ch.complete?Math.max(15,ch.n):390}
const WSS={'Binance Perps':'wss://fstream.binance.com/ws/btcusdt@kline_1m','Binance Spot – Perp-Kurse nicht erreichbar':'wss://data-stream.binance.vision/ws/btcusdt@kline_1m'};
let ws=null,wsOk=false,wsFail=0,wsT=null,hdrT=0;
function connectWS(){if(!liveSrc||ws)return;try{ws=new WebSocket(WSS[liveSrc])}catch(e){ws=null;return}
 ws.onopen=()=>{wsOk=true;wsFail=0;header()};
 ws.onmessage=e=>{let k;try{k=JSON.parse(e.data).k}catch(_){return}if(!k)return;const v=[+k.o,+k.h,+k.l,+k.c];
  if(k.x){bars1[k.t]=v;if(S.form&&S.form.t<=k.t)S.form=null;clearTimeout(wsT);wsT=setTimeout(()=>refresh(false),150)}
  else{S.form={t:k.t,b:v};const now=Date.now();if(now-hdrT>500){hdrT=now;header();if(dom()>390&&S.M>=390){render();return}}requestAnimationFrame(draw)}};
 ws.onclose=()=>{ws=null;wsOk=false;header();setTimeout(connectWS,Math.min(30000,1500*2**wsFail++))};
 ws.onerror=()=>{try{ws.close()}catch(_){}}}
function header(){const last=Math.max(0,...Object.keys(bars1).map(Number)),pend=liveSet.find(s=>s.pending);
 const px=S.form?' · '+fmt(S.form.b[3],1):'';
 $('live').innerHTML=liveSrc?`<span class='dotl${wsOk?'':' off'}'></span>${wsOk?'Live':'Abruf alle 60 s'} · ${liveSrc}${px}`+(pend?` · IVB der nächsten Session fertig um ${clock(pend.o,LV.ivb)}`:''):
  (liveErr?`Live nicht erreichbar (${liveErr}) – Stand der Historie`:'')}
async function refresh(doPull){const wasMax=S.M>=liveMax(S.day),last0=CH[CH.length-1],follow=wasMax&&S.day===last0,d0=dom();if(doPull)await pull();applyLive();fillDays();
 const last1=CH[CH.length-1];if(follow&&last1!==last0){setDay(last1);S.M=liveMax(last1)}
 const d1=dom();if(S.view&&d1>d0&&S.view[1]>=d0-1){const s=S.view[1]-S.view[0];S.view=[d1-s,d1]}else if(!S.view&&d0<=600)S.view=tailView();
 const lm=liveMax(S.day);if(wasMax||S.M>lm)S.M=lm;mi.max=lm;mi.value=S.M;
 if(wasMax&&S.view&&S.M>S.view[1]-5){const s=S.view[1]-S.view[0];setView(S.M-s*.8,S.M+s*.2)}
 header();render();connectWS()}
function mmtForm(){const ch=D.charts[S.day],box=$('mmtbox');if(!ch){box.innerHTML='';return}
 const day=S.day,cur=ch.live?(store('mmt:'+day)||LV.ref[day]||{}):{};
 if(!ch.live){box.innerHTML=`<summary>MMT-Werte</summary><p class='note'>Für vergangene Tage stehen die Werte in <code>reference/mmt_reference.yaml</code> im Repo. Dort auf GitHub eintragen oder mir schicken – die nächtliche Aktualisierung übernimmt sie.</p>`;return}
 box.innerHTML=`<summary>MMT-Werte für ${dayLabel(day)} eintragen</summary><p class='note'>Eine Seite genügt (MMT zeichnet symmetrisch). Gespeichert in diesem Browser.</p><div class='mf'>`+
  MK.map(k=>`<label>${D.style[k][0]}<input inputmode='decimal' data-k='${k}' value='${cur[k]??''}'></label>`).join('')+
  `</div><div class='grp'><button id='mmtsave'>Übernehmen</button><button id='mmtcopy'>Als YAML kopieren</button><button id='mmtdel'>Löschen</button></div><p id='mmtmsg' class='note'></p>`;
 const vals=()=>{const v={};box.querySelectorAll('input').forEach(i=>{const x=parseFloat(i.value.replace(/\./g,'').replace(',','.'));if(isFinite(x))v[i.dataset.k]=x});return v};
 $('mmtsave').onclick=()=>{store('mmt:'+day,vals());applyLive();render();$('mmtmsg').textContent='Übernommen.'};
 $('mmtdel').onclick=()=>{try{localStorage.removeItem('mmt:'+day)}catch(e){}applyLive();render()};
 $('mmtcopy').onclick=async()=>{const v=vals(),lv=ch.lv,t=`'${day}':\n`+['ivb_high','ivb_mid','ivb_low'].map(k=>`  ${k}: ${Math.round(lv[k]*10)/10}`).join('\n')+'\n'+Object.entries(v).map(([k,x])=>`  ${k}: ${x}`).join('\n');
  try{await navigator.clipboard.writeText(t);$('mmtmsg').textContent='Kopiert – in reference/mmt_reference.yaml einfügen.'}catch(e){$('mmtmsg').textContent=t}}}

function merge(p){const n0=D.days.length;D.days.push(...p.days);D.mmt.push(...p.mmt);D.scen.push(...p.scen);D.P.push(...p.P);
 for(const k in p.T){(D.T[k]=D.T[k]||[]).push(...p.T[k])}for(const k in p.R){(D.R[k]=D.R[k]||[]).push(...p.R[k])}}
async function init(){
 try{const parts=INLINE?META.months.map(m=>INLINE[m]):await Promise.all(META.months.map(m=>fetch('data/'+m+'.json').then(r=>{if(!r.ok)throw Error(m+': HTTP '+r.status);return r.json()})));parts.forEach(merge)}
 catch(e){$('h1').textContent='Daten konnten nicht geladen werden ('+e.message+').';return}
 histN=D.days.length;reindex();fillDays();S.day=CH[CH.length-1];syncCtl();setDay(S.day);show(location.hash.slice(1));
 if(!INLINE){await refresh(true);const ld=CH.filter(d=>D.charts[d].live);if(ld.length&&S.day!==ld[ld.length-1]){S.M=390;setDay(ld[ld.length-1]);S.M=liveMax(S.day);mi.value=S.M;render()}
  connectWS();liveTimer=setInterval(()=>{if(!document.hidden)refresh(true)},60000);document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh(true)})}}
init();
</script></body></html>"""

if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--site"]:
        main(Path(args[1]) if len(args) > 1 else ROOT / "site", site=True)
    else:
        main(Path(args[0]) if args else ROOT / "export" / "index.html")
