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
from ivb.style import LEVEL_STYLE  # noqa: E402
from ivb.config import LevelParams, ScenarioParams, SessionParams, data_dir, load_config  # noqa: E402
from ivb.levels import compute_levels  # noqa: E402
from ivb.scenarios import SCENARIOS, TOUCH_LEVELS, build_matrices, session_events  # noqa: E402
from ivb.sessions import build_sessions, session_bounds, session_open_utc  # noqa: E402
from ivb.stats import level_reactions, wilson  # noqa: E402
from ivb.validation import CARRY_DAYS, apply_mmt, compare, load_reference, mmt_factors  # noqa: E402
from ivb import selfcheck as SC  # noqa: E402
from ivb import probability as PB  # noqa: E402
from ivb import overnight as ON  # noqa: E402
from ivb import reaction as RX  # noqa: E402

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
                s, num = fmts[c].format(v).replace(",", " ").replace(".", ","), True
            elif isinstance(v, (int, float, np.integer, np.floating)):
                s, num = (f"{v:.1f}".replace(".", ",") if isinstance(v, (float, np.floating)) else f"{v}"), True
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
    wd = P["ivb_width"].to_numpy(float)
    lrw = SC.rel_width(np.round(wd, 1))   # relative IVB-Breite (wie im Browser aus den gerundeten Breiten)
    T = {}
    for c in TCOLS:
        T[c] = ev.loc[pool, f"t_{c}"].astype(int).tolist()
    T["ivb_high"] = ev.loc[pool, "t_out_up"].astype(int).tolist()
    T["ivb_low"] = ev.loc[pool, "t_out_dn"].astype(int).tolist()
    R = {k: [None if not np.isfinite(v) else int(round(v)) for v in ((P[k] - P["ivb_mid"]) / P["ivb_width"] * 100)]
         for k in LKEYS}

    charts, m1 = {}, {}
    # Chart: MMT-Tage und Tage mit fortgeschriebenen MMT-Faktoren (Letztere zählen nicht zur Statistik)
    shown = lv.index[lv["level_src"].str.startswith(("MMT", "fortgeschrieben")) & lv["complete"]]
    for d in shown:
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
        m1[f"{d:%Y-%m-%d}"] = [None if not np.isfinite(h[m]) else [round(float(o[m]), 1), round(float(h[m]), 1),
                                round(float(l[m]), 1), round(float(c[m]), 1)] for m in range(len(c))]
        rx = RX.session_reactions(h, l, c, {k: row.get(k) for k in ("ivb_high", "ivb_low", *RX.KEYS)}, sp.ivb_minutes)
        charts[f"{d:%Y-%m-%d}"] = {
            "o": int(row["open_utc"].timestamp() * 1000), "src": row["level_src"], "scen": ev.at[d, "scenario"],
            "rx": {k: list(v) for k, v in rx.items() if v[0] >= 0},
            "lv": {k: (None if pd.isna(row.get(k)) else round(float(row[k]), 1)) for k in LKEYS},
            "c": bars}

    # Sessions je Monat (die Website lädt sie einzeln; alte Monate ändern sich nicht mehr)
    # abgeschlossene Jahre als eine Datei, das laufende Jahr je Monat
    ym = pd.Index(pool).strftime("%Y-%m")
    months = np.where(pool.year < pool.year.max(), pd.Index(pool).strftime("%Y"), ym)
    POOL = {}
    for m in sorted(set(months)):
        ix = np.flatnonzero(months == m)
        POOL[m] = {"days": [f"{pool[i]:%Y-%m-%d}" for i in ix], "mmt": [int(pool[i] in basis) for i in ix],
                   "W": [round(float(wd[i]), 1) for i in ix],
                   "scen": [ev.at[pool[i], "scenario"] for i in ix], "P": [path[i] for i in ix],
                   "T": {k: [v[i] for i in ix] for k, v in T.items()}, "R": {k: [v[i] for i in ix] for k, v in R.items()}}

    # Parameter, damit der Browser die laufende Session selbst rechnet (wie ivb.levels / ivb.scenarios)
    tz_, open_min, length = session_bounds(sp)
    cs = sess[sess["complete"]]
    last = sess.index[-1]
    LIVE = {"tz": "ny" if tz_ == "America/New_York" else "utc" if tz_ == "UTC" else tz_, "open_min": open_min, "len": length, "ivb": sp.ivb_minutes, "acc": [sc.accept_bars, sc.accept_tf_minutes],
            "reentry": sc.reentry, "lookback": lp.lookback, "prot": lp.prot_factor, "zero": bool(lp.ext_include_zero),
            "ddof": lp.ext_ddof, "rev": RX.REV, "pooled": lp.ext_pool == "pooled", "unit": lp.ext_unit,
            "ext": [[f"{d:%Y-%m-%d}", round(float(u), 7), round(float(v), 7)]
                    for d, u, v in zip(cs.index[-40:], cs["ext_up_w"].iloc[-40:], cs["ext_dn_w"].iloc[-40:])],
            "last": [f"{last:%Y-%m-%d}", float(sess.at[last, "ivb_high"]), float(sess.at[last, "ivb_low"]),
                     bool(sess.at[last, "complete"])],
            "ref": {f"{d:%Y-%m-%d}": v for d, v in ref.items() if d > last},
            "mf": {f"{d:%Y-%m-%d}": {k: round(x, 5) for k, x in mmt_factors(v, sess.at[d, "ivb_high"], sess.at[d, "ivb_low"]).items()}
                   for d, v in ref.items() if d in sess.index and d > last - pd.Timedelta(days=CARRY_DAYS + 1)},
            "carry": CARRY_DAYS,
            "refh": {f"{d:%Y-%m-%d}": v for d, v in ref.items() if d <= last and d > last - pd.Timedelta(days=60)}}
    if not site:
        for k, v in m1.items():
            charts[k]["m1"] = v
    # Selbstkontrolle der Quoten: beide Quellen, die bessere wird Standard auf der Seite
    ismmt = [int(d in basis) for d in pool]
    f_last, f_mmt = SC.level_forecasts(T, path, ismmt, "last", lrw), SC.level_forecasts(T, path, ismmt, "mmt", lrw)
    qcmp = SC.compare_bases(f_last, f_mmt, sum(ismmt))
    # Nacht bis zur nächsten Session (Korridor, Vorschau) – mit oder ohne Normierung, je nachdem was besser traf
    NI = ON.nights(df, cs, length, sp.ivb_minutes, lambda d: session_open_utc(d, sp))
    n_scaled, n_fa, n_fb = ON.best_scaling(NI)
    night = {**ON.export(NI), "scaled": bool(n_scaled)}
    # Quoten zur aktuellen Lage (ganze Historie, IVB exakt wie MMT)
    LS = PB.live_states(mx.rows(pool), lv0.loc[pool, "ivb_high"].to_numpy(float), lv0.loc[pool, "ivb_low"].to_numpy(float),
                        sp.ivb_minutes)
    lt = PB.live_table(LS)
    META = {"charts": charts, "months": sorted(POOL), "live": LIVE, "lazy1": site, "fan_n": SC.FAN_N,
            "q_n": SC.QUOTE_N, "sim_win": SC.SIM_WIN, "wn": SC.WIDTH_N, "qbasis": qcmp["best"], "night": night, "lt": lt, "lt_from": f"{pool[0]:%m/%Y}",
            "style": {k: [v[0], v[1], v[2]] for k, v in LEVEL_STYLE.items()}, "scenarios": SCENARIOS}

    sec = {"chart": CHART_HTML}

    # ------------------------------------------------------------------ Statistik
    def ci(k, n):
        lo, hi = wilson(k, n)
        return f"{lo * 100:.0f}–{hi * 100:.0f} %" if n else "–"

    cnt = E["scenario"].value_counts().reindex(list(SCENARIOS)).fillna(0).astype(int)
    scen_bars = hbars([(SCENARIOS[k], v / n_b, f"{v / n_b * 100:.0f} % · n={v} · {ci(v, n_b)}") for k, v in cnt.items()])
    lr = level_reactions(E)
    lvr = RX.summary(RX.table(mx, lv, basis, sp.ivb_minutes))
    finds = []
    lvr["Urteil"] = [("zu wenige Fälle" if n < MIN_TRADES else "hält häufiger als daneben" if z >= 2 else
                      "bricht häufiger als daneben" if z <= -2 else "kein Unterschied")
                     for n, z in zip(lvr["entschieden"], lvr["z"].fillna(0))]
    for _, r in lvr[lvr["Urteil"].str.contains("als daneben")].iterrows():
        finds.append(f"{r['Level']}: {r['Urteil']} (z = {r['z']:+.1f}, n = {r['entschieden']:.0f})".replace(".", ","))
    fazit = ("<ul class='tight'>" + "".join(f"<li>{esc(f)}</li>" for f in finds) + "</ul>") if finds else (
        f"<p>Noch nichts belastbar: Bei {n_b} Sessions verhält sich kein Level nachweisbar anders als Zufall. "
        "Das ist bei so wenigen Fällen zu erwarten – mit jeder eingetragenen Session wird die Aussage schärfer.</p>")
    sec["statistik"] = f"""
<h2>Statistik · {n_b} Sessions mit MMT-Werten</h2>
<p class='lead'>{rng}. Unter 30 Fällen sind alle Quoten grob – die 95-%-Bereiche zeigen, wie grob.</p>
<div class='grid2'><div class='card'><h3>Was ist schon belastbar?</h3>{fazit}
<p class='note'>Aufgeführt wird nur, was sich mit 95 % Sicherheit von Zufall unterscheidet (ab {MIN_TRADES} Fällen).</p></div>
<div class='card'><h3>Wie verlief die Session? (Szenario)</h3>{scen_bars}
<p class='note'>A keine PROT-Seite berührt · B Ausbruch mit Akzeptanz ({sc.accept_bars}×{sc.accept_tf_minutes}m-Close jenseits PROT), kein Rücklauf · C PROT gestochen, 15m-Close zurück in der IVB · D STD-2 erreicht · E beide PROT-Seiten · F Akzeptanz, danach Rücklauf · G Rest.</p></div></div>
<div class='card'><h3>Verhalten bei Berührung</h3>
{table(lr, {'Berührt n': '{:.0f}', 'Berührt %': '{:.0f}', 'Weiter zum nächsten %': '{:.0f}', 'Zurück in IVB %': '{:.0f}', 'Median Minute': '{:.0f}'})}
<p class='note'>„Weiter“ und „Zurück in IVB“ beziehen sich auf die Sessions, die das Level berührt haben. Median Minute ab Session-Open.</p></div>
<div class='card'><h3>Halten die Levels? (✓ / ✗ im Chart)</h3>
{table(lvr, {'entschieden': '{:.0f}', 'gehalten am Level': '{:.0f} %', 'gehalten daneben': '{:.0f} %', 'Unterschied': '{:+.0f} pp', 'z': '{:+.1f}'})}
<p class='note'>{RX_NOTE} Erst ab |z| ≥ 2 und {MIN_TRADES} Fällen ist ein Unterschied wahrscheinlich echt. Mit jeder eingetragenen MMT-Session wächst die Tabelle; zum Vergleich steht dieselbe Messung über die ganze Historie (eigene Formel) unter „Wahrscheinlichkeiten“.</p></div>"""

    # ------------------------------------------------------------------ Wahrscheinlichkeiten
    sec["wahrscheinlichkeiten"] = prob_html(mx, sess, lv0, ref, pool, basis, sp.ivb_minutes)

    # ------------------------------------------------------------------ Sessions
    sd = shown[::-1]
    sc_ = ev.loc[sd, "scenario"]
    srows = pd.DataFrame({"Datum": [day(x) for x in sd], "Szenario": sc_.map(SCENARIOS).values,
                          "Levels": lv.loc[sd, "level_src"].values, "IVB High": lv.loc[sd, "ivb_high"].values,
                          "IVB Low": lv.loc[sd, "ivb_low"].values, "Breite $": lv.loc[sd, "ivb_width"].values,
                          "PROT UP": lv.loc[sd, "prot_up"].values, "PROT DN": lv.loc[sd, "prot_dn"].values,
                          "EXT AVG UP": lv.loc[sd, "ext_avg_up"].values, "EXT AVG DN": lv.loc[sd, "ext_avg_dn"].values,
                          "Lage zum Vortag": lv.loc[sd, "pd_position"].values})
    skeys = [f"{x:%Y-%m-%d}" for x in sd]
    scs = sc_.tolist()
    n_f = len(sd) - n_b
    filt = "".join(f"<button data-v='{k}'>{esc(v)} ({scs.count(k)})</button>" for k, v in SCENARIOS.items() if k in scs)
    sec["sessions"] = f"""
<h2>Sessions im Chart ({len(sd)})</h2><p class='lead'>{n_b} mit MMT-Werten{f", {n_f} mit fortgeschriebenen MMT-Faktoren (zählen nicht zur Statistik)" if n_f else ""}. Zeile antippen → Session im Chart.</p>
<div class='grp seg wrapb' id='sfilt'><button data-v='' class='on'>alle</button>{filt}</div>
<div class='card'>{table(srows, {c: '{:,.0f}' for c in ['IVB High', 'IVB Low', 'Breite $', 'PROT UP', 'PROT DN', 'EXT AVG UP', 'EXT AVG DN']}, rowattr=lambda i: f"class='go' data-day='{skeys[i]}' data-sc='{scs[i]}'")}</div>"""

    # ------------------------------------------------------------------ Validierung
    cmp_ = compare(lv0, ref).dropna(subset=["Berechnet"])
    cmp_["Gruppe"] = np.where(cmp_["key"].str.startswith(("ivb", "pd")), "IVB / PD IVB",
                              np.where(cmp_["key"].str.startswith("prot"), "PROT", "EXT / STD"))
    agg = cmp_.groupby("Gruppe").apply(lambda g: pd.Series({"Werte": len(g), "Ø |Diff| $": g["Diff $"].abs().mean(),
                                                            "Ø |Diff| %": (g["Diff $"].abs() / g["MMT"] * 100).mean(),
                                                            "exakt (< 0,1 $)": (g["Diff $"].abs() < 0.1).mean() * 100}),
                                       include_groups=False).reset_index()
    ivbg = agg[agg["Gruppe"] == "IVB / PD IVB"]
    ivb_txt = ("" if ivbg.empty else
               f"IVB und Vortags-IVB stimmen mit MMT überein ({ivbg['Werte'].iloc[0]:.0f} Werte, "
               f"{ivbg['exakt (< 0,1 $)'].iloc[0]:.0f} % exakt). ")
    sec["validierung"] = f"""
<h2>Validierung</h2>
<div class='card'><h3>Levels: eigene Rechnung gegen MMT</h3>
<p class='note'>{ivb_txt}PROT und EXT/STD kalibriert MMT selbst – exakt nachbauen ließ sich das bisher nicht. Deshalb gilt: an Tagen mit MMT-Eintrag die MMT-Werte, in den {CARRY_DAYS} Tagen danach die fortgeschriebenen MMT-Faktoren × eigene IVB-Breite, sonst die eigene Formel. Mittlere Abweichung zu MMT in IVB-Breiten (kleiner ist besser):</p>
{carry_html(SC.carry_vs_formula(lv0, ref))}</div>
{selfcheck_html(path, ismmt, f_last, f_mmt, qcmp, lrw)}
{sim_html(T, path, lrw, ismmt)}
{live_check_html(PB.live_check(LS, len(pool) - 365))}
{night_html(NI, n_scaled, n_fa, n_fb)}"""

    tabs = [("chart", "Chart"), ("wahrscheinlichkeiten", "Wahrscheinlichkeiten"), ("statistik", "Statistik"), ("sessions", "Sessions"),
            ("validierung", "Validierung")]
    nav = "".join(f"<a href='#{k}' data-t='{k}'>{v}</a>" for k, v in tabs)
    body = "".join(f"<section id='s-{k}' class='tab'>{sec[k]}</section>" for k, _ in tabs)
    js = lambda x: json.dumps(x, separators=(",", ":")).replace("</", "<\\/")  # noqa: E731
    page = (TEMPLATE.replace("__NAV__", nav).replace("__BODY__", body)
            .replace("__META__", js(META)).replace("__POOL__", "null" if site else js(POOL))
            .replace("__STAND__", f"Daten bis {df['ts'].iloc[-1]:%d.%m.%Y} · {n_b} Sessions mit MMT-Werten"))
    lwc = (Path(__file__).parent / "vendor" / "lightweight-charts.standalone.production.js").read_text()
    page = page.replace("__LWC__", "<script src='vendor/lwc-5.3.0.js'></script>" if site else "<script>" + lwc + "</script>", 1)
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
        (out / "vendor").mkdir(exist_ok=True)
        if not (out / "vendor" / "lwc-5.3.0.js").exists():
            (out / "vendor" / "lwc-5.3.0.js").write_text(lwc)
        (out / "c1").mkdir(exist_ok=True)
        for k, v in m1.items():
            f = out / "c1" / f"{k}.json"
            txt = json.dumps(v, separators=(",", ":"))
            if not f.exists() or f.read_text() != txt:
                f.write_text(txt)
        for f in (out / "c1").glob("*.json"):
            if f.stem not in m1:
                f.unlink()
        # Kennung dieses Builds: offene Seiten vergleichen sie und laden nach einem Update selbst neu
        import hashlib
        build = hashlib.sha1(page.encode()).hexdigest()[:12]
        page = page.replace("__BUILD__", build, 1)
        (out / "version.json").write_text(json.dumps({"v": build}))
        out = out / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"geschrieben: {out} ({out.stat().st_size / 1e6:.1f} MB) · Pool {len(pool)} Sessions")


C_BRK, C_OPP = "#338ced", "#e76624"
LEVEL_COLORS = {"IVB-Rand": "#338ced", "Vortags-IVB": "#e76624", "PROT": "#00a888", "EXT AVG": "#d28e05", "STD-1": "#e24d8b"}


def _th(n: int) -> str:
    return f"{n:,}".replace(",", "\u202f")


def _pct(x) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x * 100:.0f} %"


def _dec(x, d=2) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def line_svg(xs, series: dict, xfmt, yfmt, xlab: str, ylab: str, ymax=None, vline=None) -> str:
    """Einfaches Liniendiagramm (eine y-Achse), Daten für den Hover-Tooltip im data-Attribut."""
    W, H, l, r, t, b = 640, 260, 46, 14, 12, 34
    xs = list(map(float, xs))
    ys_all = [v for ys, _ in series.values() for v in ys if v is not None and np.isfinite(v)]
    y1 = ymax if ymax is not None else max(ys_all + [0.01]) * 1.08
    x0, x1 = xs[0], xs[-1]
    X = lambda x: l + (x - x0) / (x1 - x0) * (W - l - r)  # noqa: E731
    Y = lambda y: t + (1 - y / y1) * (H - t - b)  # noqa: E731
    g = []
    for k in range(5):
        yv = y1 * k / 4
        g.append(f"<line x1='{l}' x2='{W - r}' y1='{Y(yv):.1f}' y2='{Y(yv):.1f}' class='gl'/>"
                 f"<text x='{l - 6}' y='{Y(yv) + 4:.1f}' class='ax' text-anchor='end'>{yfmt(yv)}</text>")
    ticks = xs[:: max(1, len(xs) // 8)]
    for xv in ticks:
        g.append(f"<text x='{X(xv):.1f}' y='{H - b + 16}' class='ax' text-anchor='middle'>{xfmt(xv)}</text>")
    if vline is not None:
        g.append(f"<line x1='{X(vline):.1f}' x2='{X(vline):.1f}' y1='{t}' y2='{H - b}' class='vl'/>")
    paths, legend, data = [], [], {"x": [xfmt(x) for x in xs], "s": []}
    for name, (ys, col) in series.items():
        pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(xs, ys) if y is not None and np.isfinite(y))
        paths.append(f"<polyline points='{pts}' fill='none' stroke='{col}' stroke-width='2' stroke-linejoin='round'/>")
        legend.append(f"<span><i style='background:{col}'></i>{esc(name)}</span>")
        data["s"].append({"n": name, "c": col, "y": [None if y is None or not np.isfinite(y) else yfmt(y) for y in ys]})
    js = esc(json.dumps(data, ensure_ascii=False))
    return (f"<div class='lc' data-json=\"{js}\" data-l='{l}' data-r='{r}' data-w='{W}'>"
            f"<div class='lg'>{''.join(legend)}</div>"
            f"<svg viewBox='0 0 {W} {H}' preserveAspectRatio='none'>{''.join(g)}{''.join(paths)}"
            f"<line class='cx' x1='0' x2='0' y1='{t}' y2='{H - b}' style='display:none'/>"
            f"<text x='{(l + W - r) / 2:.0f}' y='{H - 4}' class='ax' text-anchor='middle'>{esc(xlab)}</text></svg>"
            f"<div class='tip' hidden></div><p class='note'>{esc(ylab)}</p></div>")


def prob_html(mx, sess, lv0, ref, pool, basis, ivb) -> str:
    """Reiter „Wahrscheinlichkeiten“: Ablauf nach dem Verlassen der IVB, Reichweite, wo der Preis dreht."""
    sub = mx.rows(pool)
    hi, lo = lv0.loc[pool, "ivb_high"].to_numpy(float), lv0.loc[pool, "ivb_low"].to_numpy(float)
    p = PB.session_paths(sub, hi, lo, ivb)
    p = p[p["ok"].astype(bool)]
    e = p[p["side"].isin(["oben", "unten"])]
    last = pool[-365]
    periods = {"alle": (p, f"alle seit {pool[0]:%m/%Y}"), "jahr": (p[p.index >= last], "letzte 365 Sessions")}
    times = {"alle": ("jeder Zeitpunkt", lambda q: q),
             "frueh": ("in den ersten 5 Min. nach IVB-Ende", lambda q: q[q["m"] < ivb + 5]),
             "mitte": ("5–45 Min. nach IVB-Ende", lambda q: q[(q["m"] >= ivb + 5) & (q["m"] < ivb + 45)]),
             "spaet": ("später", lambda q: q[q["m"] >= ivb + 45])}
    wdays = {"alle": ("alle Tage", lambda q: q), "werk": ("Mo–Fr", lambda q: q[q.index.weekday < 5]),
             "we": ("Wochenende", lambda q: q[q.index.weekday >= 5])}
    PC = ["Rückkehr in die IVB", "Gegenseite der IVB erreicht", "1 Breite weiter", "Close jenseits Ausbruchsseite",
          "Close in der IVB", "Close jenseits Gegenseite"]
    RC = ["Gegenseite der IVB erreicht", "erneut raus auf der Ausbruchsseite", "Close jenseits Ausbruchsseite",
          "Close in der IVB", "Close jenseits Gegenseite"]

    def tab(df, first, firstfmt, cols):
        if df.empty:
            return "<p class='note'>Keine Fälle.</p>"
        short = {"Rückkehr in die IVB": "zurück in die IVB", "Gegenseite der IVB erreicht": "Gegenseite der IVB erreicht",
                 "1 Breite weiter": "noch 1 Breite weiter", "Close jenseits Ausbruchsseite": "Close jenseits Ausbruchs­seite",
                 "Close in der IVB": "Close in der IVB", "Close jenseits Gegenseite": "Close jenseits Gegen­seite",
                 "erneut raus auf der Ausbruchsseite": "wieder ≥ 0,25 Breiten raus, gleiche Seite"}
        head = "".join(f"<th>{esc(short.get(c, c))}</th>" for c in [first, "Sessions", *cols])
        rows = []
        for _, r in df.iterrows():
            few = r["n"] < 30
            cells = "".join(f"<td class='n'>{_pct(r[c])}</td>" for c in cols)
            rows.append(f"<tr{' class=few' if few else ''}><td>{firstfmt(r)}</td><td class='n'>{int(r['n'])}</td>{cells}</tr>")
        return f"<div class='scroll'><table class='ptab'><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"

    variants = []
    for pk, (pp, _) in periods.items():
        for tk, (_, f) in times.items():
          for wk, (_, g) in wdays.items():
            q = g(f(pp[pp["side"].isin(["oben", "unten"])]))
            a = tab(PB.after_depth(q), "schon so weit draußen",
                    lambda r: "gerade raus" if r["x"] == 0 else f"≥ {_dec(r['x'])} Breiten", PC)
            rr = tab(PB.after_return(q), "so weit war der Ausbruch",
                     lambda r: f"unter {_dec(r['b'])} Breiten" if r["a"] == 0 else
                     (f"ab {_dec(r['a'])} Breiten" if not np.isfinite(r["b"]) else f"{_dec(r['a'])}–{_dec(r['b'])} Breiten"), RC)
            variants.append(f"<div class='pv' data-p='{pk}' data-t='{tk}' data-w='{wk}'{'' if pk == tk == wk == 'alle' else ' hidden'}>"
                            f"<h3>Der Preis ist ausgebrochen und noch draußen – was passiert danach?</h3>{a}"
                            f"<h3>Der Preis ist zurück in der IVB – was passiert danach?</h3>{rr}</div>")
    seg = lambda gid, opts: (f"<div class='grp seg wrapb' id='{gid}'>" + "".join(  # noqa: E731
        f"<button data-v='{k}'{' class=on' if i == 0 else ''}>{esc(v)}</button>" for i, (k, v) in enumerate(opts)) + "</div>")
    tiles = [("verlässt die IVB", (p["side"] != "keiner").mean()),
             ("davon bis 15 Min. nach IVB-Ende", (e["m"] < ivb + 15).mean()),
             ("kommt danach in die IVB zurück", e["returned"].astype(bool).mean()),
             ("erreicht auch die Gegenseite", e["opp"].astype(bool).mean())]
    tiles_html = "<div class='tiles'>" + "".join(f"<div class='tile'><b>{_pct(v)}</b><span>{esc(k)}</span></div>" for k, v in tiles) + "</div>"

    # Reichweite
    rc = PB.reach_curve(e)
    curve = line_svg(rc["x"], {"auf der Ausbruchsseite": (rc["Ausbruchsseite"].tolist(), C_BRK),
                               "auf der Gegenseite": (rc["Gegenseite"].tolist(), C_OPP)},
                     lambda x: _dec(x, 1), lambda y: f"{y * 100:.0f} %", "mindestens so viele IVB-Breiten jenseits des Rands",
                     "Anteil der Sessions mit Ausbruch, in denen der Preis mindestens so weit lief (bis Session-Ende).", ymax=1.0)
    cond = PB.reach_conditional(e)
    ch = "".join(f"<th>{_dec(b, 1)}</th>" for b in cond.columns)
    cb = "".join("<tr><td>≥ " + _dec(a, 1) + "</td>" + "".join(f"<td class='n'>{_pct(v) if np.isfinite(v) else ''}</td>" for v in row) + "</tr>"
                 for a, row in cond.iterrows())
    cond_html = (f"<div class='scroll'><table><thead><tr><th>schon erreicht ↓ · auch erreicht →</th>{ch}</tr></thead><tbody>{cb}</tbody></table></div>")

    # Wo dreht der Preis?
    piv = PB.pivots(sub, hi, lo, ivb)
    L0 = lv0.loc[pool]
    groups = {"IVB-Rand": [("ivb_high", True), ("ivb_low", False)], "Vortags-IVB": [("pd_ivb_high", True), ("pd_ivb_low", False)],
              "PROT": [("prot_up", True), ("prot_dn", False)], "EXT AVG": [("ext_avg_up", True), ("ext_avg_dn", False)],
              "STD-1": [("std1_up", True), ("std1_dn", False)]}
    curves, rows = {}, []
    for gname, keys in groups.items():
        t = None
        for k, up in keys:
            tt = PB.turn_near_level(piv, sub, hi, lo, L0[k].to_numpy(float), up, ivb)
            t = tt if t is None else t.assign(erreicht=t["erreicht"] + tt["erreicht"], gedreht=t["gedreht"] + tt["gedreht"])
        t = t.assign(Umkehrquote=t["gedreht"] / t["erreicht"].where(t["erreicht"] > 0))
        curves[gname] = (t["Umkehrquote"].tolist(), LEVEL_COLORS[gname])
        s_ = PB.at_vs_beside(t)
        z = s_["z"]
        rows.append({"Level": gname, "Fälle am Level": s_["n"], "dreht am Level": s_["am Level"] * 100, "dreht daneben": s_["daneben"] * 100,
                     "Unterschied": (s_["am Level"] - s_["daneben"]) * 100, "z": z,
                     "Urteil": "dreht häufiger als daneben" if z >= 2 else "dreht seltener als daneben" if z <= -2 else "kein Unterschied"})
    xs = t["x"].tolist()
    turn_chart = line_svg(xs, curves, lambda x: ("+" if x > 0 else "") + _dec(x, 1), lambda y: f"{y * 100:.0f} %",
                          "Abstand zum Level in IVB-Breiten (negativ = davor, positiv = dahinter)",
                          "Anteil der Sessions, die in diesem Abstand einen Wendepunkt hatten – unter allen, die dort waren.",
                          ymax=0.6, vline=0.0)
    tv = pd.DataFrame(rows)
    turn_tab = table(tv, {"Fälle am Level": "{:,.0f}", "dreht am Level": "{:.0f} %", "dreht daneben": "{:.0f} %",
                          "Unterschied": "{:+.1f} pp", "z": "{:+.1f}"})
    any_sig = (tv["z"].abs() >= 2).any()
    piv_n = sum(len(x) for x in piv)
    hold = RX.summary(RX.table(mx, lv0, pool, ivb))
    hold_tab = table(hold, {"entschieden": "{:,.0f}", "gehalten am Level": "{:.0f} %", "gehalten daneben": "{:.0f} %",
                            "Unterschied": "{:+.1f} pp", "z": "{:+.1f}"})

    return f"""
<h2>Wahrscheinlichkeiten · {_th(len(p))} Sessions</h2>
<p class='lead'>Alles in IVB-Breiten und nur aus IVB und Kursverlauf – die IVB stimmt mit MMT exakt überein, deshalb zählt hier die ganze Historie ({periods['alle'][1]}). Zeilen mit weniger als 30 Sessions sind blass.</p>
{tiles_html}
<div class='card'><h2 class='h2c'>1 · Was passiert, wenn der Preis die IVB verlässt?</h2>
<div class='filt'><span class='mut'>Zeitraum</span>{seg('pz', [(k, v[1]) for k, v in periods.items()])}</div>
<div class='filt'><span class='mut'>Erster Ausbruch</span>{seg('pt', [(k, v[0]) for k, v in times.items()])}</div>
<div class='filt'><span class='mut'>Tage</span>{seg('pw', [(k, v[0]) for k, v in wdays.items()])}</div>
{''.join(variants)}
<p class='note'>„Rückkehr“ = eine 1m-Kerze schließt wieder in der IVB. „Breiten“ = Abstand jenseits des Ausbruchsrands in IVB-Breiten. „1 Breite weiter“ = der Preis läuft vom erreichten Stand noch mindestens eine Breite weiter. Close = Schlusskurs der Session (16:00 New York). Am Wochenende ist die IVB etwa halb so breit – in Breiten gerechnet laufen Wochenend-Sessions deshalb oft weiter.</p></div>
<div class='card'><h2 class='h2c'>2 · Wie weit läuft der Preis?</h2>{curve}
<h3>Wenn eine Stufe erreicht ist – wie oft folgt die nächste?</h3>{cond_html}
<p class='note'>Ausbruchsseite, alle Sessions mit Ausbruch. Beispiel: Zeile „≥ 1,0“, Spalte „2,0“ = Anteil der Sessions, die nach 1 Breite auch 2 Breiten erreichten.</p></div>
<div class='card'><h2 class='h2c'>3 · Wo dreht der Preis?</h2>
<p class='note'>Wendepunkt = Hoch oder Tief nach IVB-Ende, nach dem der Preis mindestens {_dec(PB.PIVOT_REV, 1)} IVB-Breiten und {_dec(PB.PIVOT_PCT, 1)} % zurücklief ({_th(piv_n)} Wendepunkte). Reagiert der Preis an einem Level, hat die Linie bei 0 eine Spitze.</p>
{turn_chart}{turn_tab}
<p class='note'>{"Mindestens ein Level hebt sich ab (|z| ≥ 2)." if any_sig else "Kein Level hebt sich ab: Der Preis dreht an IVB-Rand, Vortags-IVB, PROT, EXT AVG und STD-1 nicht häufiger als 0,25–0,65 Breiten daneben."} IVB und Vortags-IVB sind exakt; PROT, EXT AVG und STD-1 sind hier mit der eigenen Formel gerechnet (für die ganze Historie gibt es keine MMT-Werte) – an den MMT-Tagen allein steht der Vergleich unter „Statistik“.</p>
<h3>Hält das Level? (dieselbe Messung wie ✓ / ✗ im Chart)</h3>{hold_tab}
<p class='note'>{RX_NOTE} PROT, EXT AVG und STD hier mit der eigenen Formel; mit MMT-Werten unter „Statistik“.</p></div>"""


def carry_html(cf: pd.DataFrame) -> str:
    """Tabelle: eigene Formel vs. Fortschreibung der letzten MMT-Faktoren, Fehler in IVB-Breiten."""
    if cf.empty:
        return "<p class='note'>Noch keine MMT-Werte eingetragen.</p>"
    names = {"prot": "PROT", "avg": "EXT AVG", "std": "STD-Abstand"}
    rows = []
    for k in ("prot", "avg", "std"):
        g = cf[cf["faktor"] == k]
        h = g.dropna(subset=["fort"])
        rows.append({"Faktor": names[k], "eigene Formel": g["formel"].mean(), "Fortschreibung": h["fort"].mean(),
                     "Tage": len(g), "davon mit Vortag": len(h)})
    t = table(pd.DataFrame(rows), {"eigene Formel": "{:.3f}", "Fortschreibung": "{:.3f}", "Tage": "{:.0f}",
                                   "davon mit Vortag": "{:.0f}"})
    return t


MIN_TRADES = 10
_REV = f"{RX.REV:g}".replace(".", ",")
RX_NOTE = (f"✓ gehalten = nach der ersten Berührung läuft der Preis {_REV} IVB-Breiten vom Level zurück, bevor er {_REV} Breiten "
           f"jenseits war; ✗ gebrochen = umgekehrt (beides in derselben Minute = gebrochen); was bis Session-Ende offen bleibt, "
           "zählt nicht. „Daneben“ = dieselbe Messung an Level ± 0,25 / 0,5 Breiten in denselben Sessions – bei reinem Zufall "
           "hält ein Level etwa gleich oft wie die Stellen daneben.")


def sim_html(T: dict, path: list, lr: np.ndarray, ismmt: list) -> str:
    """Vergleichssessions: die jüngsten gegen die mit der ähnlichsten IVB-Breite – geprüft auf dem letzten Jahr."""
    n = len(path)
    tage = list(range(max(SC.SIM_WIN, n - 365), n))
    rows = []
    for lab, x in ((f"die letzten {SC.QUOTE_N}", None), (f"{SC.QUOTE_N} mit ähnlichster IVB-Breite (aus {SC.SIM_WIN}) · verwendet", lr)):
        f = SC.level_forecasts(T, path, ismmt, "last", x, tage)
        fc = SC.fan_coverage(path, tage, lr=x)
        rows.append({"Vergleichssessions": lab, "Brier Quoten": SC.brier(f)[0], "Korridor dunkel (Soll 50 %)": fc["dunkel"],
                     "hell (Soll 80 %)": fc["hell"], "Pinball Korridor": fc["pinball"]})
    t = table(pd.DataFrame(rows), {"Brier Quoten": "{:.4f}", "Korridor dunkel (Soll 50 %)": "{:.0f} %", "hell (Soll 80 %)": "{:.0f} %",
                                   "Pinball Korridor": "{:.3f}"})
    return f"""<div class='card'><h3>Vergleichssessions: ähnliche IVB-Breite</h3>
<p class='note'>Eine schmale IVB (gemessen am Median der {SC.WIDTH_N} Sessions davor) läuft in Breiten gerechnet deutlich weiter als eine breite. Deshalb kommen Quoten und Korridor aus den {SC.QUOTE_N} Sessions mit der ähnlichsten relativen Breite unter den letzten {SC.SIM_WIN}. Geprüft auf den letzten {len(tage)} Sessions, alle Levels, ohne Blick in die Zukunft (kleiner ist besser):</p>{t}</div>"""


def selfcheck_html(path, ismmt, f_last, f_mmt, qcmp, lr) -> str:
    """Abschnitt „Selbstkontrolle": wie gut Korridor und Level-Quoten bisher getroffen haben."""
    n = len(path)
    mm = [i for i, f in enumerate(ismmt) if f]
    rows = []
    for lab, test in ((f"letzte 20 Sessions", list(range(n - 20, n))), ("letzte 60 Sessions", list(range(n - 60, n))),
                      ("letzte 250 Sessions", list(range(n - 250, n))), (f"MMT-Sessions ({len(mm)})", mm)):
        r = SC.fan_coverage(path, test, lr=lr)
        rows.append({"geprüft an": lab, "im dunklen Band (Soll 50 %)": r["dunkel"], "im hellen Band (Soll 80 %)": r["hell"],
                     "Prüfpunkte": r["n"]})
    fan = table(pd.DataFrame(rows), {"im dunklen Band (Soll 50 %)": "{:.0f} %", "im hellen Band (Soll 80 %)": "{:.0f} %",
                                     "Prüfpunkte": "{:,.0f}"})
    names = {"last": f"{SC.QUOTE_N} Sessions mit ähnlicher IVB-Breite", "mmt": f"nur MMT-Sessions ({len(mm)})"}
    f = f_last if qcmp["best"] == "last" else f_mmt
    if f.empty:
        lev = "<p class='note'>Noch zu wenige MMT-Sessions für eine Prüfung.</p>"
    else:
        b, b0 = SC.brier(f)
        cmp_ = pd.DataFrame([{"Quelle der Quoten": names[k] + (" · Standard" if k == qcmp["best"] else ""),
                              "Brier-Score": qcmp[k]} for k in ("last", "mmt")])
        lev = (table(SC.level_table(f), {"Quoten": "{:,.0f}", "angezeigt": "{:.0f} %", "eingetreten": "{:.0f} %"})
               + f"<p class='note'>Standard-Quelle „{names[qcmp['best']]}“: {len(f):,} Quoten an {f['tag'].nunique()} MMT-Sessions".replace(",", " ")
               + f" · Brier-Score {b:.3f} (eine pauschale Quote ohne Level-Wissen hätte {b0:.3f} – kleiner ist besser)".replace(".", ",")
               + ". Gut ist es, wenn „angezeigt“ und „eingetreten“ in jeder Zeile nah beieinander liegen.</p>"
               + f"<h3>Welche Quelle trifft besser?</h3>{table(cmp_, {'Brier-Score': '{:.4f}'})}"
               + f"<p class='note'>Beide Quellen auf denselben {qcmp['n']:,} Quoten verglichen.".replace(",", " ")
               + f" Standard auf der Seite wird automatisch die bessere – „nur MMT“ frühestens ab {SC.MMT_MIN} MMT-Sessions."
               " Umschalten geht im Chart unter „Einstellungen“.</p>")
    return f"""
<h2>Selbstkontrolle der Prognosen</h2><p class='lead'>Jede Nacht neu gerechnet, ohne Blick in die Zukunft – genau so, wie die Seite es an jedem Tag gezeigt hätte (Uhrzeiten 16:00, 16:30, 17:30, 18:30, 19:30, 20:30).</p>
<div class='card'><h3>Grauer Korridor</h3><p class='note'>Aus den {SC.FAN_N} Sessions mit der ähnlichsten IVB-Breite unter den letzten {SC.SIM_WIN} vor dem jeweiligen Tag (alle Tage – der Korridor braucht keine MMT-Werte). Wie oft lag der tatsächliche Verlauf im Band?</p>{fan}</div>
<div class='card'><h3>Quoten in „Nächste Levels“</h3><p class='note'>Geprüft an den MMT-Sessions. Zeigt die Seite z. B. 30–50 %, sollte das Level in etwa 40 % dieser Fälle auch erreicht worden sein.</p>{lev}</div>"""


def verdict(a, b):
    """Brier-Vergleich in Worten; Unterschiede unter 0,001 gelten als gleich."""
    return np.where((a - b).abs() < 0.001, "gleich", np.where(a < b, "ja", "nein"))


def live_check_html(lc: pd.DataFrame) -> str:
    lc = lc.assign(**{"eingetreten": lc["eingetreten"] * 100,
                      "besser als pauschal": verdict(lc["Brier live"], lc["Brier pauschal"])})
    return f"""<div class='card'><h3>Quoten zur aktuellen Lage (Chart, „Was passiert jetzt?“)</h3>
<p class='note'>Gelernt auf allen Sessions bis vor einem Jahr, geprüft auf den letzten 365 Sessions (jeder 30-min-Stand). „Pauschal“ = dieselbe Quote nur nach Tageszeit, ohne die aktuelle Lage. Kleiner Brier-Score ist besser.</p>
{table(lc, {"Stände": "{:,.0f}", "eingetreten": "{:.0f} %", "Brier live": "{:.3f}", "Brier pauschal": "{:.3f}"})}</div>"""


def night_html(NI: pd.DataFrame, scaled: bool, fa: dict, fb: dict) -> str:
    cols = ("dunkles Band (Soll 50 %)", "helles Band (Soll 80 %)", "Ø Breite bei Eröffnung", "Pinball")
    rows = [{"Rechnung": lab + (" · verwendet" if use else ""), cols[0]: f["dunkel"], cols[1]: f["hell"],
             cols[2]: f["breite"], cols[3]: f["pinball"]}
            for lab, f, use in (("angepasst an die letzten Nächte", fa, scaled), ("ohne Anpassung", fb, not scaled))]
    fan = table(pd.DataFrame(rows), {cols[0]: "{:.0f} %", cols[1]: "{:.0f} %", cols[2]: "{:.2f} %", cols[3]: "{:.1f}"})
    tc = ON.touch_check(NI, scaled)
    tc["besser als pauschal"] = verdict(tc["Brier Quote"], tc["Brier pauschal"])
    wc = ON.width_check(NI, scaled)
    return f"""<div class='card'><h3>Nacht bis zur nächsten Session</h3>
<p class='note'>Geprüft auf den letzten {ON.TEST_N} Nächten, jeweils nur mit den {ON.NIGHT_N} Nächten davor vor gleicher Session-Art (Werktag bzw. Wochenende – am Wochenende ist die IVB etwa halb so breit). Nachts wird in Prozent vom Preis gerechnet, nicht in IVB-Breiten (die Nachtspanne streut in IVB-Breiten deutlich stärker). Verwendet wird automatisch die Rechnung mit dem kleineren Pinball-Verlust.</p>
{fan}
<h3>Vortags-IVB in der nächsten Session berührt?</h3>
{table(tc, {"Quoten": "{:,.0f}", "Brier Quote": "{:.3f}", "Brier pauschal": "{:.3f}"})}
<p class='note'>„Pauschal“ = wie oft die Vortags-IVB in den {ON.NIGHT_N} Nächten davor berührt wurde, ohne den aktuellen Preis. Je näher die Eröffnung, desto mehr sagt der aktuelle Preis.</p>
<p class='note'>Breite der nächsten IVB: in {wc["Treffer"]:.0f} % der Nächte lag sie in der angezeigten 50-%-Spanne (Soll 50 %, {wc["n"]} Nächte; vor Werktagen {wc["Werktag"]:.0f} %, vor Wochenenden {wc["Wochenende"]:.0f} %).</p></div>"""


CHART_HTML = """
<div id='dstn' class='dstn' hidden></div>
<div class='hl'><h2 id='h1'></h2><h2 id='h2' class='h2'></h2><p id='h3' class='h3'></p></div>
<div class='main'>
 <aside class='side'>
  <div class='sideh'><b id='sidet'>Nächste Levels</b><button id='allbtn' class='lnk'>alle Levels</button></div>
  <div id='list'></div>
  <div id='detail' class='detail'></div>
  <div id='lage' class='lage'></div>
  <div class='sidef'><span id='nfan'></span><button id='setbtn' class='lnk'>Einstellungen</button></div>
  <div id='settings' class='settings' hidden>
   <div class='lab'>Vergleichen mit</div>
   <div class='grp seg' id='basis'><button data-v='last'>ähnliche Breite</button><button data-v='mmt'>MMT-Sessions</button><button data-v='hist'>ganze Historie</button></div>
   <label class='chk' id='kwrap'>die ähnlichsten <input type='range' id='o_k' min='20' max='300' step='10' value='60'> <b id='kv'>60</b></label>
   <label class='chk'><input type='checkbox' id='o_status'> nur Sessions mit gleichem Status</label>
   <label class='chk'><input type='checkbox' id='o_ghost' checked> Rest der Session blass zeigen</label>
  </div>
  <details id='mmtbox' class='mmt'></details>
 </aside>
 <div class='chartbox'>
  <div class='chead'>
   <span id='sess' class='sess'></span><button id='golive' class='golive' hidden>● Zurück zu Live</button>
   <span class='grp seg' id='tf'><button data-v='1'>1m</button><button data-v='5'>5m</button><button data-v='15'>15m</button><button data-v='60'>1h</button></span><span class='grp'><button id='zo' aria-label='herauszoomen'>−</button><button id='zi' aria-label='hineinzoomen'>+</button><button id='zr' aria-label='ganze Session'>⤢</button></span>
   <span class='left'><span class='prog'><i id='progi'></i></span><span id='left'></span></span>
  </div>
  <div class='cvw'><div id='cv'></div><div id='ohlc'></div><div id='fleg' class='fleg' hidden><span><i class='sw s1'></i>Hälfte war hier</span><span><i class='sw s2'></i>die meisten</span></div></div>
  <div class='scrub'><button id='play' aria-label='Abspielen'>▶</button><button id='mm' aria-label='5 Minuten zurück'>−5 min</button>
   <input type='range' id='m' min='15' max='390' step='1' value='120' aria-label='Uhrzeit'><button id='mp' aria-label='5 Minuten vor'>+5 min</button><b id='mt'></b></div>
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
details.more{margin-top:10px}table.wrap td{white-space:normal;vertical-align:top}details.more>summary{cursor:pointer;color:var(--mut);font-size:13px}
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
.dstn{border:1px solid #F0B90B;background:rgba(240,185,11,.08);border-radius:10px;padding:10px 14px;margin:0 0 12px;font-size:14px;line-height:1.4}
.hl{margin:4px 0 14px}.hl h2{margin:0;font-size:clamp(22px,2.6vw,32px);line-height:1.15;text-wrap:balance}.hl .h2{color:#A6ADB8}.h3{color:var(--mut);margin:8px 0 0;font-size:15px}
.grp{display:flex;align-items:center;gap:4px}.sess{font-weight:600;color:#C9CED6}.sess em{font-style:normal;color:var(--mut);font-weight:400}.scrub[hidden]{display:none}.golive{min-height:34px;padding:0 12px;background:#FF7A3D;color:#111;border:0;border-radius:8px;font-weight:700}
button,select{background:var(--card2);color:var(--ink);border:1px solid var(--line);border-radius:8px;min-height:38px;padding:0 12px;font:inherit;cursor:pointer}
select{max-width:min(380px,62vw)}
.lnk{background:none;border:0;color:#9fb4c8;padding:0 4px;min-height:32px;text-decoration:underline;text-underline-offset:3px}
.seg button.on{background:#2a2f38;border-color:#8a93a2}
.chk{display:flex;align-items:center;gap:8px;color:#C9CED6;font-size:14px;min-height:36px}
.chk input[type=checkbox]{width:18px;height:18px;accent-color:#FF7A3D}.chk input[type=range]{flex:1;accent-color:#FF7A3D}
.main{display:grid;grid-template-columns:minmax(0,360px) minmax(0,1fr);gap:14px}
@media(max-width:1100px){.main{grid-template-columns:minmax(0,1fr)}.chartbox{order:-1}}
.side{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;display:flex;flex-direction:column;gap:8px}
.wrapb{flex-wrap:wrap;margin:0 0 10px}.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:0 0 14px}.tile{background:var(--card,#151922);border:1px solid #262A33;border-radius:12px;padding:12px 14px}.tile b{display:block;font-size:26px;font-weight:700;color:#E6E9EE}.tile span{color:var(--mut);font-size:13px}@media(max-width:700px){.tiles{grid-template-columns:repeat(2,1fr)}}.filt{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:0 0 6px}.filt .mut{font-size:13px;min-width:110px}.h2c{font-size:19px;margin:0 0 12px}.ptab th{white-space:normal;vertical-align:bottom;min-width:64px;max-width:120px}tr.few td{opacity:.45}.lc{position:relative;margin:6px 0 10px}.lc svg{width:100%;height:280px;display:block}.lc .gl{stroke:#232833;stroke-width:1}.lc .ax{fill:#8A93A2;font-size:11px}.lc .vl{stroke:#596070;stroke-dasharray:3 4}.lc .cx{stroke:#8A93A2;stroke-width:1}.lc .lg{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:#C9CED6;margin:0 0 4px}.lc .lg i{display:inline-block;width:14px;height:2px;margin:0 6px 4px 0;vertical-align:middle}.lc .tip{position:absolute;top:28px;pointer-events:none;background:#1d222c;border:1px solid #303644;border-radius:8px;padding:6px 9px;font-size:12.5px;color:#C9CED6;white-space:nowrap;z-index:3}.lc .tip b{color:#fff}.lc .tip i{display:inline-block;width:10px;height:2px;margin:0 6px 3px 0;vertical-align:middle}.heat td,.heat th{text-align:right;padding:5px 8px}.heat td span{padding:2px 4px;border-radius:4px}.bil{margin:6px 0 4px}#list .lab{color:var(--mut);font-size:13px;margin:12px 0 2px}#list p.mut{font-size:13px;margin:4px 0}.bil .kv{display:flex;justify-content:space-between;padding:3px 0}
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
.lage{border-top:1px solid var(--line);margin-top:10px;padding-top:4px}.lage:empty,.detail:empty{display:none}.lage .lab{color:var(--mut);font-size:13px;margin:10px 0 2px}.lage p.mut{font-size:13px;margin:4px 0}#list .kv{margin:3px 0}#list .kv b{font-size:14px}.lage .mini div,.bil~.mini div{grid-template-columns:minmax(0,1fr) 70px 42px}
.detail{border-top:1px solid var(--line);padding-top:12px;font-size:15px;color:#D5D9DF}.detail p{margin:8px 0}
.kv{display:flex;justify-content:space-between;align-items:baseline;margin:4px 0 10px}.kv b{font-size:17px}
.sidef{margin-top:auto;border-top:1px solid var(--line);padding-top:10px;display:flex;justify-content:space-between;align-items:center;color:var(--mut);font-size:13.5px}
.settings[hidden]{display:none}.settings{display:flex;flex-direction:column;gap:2px;padding:4px 0}.settings .lab{color:var(--mut);font-size:13px;margin-top:4px}
.chartbox{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 14px;display:flex;flex-direction:column}
.chead{display:flex;flex-wrap:wrap;align-items:center;gap:8px 18px;padding-bottom:6px}
.rk{font-size:12px;color:var(--mut);margin-left:6px;white-space:nowrap}.rk.ok{color:#26A69A}.rk.no{color:#EF5350}
.fleg{position:absolute;left:52px;bottom:34px;display:flex;gap:12px;font-size:12px;color:#C9CED6;pointer-events:none;z-index:3;background:rgba(21,25,34,.75);padding:2px 7px;border-radius:5px}.fleg[hidden]{display:none}.sw{display:inline-block;width:16px;height:11px;border-radius:2px;margin-right:7px;vertical-align:-1px}
.s1{background:rgba(255,255,255,.2)}.s2{background:rgba(255,255,255,.08);box-shadow:inset 0 0 0 1px rgba(255,255,255,.22)}
.left{margin-left:auto;display:flex;align-items:center;gap:10px;color:#C9CED6;font-size:14px;white-space:nowrap}
.chead .seg button,.chead .grp button{min-height:34px;padding:0 10px}.seg button.on{background:#2a2f38;border-color:#8a93a2}
.prog{width:120px;height:4px;background:#2a2f38;border-radius:2px;overflow:hidden}.prog i{display:block;height:100%;background:#C9CED6}
.cvw{position:relative}#cv{width:100%;height:clamp(380px,calc(100vh - 230px),720px)}#ohlc{position:absolute;left:8px;top:6px;font-size:12px;white-space:nowrap;color:#C9CED6;pointer-events:none;z-index:3;background:rgba(21,25,34,.75);padding:1px 6px;border-radius:5px}#ohlc span{color:#7d8591}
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
__LWC__<script>
"use strict";
const META=__META__,INLINE=__POOL__;
const D={days:[],mmt:[],scen:[],W:[],T:{},R:{},P:[],charts:META.charts,style:META.style,scenarios:META.scenarios};
const TABS=['chart','wahrscheinlichkeiten','statistik','sessions','validierung'];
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
// relative IVB-Breite (log, Breite / Median der wn Sessions davor) und Auswahl der ähnlichsten Sessions – wie ivb.selfcheck
function lrw(i){const n=META.wn;if(i<n)return 0;const a=D.W.slice(i-n,i).sort((x,y)=>x-y),h=n>>1,m=n%2?a[h]:(a[h-1]+a[h])/2;return D.W[i]>0&&m>0?Math.log(D.W[i]/m):0}
function near(cand,i,k){const r=lrw(i);return cand.map(x=>[x,Math.abs(lrw(x)-r)]).sort((a,b)=>a[1]-b[1]).slice(0,k).map(x=>x[0])}
function widthWord(i){const r=Math.exp(lrw(i));return i<META.wn?'':(r<0.8?'schmal':r>1.25?'breit':'normal')+' ('+fmt(r,1)+'× üblich)'}
function rxText(ch,k,M){const r=ch.rx&&ch.rx[k];if(!r||r[0]>=M)return'';const known=r[1]!==0&&r[2]>=0&&r[2]<M;
 return known?(r[1]>0?`<span class='rk ok'>✓ gehalten</span>`:`<span class='rk no'>✗ gebrochen</span>`):`<span class='rk'>offen</span>`}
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

const S={tf:5,view:null,form:null,all:false,day:null,M:120,basis:META.qbasis||'last',status:false,stTouched:false,K:60,ghost:true,sel:null,pinned:false,hover:null};
let C={};

function compute(){
 const d=S.day,ch=D.charts[d],di=IDX[d],M=S.M,k0=Math.floor(M/5)-1,lv=ch.lv,w=lv.ivb_high-lv.ivb_low;
 const m1b=ch.m1&&ch.m1.slice(0,M).filter(Boolean).pop(),bar=ch.c[k0]||ch.c.slice(0,k0+1).filter(Boolean).pop();const price=m1b?m1b[3]:bar[3];
 const me=status(di,M),mePos=(price-lv.ivb_mid)/w*100;
 let an=[];const same=i=>{if(!S.status)return true;const s=status(i,M);return s[0]===me[0]&&s[1]===me[1]&&s[2]===me[2]};
 const recent=k=>{const q=[];for(let i=di-1;i>=0&&q.length<k;i--)if(D.P[i][k0]!=null)q.push(i);return q};
 if(S.basis==='last')an=near(recent(META.sim_win),di,META.q_n).filter(same); // wie ivb.selfcheck: ähnlichste IVB-Breite unter den letzten sim_win
 else{for(let i=N-1;i>=0;i--){if(D.days[i]>=d)continue;if(S.basis==='mmt'&&!D.mmt[i])continue;
  if(D.P[i][k0]==null)continue;an.push(i)}
  if(S.basis==='mmt'&&an.length>META.q_n)an=near(an,di,META.q_n);an=an.filter(same)}
 const before=an.length;
 if(S.basis==='hist'&&an.length>S.K){an.sort((a,b)=>Math.abs(D.P[a][k0]-mePos)-Math.abs(D.P[b][k0]-mePos));an=an.slice(0,S.K)}
 // Korridor: die FAN_N Sessions mit der ähnlichsten IVB-Breite unter den letzten sim_win (alle Tage) – geprüft in „Validierung"
 const fs=near(recent(META.sim_win),di,META.fan_n);
 let fan=null;
 if(fs.length>=3&&k0<77){fan=[[k0,price,price,price,price,price]];for(let j=k0+1;j<78;j++){const v=[];for(const i of fs){const a=D.P[i][j],b=D.P[i][k0];if(a!=null&&b!=null)v.push((a-b)/100*w)}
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
 C={d,ch,di,M,k0,lv,w,price,me,an,before,fan,fs,L,sc};
 if(!S.sel||!L[S.sel]||(!S.pinned&&(L[S.sel].hit||isNaN(L[S.sel].p)))){
  let best=null;for(const r of Object.values(L)){if(r.hit||isNaN(r.p)||r.k==='ivb_mid')continue;if(!best||Math.abs(r.dist)<Math.abs(best.dist))best=r}
  S.sel=best?best.k:'ivb_mid'}
}

// Was passiert jetzt? – Quote zur aktuellen Lage (wie ivb.probability.live_states, ganze Historie)
const TE=[15,60,150,270,390],BK=[.25,.5,1,2];
const bucket=x=>{let j=0;while(j<BK.length&&x>=BK[j])j++;return j};
function lage(ch,M,d){const m1=ch.m1,I=LV.ivb,hi=ch.lv.ivb_high,lo=ch.lv.ivb_low,w=hi-lo;if(!m1){loadM1(d);return null}if(!(w>0)||M<=I||M>=390)return null;
 let t=0;while(t<TE.length-2&&M>=TE[t+1])t++;
 let b=-1,up=true;for(let m=I;m<M;m++){const x=m1[m];if(!x)continue;const u=x[1]>hi,d=x[2]<lo;if(u||d){b=m;up=u&&d?(x[1]-hi)>=(lo-x[2]):u;break}}
 let st='vor',dep=0,r=-1,om=-1;
 if(b>=0){for(let m=b;m<M;m++){const x=m1[m];if(!x)continue;const be=(up?x[1]-hi:lo-x[2])/w,op=(up?lo-x[2]:x[1]-hi)/w;
   if(r<0){dep=Math.max(dep,be);if(x[3]<=hi&&x[3]>=lo)r=m}if(om<0&&op>0)om=m}
  st=om>=0?'beide':r>=0?'zurück':'raus'}
 const db=st==='raus'||st==='zurück'?bucket(dep):-1;
 let v=META.lt[`${st}|${db}|${t}`],all=false;if(!v||v[0]<30){v=META.lt[`${st}|${db}|*`];all=true}
 return{st,d:db,t,up,dep,b,r,v:v&&v[0]>=30?v:null,all,hi,lo,w}}
function lageHTML(L,o){if(!L)return'';const v=L.v,up=L.up,e=up?'IVB-High':'IVB-Low',g=up?'IVB-Low':'IVB-High';
 const row=(lab,p)=>p==null?'':`<div><span>${lab}</span><i style='width:${Math.round(p*100)}%'></i><em>${pct(p)}</em></div>`;
 let h=`<div class='lab'>Was passiert jetzt? (bis Session-Ende)</div>`;
 const head=L.st==='vor'?'Noch kein Ausbruch aus der IVB.':L.st==='raus'?`Ausgebrochen ${up?'nach oben':'nach unten'} (${clock(o,L.b)}), bisher ${fmt(L.dep,2)} Breiten jenseits ${e}, noch nicht zurück.`:
  L.st==='zurück'?`Nach dem Ausbruch ${up?'nach oben':'nach unten'} (${L.dep<.05?'nur knapp':'bis '+fmt(L.dep,2)+' Breiten'}) zurück in der IVB (${clock(o,L.r)}), ${g} noch nicht berührt.`:'Beide Seiten der IVB wurden schon berührt.';
 h+=`<p class='mut'>${head}</p>`;
 if(!v)return h+`<p class='mut'>Zu wenige Vergleichsfälle.</p>`;
 const [n,out,ret,opp,more,A,I,G]=v;
 const cl=L.st==='vor'?[A,I,G]:up?[A,I,G]:[G,I,A];
 h+=`<div class='mini'>`+(L.st==='vor'?row('Ausbruch noch heute',out):'')+row('zurück in die IVB',ret)+row(`${g} noch erreicht`,opp)+
  (more==null?'':row(`noch 1 Breite weiter (${fmt(up?L.hi+(L.dep+1)*L.w:L.lo-(L.dep+1)*L.w)})`,more))+
  row('Close über der IVB',cl[0])+row('Close in der IVB',cl[1])+row('Close unter der IVB',cl[2])+`</div>`;
 const tz=['bis 1 h nach Start','1–2,5 h','2,5–4,5 h','ab 4,5 h'][L.t];
 return h+`<p class='mut'>Aus ${fmt(n)} Sessions seit ${META.lt_from} in gleicher Lage${L.all?' (alle Tageszeiten – zu dieser Uhrzeit zu wenige)':' und ähnlicher Uhrzeit ('+tz+')'}. Geprüft unter „Validierung“.</p>`}
// Nacht bis zur nächsten Session (wie ivb.overnight): Korridor, Eröffnung, nächste IVB, Vortags-IVB
function night(c){const NT=META.night;if(!NT||nextOpen(c.d)-c.ch.o!==1440*6e4)return null;const t=lastBarT(),p=tailPrice();if(!t||p==null)return null;
 const mNow=(t-c.ch.o)/6e4+1,end=390+NT.steps*NT.step;if(mNow>=end)return null;
 const k=Math.max(0,Math.min(NT.steps-1,Math.floor((mNow-390)/NT.step)));
 const wd=new Date(Date.parse(c.d+'T00:00:00Z')+864e5).getUTCDay(),we=+(wd===0||wd===6); // Vergleichsnächte vor gleicher Session-Art (Werktag/Wochenende)
 const idx=[],rs=[];for(let i=NT.d.length-1;i>=0;i--)if(NT.d[i]<c.d){if(idx.length<NT.n&&NT.we[i]===we)idx.push(i);if(rs.length<NT.sn)rs.push(NT.r[i])}
 if(idx.length<20)return null;const sNow=quant(rs,.5),f=i=>NT.scaled?sNow/NT.s[i]:1,P=(i,j)=>NT.p[i][j]/1e5;
 const Q=[.1,.25,.5,.75,.9],fan=[[mNow,p,p,p,p,p]];
 for(let j=k+1;j<=NT.steps;j++){const v=idx.map(i=>(P(i,j)-P(i,k))*f(i));fan.push([390+j*NT.step,...Q.map(q=>p*(1+quant(v,q)))])}
 for(let j=1;j<fan.length-1;j++)for(let q=1;q<=5;q++)fan[j][q]=(fan[j-1][q]+fan[j][q]*2+fan[j+1][q])/4; // Quantil-Rauschen glätten
 const wv=idx.map(i=>NT.w[i]/1e5*f(i)*p),lv=c.lv,tch={};
 for(const key of ['ivb_high','ivb_mid','ivb_low']){const L=lv[key]/p-1;tch[key]=idx.filter(i=>(NT.l[i]/1e5-P(i,k))*f(i)<=L&&L<=(NT.h[i]/1e5-P(i,k))*f(i)).length/idx.length}
 return{fan,open:fan[fan.length-1],w:[.25,.5,.75].map(q=>quant(wv,q)),tch,n:idx.length,we}}
function nightHTML(N,c){if(!N)return'';const o=N.open,row=(lab,p)=>`<div><span>${lab}</span><i style='width:${Math.round(p*100)}%'></i><em>${pct(p)}</em></div>`;
 let h=`<div class='lab'>Bis zur nächsten Session</div><div class='kv'><span>Preis bei Eröffnung, Hälfte der Fälle</span><b>${fmt(o[2])} – ${fmt(o[4])}</b></div>`;
 h+=`<div class='kv'><span>die meisten (80 %)</span><b>${fmt(o[1])} – ${fmt(o[5])}</b></div>`;
 h+=`<div class='kv'><span>Breite der nächsten IVB</span><b>≈ ${fmt(N.w[1])} $ (Hälfte: ${fmt(N.w[0])}–${fmt(N.w[2])})</b></div><p class='mut'>Heute: ${fmt(c.w)} $.</p>`;
 h+=`<div class='lab'>Morgen Vortags-IVB – in der Session berührt?</div><div class='mini'>`+row(`High ${fmt(c.lv.ivb_high)}`,N.tch.ivb_high)+row(`Mid ${fmt(c.lv.ivb_mid)}`,N.tch.ivb_mid)+row(`Low ${fmt(c.lv.ivb_low)}`,N.tch.ivb_low)+`</div>`;
 return h+`<p class='mut'>Aus den letzten ${N.n} Nächten vor ${N.we?'einem Wochenend-Tag':'einem Werktag'}${META.night.scaled?', an die Schwankung der letzten '+META.night.sn+' Nächte angepasst':''}; je näher die Eröffnung, desto genauer. Geprüft unter „Validierung“.</p>`}

function dur(m){m=Math.round(m);return m<60?m+' min':Math.floor(m/60)+' h '+(m%60?m%60+' min':'')}
function render(){compute();const c=C,lv=c.lv,M=c.M,o=c.ch.o,p=c.price,hi=lv.ivb_high,lo=lv.ivb_low,n=c.an.length;
 const where=p>hi?`${fmt((p-hi)/c.w,2)} IVB-Breiten über dem IVB-High`:p<lo?`${fmt((lo-p)/c.w,2)} IVB-Breiten unter dem IVB-Low`:`in der IVB, ${fmt((p-lo)/c.w*100)} % über dem Low`;
 $('h1').textContent=`Preis ${fmt(p)} liegt ${where}.`;
 const r=c.L[S.sel],nm=D.style[S.sel][0];
 const tl=M>=390&&dom(c.d)>390;C.night=tl?night(c):null;if(C.night&&!S.nightFit){S.nightFit=true;S.fit=true}/* Nacht erstmals da: Ansicht bis zur nächsten Eröffnung */const tpx=tl?tailPrice():null,nx=nextOpen(c.d),nxt=Date.now()<nx?`Nächste IVB ${clock(nx,0)}–${clock(nx,LV.ivb)} Uhr (in ${dur((nx-Date.now())/6e4)})`:`Nächste IVB läuft, fertig um ${clock(nx,LV.ivb)} Uhr`;
 if(tpx!=null)$('h1').textContent=`Jetzt ${fmt(tpx)} – ${tpx>hi?`${fmt((tpx-hi)/c.w,2)} IVB-Breiten über dem IVB-High`:tpx<lo?`${fmt((lo-tpx)/c.w,2)} IVB-Breiten unter dem IVB-Low`:`in der IVB, ${fmt((tpx-lo)/c.w*100)} % über dem Low`} der letzten Session.`;
 $('h2').textContent=tl?nxt+'.':M>=390?(isLive()?'Session beendet.':'Session beendet – Regler zurückziehen, um zu sehen, was vorher absehbar war.'):
  r.hit?`${nm} ist schon erreicht (${clock(o,r.t)}).`:isNaN(r.p)||r.n<5?`${nm}: zu wenige Vergleichsfälle für eine Quote.`:
  `${nm} bis Session-Ende: ${words(r.p)} – ${pct(r.p)}.`;
 const bn=S.basis==='mmt'?'MMT-Sessions':S.basis==='last'?'Sessions':'Sessions der Historie';
 const qsrc=S.basis==='last'?(S.status?`aus ${n} der ${META.q_n} Sessions mit ähnlicher IVB-Breite, gleicher Status`:`aus den ${n} Sessions mit ähnlichster IVB-Breite`):`aus ${n} vergleichbaren ${bn}`+(S.status?' mit gleichem Status':'');
 const src=c.ch.src||'berechnet',srcT=src.startsWith('MMT')?'Levels aus MMT':src.startsWith('fortgeschrieben')?'Levels '+src:'Levels berechnet (eigene Formel)';
 $('h3').innerHTML=`${dayLabel(c.d)}, ${clock(o,Math.min(M,389))} · ${statusText(c.me)}${widthWord(c.di)?' · IVB '+widthWord(c.di):''} · ${srcT} · Quoten ${qsrc}.`+
  (n<30?' <span style="color:#FFB74D">Unter 30 Fällen sind die Quoten grob.</span>':'');
 const rest=390-M;$('left').textContent=rest<=0?(tl?(Date.now()<nx?`nächste IVB in ${dur((nx-Date.now())/6e4)}`:'nächste IVB läuft'):'Session beendet'):`noch ${dur(rest)}`+(c.ch.live&&!c.ch.complete&&M>=liveMax(c.d)?' · live':'');
 $('progi').style.width=(M/390*100)+'%';
 $('mt').textContent=M>=390?'Session-Ende':clock(o,M)+' Uhr';syncTf();sessUI();
 $('nfan').textContent=C.night?`grauer Korridor aus den letzten ${C.night.n} Nächten`:`Quoten ${qsrc} · grauer Korridor aus den ${c.fs.length} Sessions mit ähnlichster IVB-Breite`;
 // Liste
 const all=Object.values(c.L);
 const open=all.filter(x=>!x.hit&&!isNaN(x.p)&&x.k!=='ivb_mid');
 const up=open.filter(x=>x.v>p).sort((a,b)=>a.v-b.v)[0],dn=open.filter(x=>x.v<p).sort((a,b)=>b.v-a.v)[0];
 C.cards=[up,dn].filter(Boolean).map(x=>x.k);if(!C.cards.includes(S.sel))C.cards.push(S.sel);
 const truth=x=>S.ghost&&!c.ch.live&&!x.hit&&x.t!==undefined&&M<390?(x.later?`erreicht ${clock(o,x.t)}`:'nicht erreicht'):'';
 const done=M>=390&&!S.all;$('sidet').textContent=done?'Session-Bilanz':'Nächste Levels';
 if(done){ // nach Session-Ende: was ist passiert, statt Quoten für eine beendete Session
  const hits=all.filter(x=>x.hit&&x.k!=='ivb_mid').sort((a,b)=>a.t-b.t),miss=all.filter(x=>!x.hit&&x.k!=='ivb_mid'&&!x.k.startsWith('pd_')).sort((a,b)=>b.v-a.v);
  let h=`<div class='bil'><div class='kv'><span>Szenario</span><b>${D.scenarios[c.ch.scen]||'–'}</b></div>`;
  h+=`<div class='kv'><span>Spanne</span><b>${fmt(Math.min(...c.ch.c.filter(Boolean).map(b=>b[2])))} – ${fmt(Math.max(...c.ch.c.filter(Boolean).map(b=>b[1])))}</b></div></div>`;
  h+=`<div class='lab'>Erreicht (${hits.length})</div>`+(hits.length?hits.map(x=>`<button class='rowl${x.k===S.sel?' sel':''}' data-k='${x.k}'><span class='dot' style='background:${D.style[x.k][1]}'></span><span>${D.style[x.k][0]} <em>${fmt(x.v)}</em></span><em>${rxText(c.ch,x.k,M)}</em><b>${clock(o,x.t)}</b></button>`).join(''):`<p class='mut'>kein Level außerhalb der IVB</p>`);
  h+=`<div class='lab'>Nicht erreicht</div><p class='mut'>${miss.map(x=>D.style[x.k][0]).join(' · ')||'–'}</p>`;
  if(tl)h+=nightHTML(C.night,c)+`<p class='mut'>${nxt}. Danach stehen hier wieder die Quoten der neuen Session.</p>`;
  $('list').innerHTML=h}
 else if(!S.all){$('list').innerHTML=C.cards.map(k=>c.L[k]).sort((a,b)=>b.v-a.v).map(x=>{const st=D.style[x.k],ci=x.ci||[NaN,NaN];
   return `<button class='cd${x.k===S.sel?' sel':''}' data-k='${x.k}'><div class='r1'><span class='nm'>${st[0]}</span><span class='px'>${fmt(x.v)}</span><span class='big'>${x.hit?'✓':isNaN(x.p)?'–':pct(x.p)}</span></div>`+
   `<div class='r2'>${x.hit?`<span class='chip hit'>erreicht ${clock(o,x.t)}</span>${rxText(c.ch,x.k,M)}`:`<span class='chip'>offen</span>`}<span>${x.dist>=0?'+':''}${fmt(x.dist*100,2)} %</span><span class='mut'>${x.hit?'':'erreichen es'}</span></div>`+
   (isNaN(x.p)?'':`<div class='trk'><i style='left:${ci[0]*100}%;width:${(ci[1]-ci[0])*100}%'></i><b style='left:${x.p*100}%'></b></div>`)+`</button>`}).join('')}
 else{let h='',pp=false;for(const x of all.sort((a,b)=>b.v-a.v)){if(!pp&&x.v<p){h+=`<div class='price'>Preis ${fmt(p)}</div>`;pp=true}
   h+=`<button class='rowl${x.k===S.sel?' sel':''}' data-k='${x.k}'><span class='dot' style='background:${D.style[x.k][1]}'></span><span>${D.style[x.k][0]} <em>${fmt(x.v)}</em></span><em>${x.hit?'erreicht '+clock(o,x.t)+' '+rxText(c.ch,x.k,M):truth(x)}</em><b>${x.hit?'':isNaN(x.p)?'–':pct(x.p)}</b></button>`}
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
 $('detail').innerHTML=done?'':dt;
 $('lage').innerHTML=done?'':lageHTML(lage(c.ch,M,c.d),o);
 draw()}

// ---------------------------------------------------------------- Chart: TradingView Lightweight Charts
const box=$('cv'),LW=window.LightweightCharts;
const bTime=(t,o)=>new Date(t*1000).toLocaleTimeString('de-DE',{hour:'2-digit',minute:'2-digit',timeZone:'Europe/Berlin'});
const chart=LW.createChart(box,{autoSize:true,
 layout:{background:{type:'solid',color:'#151922'},textColor:'#8A93A2',fontSize:11,fontFamily:'Inter,system-ui,sans-serif',attributionLogo:true},
 grid:{vertLines:{color:'#1c2028'},horzLines:{color:'#1c2028'}},
 rightPriceScale:{borderColor:'#262A33',scaleMargins:{top:.08,bottom:.06}},
 timeScale:{borderColor:'#262A33',timeVisible:true,secondsVisible:false,rightOffset:6,minBarSpacing:.6,
  tickMarkFormatter:(t,type)=>type<3?new Date(t*1000).toLocaleDateString('de-DE',{day:'2-digit',month:'2-digit',timeZone:'Europe/Berlin'}):bTime(t)},
 localization:{locale:'de-DE',priceFormatter:p=>fmt(p,0),
  timeFormatter:t=>new Date(t*1000).toLocaleString('de-DE',{weekday:'short',day:'2-digit',month:'2-digit',hour:'2-digit',minute:'2-digit',timeZone:'Europe/Berlin'})},
 crosshair:{mode:0,vertLine:{color:'#596070',labelBackgroundColor:'#2b313c'},horzLine:{color:'#596070',labelBackgroundColor:'#2b313c'}}});
const UP='#D5D9DF',DN='#6E7683',GH='rgba(213,217,223,.16)';
const ser=chart.addSeries(LW.CandlestickSeries,{upColor:UP,downColor:DN,borderVisible:false,wickUpColor:UP,wickDownColor:DN,
 priceLineColor:'#FF7A3D',priceLineStyle:2,priceLineWidth:1,
 autoscaleInfoProvider:orig=>{const r=orig();if(!r||!S.fanBox)return r;r.priceRange.minValue=Math.min(r.priceRange.minValue,S.fanBox[0]);r.priceRange.maxValue=Math.max(r.priceRange.maxValue,S.fanBox[1]);return r}});
let TIMES=[];
function xOf(t){const ts=chart.timeScale(),n=TIMES.length;if(n<2)return null;
 const at=i=>ts.logicalToCoordinate(i),L2C=i=>{const a=Math.floor(i),f=i-a,xa=at(a);if(!f||xa==null)return xa;const xb=at(a+1);return xb==null?xa:xa+(xb-xa)*f};
 const sp=(at(1)??0)-(at(0)??0);
 if(t<=TIMES[0]){const x=at(0);return x==null?null:x-sp*(TIMES[0]-t)/(TIMES[1]-TIMES[0])}
 if(t>=TIMES[n-1]){const x=at(n-1);return x==null?null:x+sp*(t-TIMES[n-1])/(TIMES[n-1]-TIMES[n-2])}
 let lo=0,hi=n-1;while(hi-lo>1){const m=(lo+hi)>>1;if(TIMES[m]<=t)lo=m;else hi=m}return L2C(lo+(t-TIMES[lo])/(TIMES[hi]-TIMES[lo]))}
// Overlay: IVB-Zone, Fächer, Stand-Linie, Session-Ende, Trades
const OV={draw:null,attached(p){this.req=p.requestUpdate},updateAllViews(){},
 paneViews(){return[{zOrder:()=>'bottom',renderer:()=>({draw(){},drawBackground(tg){tg.useMediaCoordinateSpace(({context:cx,mediaSize:sz})=>{if(OV.draw)OV.draw(cx,sz,true)})}})},
  {zOrder:()=>'top',renderer:()=>({draw(tg){tg.useMediaCoordinateSpace(({context:cx,mediaSize:sz})=>{if(OV.draw)OV.draw(cx,sz,false)})}})}]}};
ser.attachPrimitive(OV);
const DASH={solid:[],dash:[6,4],dot:[2,3]};
function overlay(cx,sz,bg){const c=C;if(!c.ch||TIMES.length<2)return;const o=c.ch.o/1000,M=c.M,Y=v=>ser.priceToCoordinate(v),X=m=>xOf(o+m*60);
 const tA=TIMES[0]*1000,tB=TIMES[TIMES.length-1]*1000,cutMs=S.cut?c.ch.o+M*6e4:Infinity,W=sz.width;
 // alle MMT-Sessions im sichtbaren Bereich: Levels jeweils von IVB-Ende bis zur nächsten Session
 // Levels einer Session von IVB-Ende bis Session-Ende (wie MMT); danach läuft nur die IVB des Tages als PD IVB weiter bis zur nächsten Session
 const segs=[];for(const d of CH){const ch=D.charts[d];if(!ch||!ch.lv)continue;const a=ch.o;if(a>=cutMs||a>tB)continue;
  const nx=nextOpen(d),last=d===CH[CH.length-1],end=ch.o+390*6e4;
  const b=Math.min(last?nx+LV.ivb*6e4:nx,tB+6e4,cutMs);if(b<tA)continue;
  const x0=xOf(a/1000),xa=xOf((a+LV.ivb*6e4)/1000),xe=xOf(Math.min(end,b)/1000),xb=xOf(b/1000);
  if(x0==null||xa==null||xe==null||xb==null||xb<0||x0>W)continue;segs.push({d,ch,x0,xa,xe,xb,ext:b>end,sel:d===c.d})}
 if(bg){for(const s of segs){const x0=xOf(s.ch.o/1000),x1=xOf(Math.min(s.ch.o+390*6e4,cutMs)/1000),yh=Y(s.ch.lv.ivb_high),yl=Y(s.ch.lv.ivb_low);
   if(x0==null||x1==null)continue;cx.fillStyle=s.sel?'rgba(255,255,255,.03)':'rgba(255,255,255,.015)';cx.fillRect(x0,0,x1-x0,sz.height);
   if(yh!=null&&yl!=null){cx.fillStyle='rgba(242,183,5,.07)';cx.fillRect(x0,yh,x1-x0,yl-yh)}}
  if(c.fan&&M<390){const f=c.fan,xs=f.map((r,i)=>i?X(r[0]*5+5):X(M));if(xs.every(v=>v!=null)){
   const band=(a,b,col)=>{cx.beginPath();f.forEach((r,i)=>i?cx.lineTo(xs[i],Y(r[a])):cx.moveTo(xs[i],Y(r[a])));for(let i=f.length-1;i>=0;i--)cx.lineTo(xs[i],Y(f[i][b]));cx.closePath();cx.fillStyle=col;cx.fill()};
   band(1,5,'rgba(255,255,255,.07)');band(2,4,'rgba(255,255,255,.13)')}}
  if(c.night&&M>=390){const f=c.night.fan,xs=f.map(r=>X(r[0]));if(xs.every(v=>v!=null)){
   const band=(a,b,col)=>{cx.beginPath();f.forEach((r,i)=>i?cx.lineTo(xs[i],Y(r[a])):cx.moveTo(xs[i],Y(r[a])));for(let i=f.length-1;i>=0;i--)cx.lineTo(xs[i],Y(f[i][b]));cx.closePath();cx.fillStyle=col;cx.fill()};
   band(1,5,'rgba(255,255,255,.07)');band(2,4,'rgba(255,255,255,.13)')}}
  return}
 cx.font='11px Inter,system-ui,sans-serif';
 const lab=[],labE=[];const lastSeg=segs.reduce((m,s)=>!m||s.xb>m.xb?s:m,null);
 const hline=(x1,x2,y,col,lw,dash,alpha)=>{x1=Math.max(-1,x1);x2=Math.min(W+1,x2);if(x2<=x1)return false;cx.strokeStyle=col;cx.lineWidth=lw;cx.globalAlpha=alpha;cx.setLineDash(dash);
  cx.beginPath();cx.moveTo(x1,Math.round(y)+.5);cx.lineTo(x2,Math.round(y)+.5);cx.stroke();cx.setLineDash([]);cx.globalAlpha=1;return true};
 for(const s of segs){
  for(const k of LK){const v=s.ch.lv[k];if(v==null)continue;const y=Y(v);if(y==null||y<-2||y>sz.height+2)continue;
   const pd=k.startsWith('pd_'),st=D.style[k],sel=s.sel&&k===S.sel,col=sel?'#FF7A3D':st[1];
   if(!hline(pd?s.x0:s.xa,s.xe,y,col,sel?2:k.startsWith('ivb_')&&k!=='ivb_mid'?1.4:1,sel?[]:DASH[st[2]]||[],s.sel?1:.75))continue;
   if(s===lastSeg)(s.ext?labE:lab).push({y,t:st[0]+' '+fmt(v),col,x:s.xe})}
  if(s.ext)for(const k of ['ivb_high','ivb_mid','ivb_low']){const v=s.ch.lv[k],y=Y(v),st=D.style['pd_'+k];if(y==null||y<-2||y>sz.height+2)continue;
   if(hline(s.xe,s.xb,y,st[1],1,DASH[st[2]]||[],s.sel?1:.75)&&s===lastSeg)lab.push({y,t:st[0]+' '+fmt(v),col:st[1],x:s.xb})}}
 // Beschriftungen ohne Überlappung: rechts am jüngsten Abschnitt, bei beendeter Session die Session-Levels am Session-Ende
 for(const L of [labE,lab]){L.sort((a,b)=>a.y-b.y);for(let i=1;i<L.length;i++)if(L[i].y-L[i-1].y<13)L[i].y=L[i-1].y+13;
  for(const l of L){const w=cx.measureText(l.t).width+6;let x=Math.min(l.x,W)-4;const rt=x-w>4;if(!rt)x=Math.max(l.x,0)+6;cx.textAlign=rt?'right':'left';cx.fillStyle='rgba(21,25,34,.8)';cx.fillRect(rt?x-w+3:x-3,l.y-11,w,12);cx.fillStyle=l.col;cx.fillText(l.t,x,l.y-2)}}
 // Reaktion an der ersten Berührung: ✓ gehalten, ✗ gebrochen, grauer Punkt = noch offen (nur, was bis zum Regler feststeht)
 for(const s of segs){const rx=s.ch.rx;if(!rx)continue;for(const k in rx){const [t,r,td]=rx[k],tm=s.ch.o+t*6e4;if(tm>=cutMs||s.ch.lv[k]==null)continue;
  const y=Y(s.ch.lv[k]),x=xOf(tm/1000);if(y==null||x==null||x<-8||x>W+8||y<-8||y>sz.height+8)continue;
  const known=r!==0&&td>=0&&s.ch.o+td*6e4<cutMs;cx.globalAlpha=s.sel?1:.8;
  cx.beginPath();cx.arc(x,y,6,0,7);cx.fillStyle=!known?'#8A93A3':r>0?'#26A69A':'#EF5350';cx.fill();cx.lineWidth=1.5;cx.strokeStyle='#151922';cx.stroke();
  cx.strokeStyle='#fff';cx.fillStyle='#fff';cx.lineWidth=1.6;cx.beginPath();
  if(!known){cx.arc(x,y,1.6,0,7);cx.fill()}else if(r>0){cx.moveTo(x-3,y);cx.lineTo(x-1,y+2.5);cx.lineTo(x+3.2,y-2.5);cx.stroke()}
  else{cx.moveTo(x-2.5,y-2.5);cx.lineTo(x+2.5,y+2.5);cx.moveTo(x+2.5,y-2.5);cx.lineTo(x-2.5,y+2.5);cx.stroke()}cx.globalAlpha=1}}
 cx.lineWidth=1;
 if(S.cut){const x=X(M),yp=Y(c.price);if(x!=null){cx.strokeStyle='#8a919c';cx.setLineDash([3,4]);cx.beginPath();cx.moveTo(Math.round(x)+.5,0);cx.lineTo(Math.round(x)+.5,sz.height);cx.stroke();cx.setLineDash([]);
  cx.fillStyle='#C9CED6';cx.textAlign='center';cx.font='11.5px Inter,system-ui,sans-serif';cx.fillText('Stand '+clock(c.ch.o,M),x,sz.height-8);if(yp!=null){cx.fillStyle='#fff';cx.beginPath();cx.arc(x,yp,3.5,0,7);cx.fill()}}}
 }
OV.draw=overlay;
function agg(list){const b=list.filter(Boolean);if(!b.length)return null;return[b[0][0],Math.max(...b.map(x=>x[1])),Math.min(...b.map(x=>x[2])),b[b.length-1][3]]}
// Live-Minuten (Binance) seit Ende der letzten Historien-Session
function lastBarT(){let t=0;for(const k in bars1)if(+k>t)t=+k;if(S.form&&S.form.t>t)t=S.form.t;return t}
function nextOpen(day){return sessOpen(Date.parse(day+'T00:00:00Z')+864e5)}
function tailOn(d){const ch=D.charts[d];return!!ch&&d===CH[CH.length-1]&&!(ch.live&&!ch.complete)}
function dom(d=S.day){if(!tailOn(d))return 390;const ch=D.charts[d],t=lastBarT();return t?Math.max(390,Math.min(1455,Math.round((t-ch.o)/6e4)+1)):390}
function tailPrice(){const t=lastBarT();return S.form&&S.form.t===t?S.form.b[3]:bars1[t]?bars1[t][3]:null}
function hasLive(d){const ch=D.charts[d];return!!ch&&(ch.live||d===CH[CH.length-1])}
// Kerzen-Historie direkt von Binance, je Zeiteinheit ein zusammenhängender Bereich; beim Zurückscrollen wird nachgeladen
const TFI={1:'1m',5:'5m',15:'15m',60:'1h'},K={},KR={};
async function kget(tf,end){const src=liveSrc?SRC.find(s=>s[1]===liveSrc):SRC[0];const r=await fetch(`${src[0]}?symbol=BTCUSDT&interval=${TFI[tf]}&limit=1000&endTime=${end-1}`);if(!r.ok)throw Error('HTTP '+r.status);
 const a=await r.json(),m=K[tf]||(K[tf]=new Map()),now=Date.now();let lo=Infinity;for(const k of a){lo=Math.min(lo,k[0]);if(k[0]+tf*6e4<=now)m.set(k[0],[+k[1],+k[2],+k[3],+k[4]])}return a.length?lo:null}
async function kensure(tf,from,to){let R=KR[tf];if(R&&R.busy)return false;const gap=tf*6e4*900;
 if(!R||to>R.to+gap||to<R.from){K[tf]=new Map();R=KR[tf]={from:to,to}}
 if(R.from<=from||R.done)return false;R.busy=true;
 try{let end=R.from;for(let i=0;i<4&&end>from;i++){const lo=await kget(tf,end);if(lo==null||lo>=end){R.done=true;break}end=lo;R.from=lo}}
 catch(e){R.err=1}finally{R.busy=false}return true}
async function kfor(){const c=C;if(!c.ch)return;const tf=S.tf,o=c.ch.o,now=Date.now(),latest=hasLive(c.d);
 const to=latest?now:Math.min(now,o+864e5),from=o-(tf===1?1:tf===5?3:tf===15?8:30)*864e5;
 if(await kensure(tf,from,to))draw()}
async function kolder(){const tf=S.tf,R=KR[tf];if(!R||R.busy||R.done)return;R.busy=true;
 try{const lo=await kget(tf,R.from);if(lo==null||lo>=R.from)R.done=true;else R.from=Math.min(R.from,lo)}catch(e){}finally{R.busy=false}draw()}
chart.timeScale().subscribeVisibleLogicalRangeChange(r=>{if(r&&r.from<40&&!S.fit)kolder()});
// Kerzen: Binance-Historie + Session-Minuten (Historie/Live) + laufende Kerze; im Rückblick ist alles nach dem Stand blass/leer
function series(){const c=C,ch=c.ch,d=c.d,o=ch.o,M=c.M,tf=S.tf,step=tf*6e4;
 const replay=M<liveMax(d),cut=replay?o+M*6e4:Infinity;S.cut=replay;
 const min=new Map();
 if(ch.m1)ch.m1.forEach((b,m)=>{if(b)min.set(o+m*6e4,b)});
 for(const k in bars1)min.set(+k,bars1[k]);if(S.form)min.set(S.form.t,S.form.b);
 const kk=K[tf]||new Map();let lastK=-Infinity;for(const t of kk.keys())if(t>lastK)lastK=t;
 const bk=new Map();
 for(const [t,b] of kk)bk.set(t,t+step<=cut?{p:[b],g:[]}:t>=cut?{p:[],g:[b]}:{p:[],g:[],k:b});
 if(!kk.size&&!min.size)ch.c.forEach((b,k)=>{if(b){const t=o+k*3e5;bk.set(t,t+3e5<=cut?{p:[b],g:[]}:{p:[],g:[b]})}});
 const mb=new Map();for(const [t,b] of min){const s=Math.floor(t/step)*step,e=bk.get(s);if(e&&!e.k&&s<=lastK&&!(s<cut&&cut<s+step))continue;
  let m=mb.get(s);if(!m)mb.set(s,m={p:[],g:[],l:[]});m.l.push([t,b])}
 for(const [s,m] of mb){m.l.sort((x,y)=>x[0]-y[0]);for(const [t,b] of m.l)(t<cut?m.p:m.g).push(b);delete m.l;bk.set(s,m)}
 for(const [s,e] of bk)if(e.k&&!e.p.length&&!e.g.length)e.p.push(e.k);
 if(!(ch.complete||!ch.live)||replay)for(let m=0;m<390;m+=tf){const s=Math.floor((o+m*6e4)/step)*step;if(!bk.has(s))bk.set(s,{p:[],g:[]})}
 const nightOn=!replay&&c.night&&M>=390;if(nightOn)for(let m=390;m<1440;m+=tf){const s=Math.floor((o+m*6e4)/step)*step;if(!bk.has(s))bk.set(s,{p:[],g:[]})}
 const out=[];
 for(const [s,e] of [...bk.entries()].sort((x,y)=>x[0]-y[0])){const time=s/1000;
  if(e.p.length){const b=agg(e.p);out.push({time,open:b[0],high:b[1],low:b[2],close:b[3]})}
  else if(e.g.length&&S.ghost){const b=agg(e.g);out.push({time,open:b[0],high:b[1],low:b[2],close:b[3],color:GH,wickColor:GH})}
  else out.push({time})}
 const endKeep=nightOn?(o+1440*6e4)/1000-tf*60:replay||(ch.live&&!ch.complete)?(o+390*6e4)/1000:0;while(out.length&&out[out.length-1].open===undefined&&out[out.length-1].time>=endKeep)out.pop();
 return out}
function fidx(T,t){const n=T.length;if(!n)return 0;if(t<=T[0])return 0;if(t>=T[n-1])return n-1+(t-T[n-1])/((T[n-1]-(T[n-2]??T[n-1]-60))||60);let lo=0,hi=n-1;while(hi-lo>1){const m=(lo+hi)>>1;if(T[m]<=t)lo=m;else hi=m}return lo+(t-T[lo])/(T[hi]-T[lo])}
let PL={},SIG='';
function draw(){if(!C.ch||!box.offsetParent)return;const c=C,lv=c.lv,ts=chart.timeScale();
 const old=TIMES,vr=ts.getVisibleLogicalRange();
 const tAt=i=>{const n=old.length;if(!n)return null;if(i<=0)return old[0]+i*(old[1]-old[0]||60);if(i>=n-1)return old[n-1]+(i-n+1)*(old[n-1]-old[n-2]||60);const a=Math.floor(i);return old[a]+(i-a)*(old[a+1]-old[a])};
 const atRight=vr&&old.length&&vr.to>=old.length-2,tf0=draw.tf;draw.tf=S.tf;
 const data=series();TIMES=data.map(x=>x.time);ser.setData(data);
 const fr=S.fitR&&performance.now()-S.fitR.t<600?S.fitR:null;if(fr&&!S.fit)ts.setVisibleRange(fr.r);
 else if(!S.fit&&vr&&old.length){const w=vr.to-vr.from;
  if(atRight&&tf0===S.tf){const last=TIMES.length-1+(vr.to-(old.length-1));ts.setVisibleLogicalRange({from:last-w,to:last})}
  else{const a=fidx(TIMES,tAt(vr.from)),b=fidx(TIMES,tAt(vr.to));ts.setVisibleLogicalRange({from:a,to:b})}}
 ser.applyOptions({lastValueVisible:!S.cut,priceLineVisible:!S.cut});
 const fb=c.fan&&c.M<390?c.fan:c.night&&c.M>=390?c.night.fan:null;
 S.fanBox=fb?[Math.min(...fb.map(r=>r[1])),Math.max(...fb.map(r=>r[5]))]:null;$('fleg').hidden=!fb;
 // Preisachse: Beschriftung für IVB und gewähltes Level der gewählten Session
 const keys=[...new Set(['ivb_high','ivb_low',S.sel])].filter(k=>lv[k]!=null),sig=c.d+'|'+keys.join()+'|'+keys.map(k=>lv[k]).join();
 if(sig!==SIG){SIG=sig;for(const k in PL)ser.removePriceLine(PL[k]);PL={};
  for(const k of keys){const sel=k===S.sel;PL[k]=ser.createPriceLine({price:lv[k],lineVisible:false,axisLabelVisible:true,title:'',axisLabelColor:sel?'#FF7A3D':'#5a4a10',axisLabelTextColor:sel?'#111':'#F2D36B'})}}
 if(S.fit){S.fit=false;const o=c.ch.o/1000;
  const back={1:4,5:10,15:48,60:240}[S.tf]*3600;
  const t=lastBarT()/1000,r=dom()>390?{from:t-back,to:c.night?o+1440*60:t}:{from:o-(S.tf>5?back*.7:2*3600),to:o+(S.tf>5?back*.3:390*60)};
  ts.setVisibleRange(r);S.fitR={r,t:performance.now()}}
 OV.req&&OV.req();ohlc(null);kfor()}
const NARROW=matchMedia('(max-width:700px)');
function ohlc(p){const el=$('ohlc');let b=p&&p.seriesData?p.seriesData.get(ser):null;
 el.hidden=NARROW.matches&&!b; // schmal: nur beim Antippen/Fahren über eine Kerze, sonst verdeckt es die Level-Beschriftung
 if(el.hidden)return;
 if(!b||b.open===undefined){const d=ser.data();for(let i=d.length-1;i>=0;i--)if(d[i].open!==undefined){b=d[i];break}}
 if(!b){el.textContent='';return}const ch=b.close-b.open;
 el.innerHTML=`${new Date(b.time*1000).toLocaleString('de-DE',{weekday:NARROW.matches?undefined:'short',hour:'2-digit',minute:'2-digit',timeZone:'Europe/Berlin'})} <span>O</span> ${fmt(b.open,1)} <span>H</span> ${fmt(b.high,1)} <span>T</span> ${fmt(b.low,1)} <span>C</span> <b style="color:${ch>=0?'#D5D9DF':'#E57373'}">${fmt(b.close,1)}</b>`}
chart.subscribeCrosshairMove(p=>ohlc(p&&p.time?p:null));
let rq=0;function drawSoon(){if(rq)return;rq=setTimeout(()=>{rq=0;draw()},250)}

const mi=$('m');
function fillDays(){}
// Kopfzeile des Charts: live oder Rückblick auf eine Session
const isLive=()=>S.day===CH[CH.length-1]&&S.M>=liveMax(S.day);
function sessUI(){const d=S.day,c=D.charts[d];if(!c)return;const live=isLive(),sc=c.live&&!c.complete?'läuft':D.scenarios[c.scen]||'';
 $('sess').innerHTML=live?`Live <em>· Session ${dayLabel(d)}${sc?' · '+sc:''}</em>`:`Rückblick <em>· ${dayLabel(d)}${sc?' · '+sc:''} · Stand ${clock(c.o,Math.min(S.M,389))}</em>`;
 $('golive').hidden=live;document.querySelector('.scrub').hidden=live}
function goLive(){const d=CH[CH.length-1];S.M=390;setDay(d);S.M=liveMax(d);mi.value=S.M;render()}
$('golive').onclick=goLive;
function setDay(d,keep){S.day=d;S.pinned=false;S.sel=null;S.fit=!keep;loadM1(d);const lm=liveMax(d);if(S.M>lm)S.M=lm;mi.max=lm;mi.value=S.M;mmtForm();render()}
// Antippen der IVB-Zone einer Session im Chart: diese Session im Rückblick ab der angetippten Uhrzeit
chart.subscribeClick(p=>{if(!p||!p.point||p.time==null)return;const t=p.time*1000,pr=ser.coordinateToPrice(p.point.y);if(pr==null)return;
 for(const d of CH){const ch=D.charts[d];if(!ch||!ch.lv)continue;const m=Math.floor((t-ch.o)/6e4);if(m<0||m>=390)continue;
  const w=ch.lv.ivb_high-ch.lv.ivb_low,tol=Math.max(w*.5,Math.abs(ser.coordinateToPrice(p.point.y+14)-pr));
  if(pr>ch.lv.ivb_high+tol||pr<ch.lv.ivb_low-tol)return;
  const M=Math.max(15,Math.min(liveMax(d),m+S.tf));if(d!==S.day){S.M=M;setDay(d)}S.M=M;mi.value=M;render();return}});
document.querySelectorAll('#basis button').forEach(b=>b.onclick=()=>{S.basis=b.dataset.v;if(!S.stTouched){S.status=S.basis==='hist';$('o_status').checked=S.status}syncCtl();render()});
function syncCtl(){document.querySelectorAll('#basis button').forEach(b=>b.classList.toggle('on',b.dataset.v===S.basis));$('kwrap').style.display=S.basis==='hist'?'flex':'none';
 document.querySelector("#basis [data-v=last]").textContent='ähnliche Breite'+(META.qbasis==='last'?' ✓':'');
 document.querySelector("#basis [data-v=mmt]").textContent=`MMT-Sessions (${D.mmt.reduce((a,b)=>a+b,0)})`+(META.qbasis==='mmt'?' ✓':'');
 document.querySelector("#basis [data-v=hist]").textContent=`ganze Historie (${N})`}
$('o_status').onchange=e=>{S.status=e.target.checked;S.stTouched=true;render()};
$('o_k').oninput=e=>{S.K=+e.target.value;$('kv').textContent=S.K;render()};
$('o_ghost').onchange=e=>{S.ghost=e.target.checked;render()};
mi.oninput=()=>{S.M=+mi.value;render()};
const setM=v=>{S.M=Math.max(15,Math.min(liveMax(S.day),v));mi.value=S.M;render()};
$('mm').onclick=()=>setM(S.M-5);$('mp').onclick=()=>setM(S.M+5);
let timer=null;function stop(){clearInterval(timer);timer=null;$('play').textContent='▶'}
$('play').onclick=()=>{if(timer)return stop();if(S.M>=liveMax(S.day))setM(15);$('play').textContent='❚❚';timer=setInterval(()=>{if(S.M>=liveMax(S.day))return stop();setM(S.M+5)},140)};
function syncTf(){document.querySelectorAll('#tf button').forEach(b=>{b.classList.toggle('on',+b.dataset.v===S.tf);b.disabled=+b.dataset.v===1&&!(C.ch&&(C.ch.m1||hasLive(C.d)||liveSrc))})}
document.querySelectorAll('#tf button').forEach(b=>b.onclick=()=>{S.tf=+b.dataset.v;S.fit=true;syncTf();draw()});
function zoom(f){const ts=chart.timeScale(),r=ts.getVisibleLogicalRange();if(!r)return;const w=(r.to-r.from)*f;ts.setVisibleLogicalRange({from:r.to-w,to:r.to})}
$('zi').onclick=()=>zoom(1/1.5);$('zo').onclick=()=>zoom(1.5);$('zr').onclick=()=>{S.fit=true;draw()};
function loadM1(d){const ch=D.charts[d];if(!ch||ch.m1||ch.live||!META.lazy1||ch.m1p)return;ch.m1p=fetch('c1/'+d+'.json').then(r=>r.ok?r.json():null).then(a=>{if(a){ch.m1=a;if(S.day===d)render()}}).catch(()=>{})}
$('allbtn').onclick=()=>{S.all=!S.all;render()};
$('setbtn').onclick=()=>{const s=$('settings');s.hidden=!s.hidden};
$('list').onclick=e=>{const b=e.target.closest('.cd,.rowl');if(!b)return;S.sel=b.dataset.k;S.pinned=true;render()};
addEventListener('keydown',e=>{if(location.hash&&location.hash!=='#chart')return;const tg=e.target.tagName;if(tg==='SELECT'||(tg==='INPUT'&&e.target.type!=='range'))return;
 const st=e.shiftKey?5:1;if(e.key==='ArrowRight'){setM(S.M+st);e.preventDefault()}if(e.key==='ArrowLeft'){setM(S.M-st);e.preventDefault()}});
addEventListener('resize',()=>requestAnimationFrame(draw));
// Wahrscheinlichkeiten: Umschalter und Diagramm-Tooltips
function pvSync(){const v=g=>document.querySelector('#'+g+' .on')?.dataset.v||'alle',p=v('pz'),t=v('pt'),w=v('pw');
 document.querySelectorAll('.pv').forEach(d=>d.hidden=!(d.dataset.p===p&&d.dataset.t===t&&d.dataset.w===w))}
for(const g of ['pz','pt','pw'])document.querySelectorAll('#'+g+' button').forEach(b=>b.onclick=()=>{document.querySelectorAll('#'+g+' button').forEach(x=>x.classList.toggle('on',x===b));pvSync()});
document.querySelectorAll('.lc').forEach(el=>{const d=JSON.parse(el.dataset.json),svg=el.querySelector('svg'),cx=el.querySelector('.cx'),tip=el.querySelector('.tip'),
 L=+el.dataset.l,R=+el.dataset.r,W=+el.dataset.w,n=d.x.length;
 const move=e=>{const r=svg.getBoundingClientRect(),fx=(e.clientX-r.left)/r.width*W,i=Math.max(0,Math.min(n-1,Math.round((fx-L)/(W-L-R)*(n-1))));
  const x=L+i/(n-1)*(W-L-R);cx.setAttribute('x1',x);cx.setAttribute('x2',x);cx.style.display='';
  tip.replaceChildren();const h=document.createElement('div');h.textContent=d.x[i];h.className='mut';tip.append(h);
  for(const s of d.s){const row=document.createElement('div'),k=document.createElement('i'),v=document.createElement('b');k.style.background=s.c;v.textContent=s.y[i]??'–';row.append(k,v,document.createTextNode(' '+s.n));tip.append(row)}
  tip.hidden=false;const px=x/W*r.width;tip.style.left=Math.min(px+12,r.width-tip.offsetWidth-4)+'px'};
 svg.addEventListener('pointermove',move);svg.addEventListener('pointerdown',move);svg.addEventListener('pointerleave',()=>{tip.hidden=true;cx.style.display='none'})});
document.querySelectorAll('#sfilt button').forEach(b=>b.onclick=()=>{document.querySelectorAll('#sfilt button').forEach(x=>x.classList.toggle('on',x===b));
 document.querySelectorAll('#s-sessions tr.go').forEach(tr=>tr.style.display=!b.dataset.v||tr.dataset.sc===b.dataset.v?'':'none')});
document.querySelectorAll('tr.go').forEach(tr=>tr.onclick=()=>{if(D.charts[tr.dataset.day]){location.hash='chart';setDay(tr.dataset.day)}});
// ---------------------------------------------------------------- Live: laufende Session direkt von Binance
const LV=META.live,TL=['ivb_mid','prot_up','prot_dn','ext_avg_up','ext_avg_dn','std1_up','std1_dn','std2_up','std2_dn','std3_up','std3_dn','pd_ivb_high','pd_ivb_mid','pd_ivb_low'];
const MK=['prot_up','prot_dn','ext_avg_up','ext_avg_dn','std1_up','std1_dn','std2_up','std2_dn','std3_up','std3_dn'];
const SRC=[['https://fapi.binance.com/fapi/v1/klines','Binance Perps'],['https://data-api.binance.vision/api/v3/klines','Binance Spot – Perp-Kurse nicht erreichbar']];
let bars1={},liveSrc=null,liveErr='',liveTimer=null;
const ymd=ms=>new Date(ms).toISOString().slice(0,10);
function store(k,v){try{if(v===undefined)return JSON.parse(localStorage.getItem(k)||'null');localStorage.setItem(k,JSON.stringify(v))}catch(e){return null}}
function liveDays(){const out=[];let d=Date.parse(LV.last[0]+'T00:00:00Z')+864e5;while(sessOpen(d)<=Date.now()){out.push(d);d+=864e5}return out}
async function pull(){
 const first=sessOpen(Date.parse(LV.last[0]+'T00:00:00Z')+864e5),have=Object.keys(bars1).map(Number),start=have.length?Math.max(...have)+6e4:first;
 for(const [url,name] of (liveSrc?[SRC.find(s=>s[1]===liveSrc)]:SRC)){
  try{let cur=start;for(let i=0;i<8;i++){const r=await fetch(`${url}?symbol=BTCUSDT&interval=1m&startTime=${cur}&limit=1500`);if(!r.ok)throw Error('HTTP '+r.status);
    const a=await r.json();if(!Array.isArray(a)||!a.length)break;const now=Date.now();
    for(const k of a)if(k[0]+6e4<=now)bars1[k[0]]=[+k[1],+k[2],+k[3],+k[4]];cur=a[a.length-1][0]+6e4;if(a.length<1500)break}
   liveSrc=name;liveErr='';return}catch(e){liveErr=String(e.message||e)}}}
//<parity> Rechenkern der Live-Session – scripts/parity.mjs prüft ihn nachts gegen die Python-Werte
function mmtFactors(e,hi,lo){const w=hi-lo,out={};if(!(w>0))return out;
 for(const [side,sg,edge] of [['up',1,hi],['dn',-1,lo]]){const dist=k=>e[k+'_'+side]==null||e[k+'_'+side]===''?null:sg*(+e[k+'_'+side]-edge)/w;
  if(out.prot==null&&dist('prot')!=null)out.prot=dist('prot');if(out.avg==null&&dist('ext_avg')!=null)out.avg=dist('ext_avg');
  if(out.std==null){const v=LAD.map(dist);for(let i=0;i<3&&out.std==null;i++)for(let j=i+1;j<4;j++)if(v[i]!=null&&v[j]!=null&&out.std==null)out.std=(v[j]-v[i])/(j-i)}}
 return out}
let MF={};
// Erinnerung an die Zeitumstellung in New York: MMT rechnet in festen UTC-Stunden und muss mitgestellt werden
function dstNote(){if(LV.tz!=='ny')return;const now=Date.now(),y=new Date(now).getUTCFullYear(),day=864e5,f=t=>{const x=new Date(t);return x.getUTCDate()+'.'+(x.getUTCMonth()+1)+'.'};
 const sun=(yy,m,n)=>{const w=new Date(Date.UTC(yy,m,1)).getUTCDay();return Date.UTC(yy,m,1+(7-w)%7+7*(n-1))};
 for(const yy of [y,y+1])for(const [t,sum] of [[sun(yy,2,2),true],[sun(yy,10,1),false]])if(now>=t-7*day&&now<t+5*day){const el=$('dstn');el.hidden=false;
  el.innerHTML=`<b>Zeitumstellung in New York am So ${f(t)}</b> – ab dann beginnt die Session um ${sum?'13:30':'14:30'} UTC (bei dir ${new Date(sessOpen(t)).toLocaleTimeString('de-DE',{hour:'2-digit',minute:'2-digit'})} Uhr). `+
   `In MMT dann einstellen: <b>RTH Open Hour (UTC) ${sum?'13 / 30':'14 / 30'}</b>, <b>RTH Close Hour (UTC) ${sum?'20 / 0':'21 / 0'}</b>. Diese Seite stellt automatisch um.`;return}}
// Session-Open (UTC, ms) für ein Session-Datum d (UTC-Mitternacht): New York 9:30 mit US-Sommerzeit oder fest UTC
function sessOpen(d){if(LV.tz!=='ny')return d+LV.open_min*6e4;const y=new Date(d).getUTCFullYear();
 const sun=(m,n)=>{const w=new Date(Date.UTC(y,m,1)).getUTCDay();return Date.UTC(y,m,1+(7-w)%7+7*(n-1))};
 const dst=d>=sun(2,2)&&d<sun(10,1);return d+(LV.open_min+(dst?240:300))*6e4}
function first(n,from,f){for(let m=from;m<n;m++)if(f(m))return m;return -1}
function sessionFrom(d,prev,extHist){ // eine Live-Session wie ivb.sessions/levels/scenarios
 const L=LV.len,I=LV.ivb,o=sessOpen(d),O=[],H=[],Lo=[],C=[];let n=0;
 for(let m=0;m<L;m++){const b=bars1[o+m*6e4];if(b){O[m]=b[0];H[m]=b[1];Lo[m]=b[2];C[m]=b[3];if(n===m)n=m+1}else{O[m]=H[m]=Lo[m]=C[m]=NaN}}
 if(n<I)return{d,o,n,pending:true};
 const hi=Math.max(...H.slice(0,I)),lo=Math.min(...Lo.slice(0,I)),w=hi-lo,mid=(hi+lo)/2;
 // EXT-Statistik der letzten N abgeschlossenen Sessions (gepoolt, ohne Nullen, ddof)
 const win=extHist.slice(-LV.lookback);let vals=[];for(const [,u,v] of win){if(LV.zero||u>0)vals.push(u);if(LV.zero||v>0)vals.push(v)}
 const avg=vals.reduce((a,b)=>a+b,0)/vals.length,sd=Math.sqrt(Math.max(0,vals.reduce((a,b)=>a+(b-avg)**2,0)/(vals.length-LV.ddof)));
 const lv={ivb_high:hi,ivb_mid:mid,ivb_low:lo,prot_up:hi+LV.prot*w,prot_dn:lo-LV.prot*w,ext_avg_up:hi+avg*w,ext_avg_dn:lo-avg*w,
  pd_ivb_high:prev?prev[0]:null,pd_ivb_mid:prev?(prev[0]+prev[1])/2:null,pd_ivb_low:prev?prev[1]:null};
 for(const k of [1,2,3]){lv['std'+k+'_up']=lv.ext_avg_up+k*sd*w;lv['std'+k+'_dn']=lv.ext_avg_dn-k*sd*w}
 const day=ymd(d),man=REM[day]||store('mmt:'+day)||LV.ref[day]||null;let src='berechnet';
 if(!man){const c={};let cd=null; // letzte MMT-Faktoren der Vortage fortschreiben (wie ivb.validation.carry_mmt)
  for(let i=1;i<=LV.carry;i++){const p=ymd(d-i*864e5),f=MF[p];if(!f)continue;for(const k of ['prot','avg','std'])if(c[k]==null&&f[k]!=null){c[k]=f[k];cd=cd||p}}
  if(c.prot!=null&&c.avg!=null&&c.std!=null){lv.prot_up=hi+c.prot*w;lv.prot_dn=lo-c.prot*w;lv.ext_avg_up=hi+c.avg*w;lv.ext_avg_dn=lo-c.avg*w;
   for(const k of [1,2,3]){lv['std'+k+'_up']=hi+(c.avg+k*c.std)*w;lv['std'+k+'_dn']=lo-(c.avg+k*c.std)*w}
   src='fortgeschrieben (MMT '+cd.slice(8,10)+'.'+cd.slice(5,7)+'.)'}}
 if(man){const f=mmtFactors(man,hi,lo);MF[day]=f;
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
 const rx={};for(const k of RXK){const r=react(H,Lo,C,n,lv[k],w,I);if(r)rx[k]=r}
 return{d,o,n,day,lv,src,T,scen,complete,c5,P,R,ext,m1,rx,ivb:[hi,lo],mmt:src.startsWith('MMT')?1:0}}
// Hält das Level? wie ivb.reaction.react: [Berührung, 1 gehalten / -1 gebrochen / 0 offen, Entscheidung]
const RXK=['ivb_high','ivb_low','prot_up','prot_dn','ext_avg_up','ext_avg_dn','std1_up','std1_dn','std2_up','std2_dn','std3_up','std3_dn','pd_ivb_high','pd_ivb_mid','pd_ivb_low'];
function react(H,L,C,n,v,w,I){if(v==null||!isFinite(v)||!(w>0))return null;let t=-1;
 for(let m=I;m<n;m++){const p=m?C[m-1]:C[0];if(Math.min(L[m],p)<=v&&v<=Math.max(H[m],p)){t=m;break}}
 if(t<0)return null;const up=C[t-1]<=v,far=up?v+LV.rev*w:v-LV.rev*w,back=up?v-LV.rev*w:v+LV.rev*w;
 for(let m=t;m<n;m++){if(up?H[m]>=far:L[m]<=far)return[t,-1,m];if(m>t&&(up?L[m]<=back:H[m]>=back))return[t,1,m]}
 return[t,0,-1]}
//</parity>
let histN=0,liveSet=[];
function applyLive(){ // Live-Sessions an D anhängen (vorherige Live-Einträge ersetzen)
 for(const a of ['days','mmt','scen','W','P'])D[a].length=histN;for(const k in D.T)D.T[k].length=histN;for(const k in D.R)D.R[k].length=histN;
 for(const s of liveSet)if(s.day)delete D.charts[s.day];
 liveSet=[];MF=Object.assign({},LV.mf);let prev=[LV.last[1],LV.last[2]],ext=LV.ext.slice();
 for(const d of liveDays()){const s=sessionFrom(d,prev,ext);liveSet.push(s);if(s.pending)break;
  D.days.push(s.day);D.mmt.push(s.mmt);D.scen.push(s.scen||'G');D.W.push(Math.round((s.ivb[0]-s.ivb[1])*10)/10);D.P.push(s.P);
  for(const k in D.T)D.T[k].push(s.T[k]??-1);for(const k in D.R)D.R[k].push(s.R[k]??null);
  D.charts[s.day]={o:s.o,src:s.src,scen:s.scen,lv:s.lv,c:s.c5,m1:s.m1,rx:s.rx,live:true,complete:s.complete,n:s.n};
  prev=s.ivb;if(s.complete)ext.push(s.ext)}
 reindex()}
function liveMax(d){const ch=D.charts[d];return ch&&ch.live&&!ch.complete?Math.max(15,ch.n):390}
const WSS={'Binance Perps':'wss://fstream.binance.com/ws/btcusdt@kline_1m','Binance Spot – Perp-Kurse nicht erreichbar':'wss://data-stream.binance.vision/ws/btcusdt@kline_1m'};
let ws=null,wsOk=false,wsFail=0,wsT=null,hdrT=0;
function connectWS(){if(!liveSrc||ws)return;try{ws=new WebSocket(WSS[liveSrc])}catch(e){ws=null;return}
 ws.onopen=()=>{wsOk=true;wsFail=0;header()};
 ws.onmessage=e=>{let k;try{k=JSON.parse(e.data).k}catch(_){return}if(!k)return;const v=[+k.o,+k.h,+k.l,+k.c];
  if(k.x){bars1[k.t]=v;if(S.form&&S.form.t<=k.t)S.form=null;clearTimeout(wsT);wsT=setTimeout(()=>refresh(false),150)}
  else{S.form={t:k.t,b:v};const now=Date.now();if(now-hdrT>500){hdrT=now;header();if(dom()>390&&S.M>=390){render();return}}if(!S.cut&&hasLive(S.day))drawSoon()}};
 ws.onclose=()=>{ws=null;wsOk=false;header();setTimeout(connectWS,Math.min(30000,1500*2**wsFail++))};
 ws.onerror=()=>{try{ws.close()}catch(_){}}}
function header(){const last=Math.max(0,...Object.keys(bars1).map(Number)),pend=liveSet.find(s=>s.pending);
 const px=S.form?' · '+fmt(S.form.b[3],1):'';
 $('live').innerHTML=liveSrc?`<span class='dotl${wsOk?'':' off'}'></span>${wsOk?'Live':'Abruf alle 60 s'} · ${liveSrc}${px}`+(pend?` · IVB der nächsten Session fertig um ${clock(pend.o,LV.ivb)}`:''):
  (liveErr?`Live nicht erreichbar (${liveErr}) – Stand der Historie`:'')}
async function refresh(doPull){const wasMax=S.M>=liveMax(S.day),last0=CH[CH.length-1],follow=wasMax&&S.day===last0,d0=dom();if(doPull)await pull();applyLive();fillDays();
 const last1=CH[CH.length-1];if(follow&&last1!==last0){setDay(last1);S.M=liveMax(last1)}
 const d1=dom();if(d0<=390&&d1>390&&S.day===CH[CH.length-1]){S.M=390;S.fit=true}
 const lm=liveMax(S.day);if(wasMax||S.M>lm)S.M=lm;mi.max=lm;mi.value=S.M;
 header();render();connectWS()}
let REM={};
async function loadRem(){if(INLINE)return;try{const r=await fetch('api/mmt',{cache:'no-store'});if(r.ok)REM=await r.json()}catch(e){}}
// Zahl aus der Eingabe: 52.170,5 · 52170,5 · 52170.5 · 52 170
function num(t){t=String(t).trim().replace(/\s/g,'');if(!t)return NaN;if(t.includes(','))t=t.replace(/\./g,'').replace(',','.');else if(/\.\d{3}$/.test(t)&&!/\.\d{1,2}$/.test(t))t=t.replace(/\./g,'');return +t}
function mmtForm(){const ch=D.charts[S.day],box=$('mmtbox');if(!ch){box.innerHTML='';return}
 const day=S.day,open=box.open,cur=REM[day]||store('mmt:'+day)||LV.ref[day]||(ch.src&&ch.src.startsWith('MMT')?ch.lv:{});
 box.innerHTML=`<summary>MMT-Werte für ${dayLabel(day)} ${REM[day]?'· gespeichert ✓':'eintragen'}</summary><p class='note'>Werte aus dem MMT-Indikator eintragen. Sie werden dauerhaft gespeichert, sind auf jedem Gerät sichtbar und fließen nachts in die Statistik ein.</p><div class='mf'>`+
  MK.map(k=>`<label>${D.style[k][0]}<input inputmode='decimal' autocomplete='off' data-k='${k}' value='${cur[k]!=null?String(cur[k]).replace('.',','):''}'></label>`).join('')+
  `</div><div class='grp'><button id='mmtsave'>Speichern</button><button id='mmtdel'>Löschen</button></div><p id='mmtmsg' class='note'></p>`;
 box.open=open;
 const msg=t=>$('mmtmsg').textContent=t;
 const vals=()=>{const v={};box.querySelectorAll('input').forEach(i=>{const x=num(i.value);if(isFinite(x)&&x>0)v[i.dataset.k]=x});return v};
 const call=async(method,body,q='')=>{for(let a=0;a<2;a++){let pin=store('pin');if(!pin){pin=prompt('PIN zum Speichern (in Cloudflare als Secret „PIN" hinterlegt):');if(!pin)return{status:0};store('pin',pin)}
   const r=await fetch('api/mmt'+q,{method,headers:{'content-type':'application/json','x-pin':pin},body:body?JSON.stringify(body):undefined});
   if(r.status===401){store('pin','');try{localStorage.removeItem('pin')}catch(e){}continue}
   let j={};try{j=await r.json()}catch(e){}return{status:r.status,j}}return{status:401,j:{error:'PIN falsch'}}};
 const after=()=>{applyLive();fillDays();render()};
 $('mmtsave').onclick=async()=>{const v=vals();if(!Object.keys(v).length)return msg('Keine Werte eingetragen.');
  const lv=ch.lv,full=Object.assign({},v);for(const k of ['ivb_high','ivb_mid','ivb_low','pd_ivb_high','pd_ivb_mid','pd_ivb_low'])if(lv[k]!=null&&full[k]==null)full[k]=Math.round(lv[k]*10)/10;
  store('mmt:'+day,v);msg('Speichere …');
  try{const r=await call('PUT',{day,values:full});
   if(r.status===200){REM[day]=r.j.values;box.querySelector('summary').textContent=`MMT-Werte für ${dayLabel(day)} · gespeichert ✓`;try{localStorage.removeItem('mmt:'+day)}catch(e){}after();
    $('mmtmsg').textContent=ch.live?'Gespeichert ✓ – gilt sofort, auf allen Geräten.':'Gespeichert ✓ – erscheint nach der nächsten Aktualisierung (spätestens heute Nacht).'}
   else{after();msg('Nur in diesem Browser gespeichert – '+((r.j&&r.j.error)||'Speichern abgebrochen')+'.')}}
  catch(e){after();msg('Nur in diesem Browser gespeichert – Speicher nicht erreichbar.')}};
 $('mmtdel').onclick=async()=>{if(!confirm('MMT-Werte für '+dayLabel(day)+' löschen?'))return;try{localStorage.removeItem('mmt:'+day)}catch(e){}
  try{const r=await call('DELETE',null,'?day='+day);if(r.status===200)delete REM[day]}catch(e){}after()}}

// Neue Version veröffentlicht (z. B. nach eingetragenen MMT-Werten)? Dann neu laden – nicht während einer Eingabe.
const BUILD='__BUILD__';
async function checkVersion(){if(INLINE||BUILD.startsWith('__'))return;const a=document.activeElement;if(a&&(a.tagName==='INPUT'||a.tagName==='TEXTAREA'))return;
 try{const r=await fetch('version.json',{cache:'no-store'});if(!r.ok)return;const v=(await r.json()).v;if(v&&v!==BUILD)location.reload()}catch(e){}}
function merge(p){const n0=D.days.length;D.days.push(...p.days);D.mmt.push(...p.mmt);D.W.push(...p.W);D.scen.push(...p.scen);D.P.push(...p.P);
 for(const k in p.T){(D.T[k]=D.T[k]||[]).push(...p.T[k])}for(const k in p.R){(D.R[k]=D.R[k]||[]).push(...p.R[k])}}
async function init(){
 try{const parts=INLINE?META.months.map(m=>INLINE[m]):await Promise.all(META.months.map(m=>fetch('data/'+m+'.json').then(r=>{if(!r.ok)throw Error(m+': HTTP '+r.status);return r.json()})));parts.forEach(merge)}
 catch(e){$('h1').textContent='Daten konnten nicht geladen werden ('+e.message+').';return}
 histN=D.days.length;reindex();fillDays();S.day=CH[CH.length-1];S.M=390;syncCtl();setDay(S.day);show(location.hash.slice(1));
 if(!INLINE){await loadRem();await refresh(true);mmtForm();const ld=CH.filter(d=>D.charts[d].live);if(ld.length&&S.day!==ld[ld.length-1]){S.M=390;setDay(ld[ld.length-1]);S.M=liveMax(S.day);mi.value=S.M;render()}
  connectWS();liveTimer=setInterval(()=>{if(!document.hidden){refresh(true);checkVersion()}},60000);document.addEventListener('visibilitychange',()=>{if(!document.hidden){refresh(true);checkVersion()}})}}
dstNote();init();
</script></body></html>"""

if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--site"]:
        main(Path(args[1]) if len(args) > 1 else ROOT / "site", site=True)
    else:
        main(Path(args[0]) if args else ROOT / "export" / "index.html")
