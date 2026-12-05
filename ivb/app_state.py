"""Streamlit-Hilfen: gecachte Daten, gemeinsame Sidebar-Parameter, Daten-Update-Button."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st

from .config import LevelParams, ScenarioParams, SessionParams, data_dir, load_config
from . import data as D
from .levels import compute_levels
from .sessions import build_sessions, session_bounds, session_open_utc

PERSIST = "_persist"  # Parameter, die über Seitenwechsel erhalten bleiben


@st.cache_data(show_spinner=False)
def get_cfg() -> dict:
    return load_config()


@st.cache_data(show_spinner="Lade Historie …", max_entries=2)
def _load_hist(mtime: float) -> pd.DataFrame:
    return D.load_history(data_dir(get_cfg()))


def hist_version() -> float:
    p = D.parquet_path(data_dir(get_cfg()))
    return p.stat().st_mtime if p.exists() else 0.0


def load_hist() -> pd.DataFrame:
    return _load_hist(hist_version())


@st.cache_data(ttl=60, show_spinner=False, max_entries=4)
def _live(last_ts: pd.Timestamp | None, minute_key: str) -> tuple[pd.DataFrame, str | None]:
    cfg = get_cfg()
    if last_ts is None:
        return pd.DataFrame(columns=D.KEEP), "Keine Historie vorhanden."
    try:
        live = D.fetch_live(last_ts + pd.Timedelta(minutes=1), cfg["data"]["live_api"], cfg["data"]["symbol"])
        return live, None
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        if "451" in msg or "restricted location" in msg:
            msg = "Binance sperrt die Futures-API für diesen Standort (HTTP 451)"
        return pd.DataFrame(columns=D.KEEP), f"Live-API nicht erreichbar: {msg[:160]}"


def load_live(hist: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    last = hist["ts"].iloc[-1] if len(hist) else None
    key = pd.Timestamp.now(tz="UTC").floor("min").isoformat()
    return _live(last, key)


@st.cache_data(show_spinner="Berechne Sessions …", max_entries=8)
def _sessions_hist(hv: float, sp: SessionParams) -> pd.DataFrame:
    return build_sessions(load_hist(), sp)


def all_bars(hist: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    return D.merge_live(hist, live)


@st.cache_data(show_spinner=False, max_entries=16)
def _sessions_with_live(hv: float, live_last: str, sp: SessionParams, _bars: pd.DataFrame) -> pd.DataFrame:
    hs = _sessions_hist(hv, sp)
    if live_last == "" or hs.empty:
        return hs
    # nur die letzten Tage neu berechnen
    cut_day = hs.index[-1] - pd.Timedelta(days=1)
    start = session_open_utc(cut_day, sp) - pd.Timedelta(hours=2)
    recent = build_sessions(_bars[_bars["ts"] >= start], sp)
    recent = recent[recent.index >= cut_day]
    return pd.concat([hs[hs.index < cut_day], recent]).sort_index()


def sessions_and_levels(sp: SessionParams, lp: LevelParams, bars: pd.DataFrame,
                        live: pd.DataFrame) -> pd.DataFrame:
    live_last = live["ts"].iloc[-1].isoformat() if len(live) else ""
    s = _sessions_with_live(hist_version(), live_last, sp, bars)
    return _levels(hist_version(), live_last, sp, lp, s)


@st.cache_data(show_spinner=False, max_entries=32)
def _levels(hv: float, live_last: str, sp: SessionParams, lp: LevelParams, _s: pd.DataFrame) -> pd.DataFrame:
    return compute_levels(_s, lp)


# --------------------------------------------------------------------------- Sidebar

def _defaults() -> dict:
    cfg = get_cfg()
    sp, lp, sc = SessionParams.from_cfg(cfg), LevelParams.from_cfg(cfg), ScenarioParams.from_cfg(cfg)
    return {"sp": sp, "lp": lp, "sc": sc}


def _get(name: str):
    if PERSIST not in st.session_state:
        st.session_state[PERSIST] = _defaults()
    return st.session_state[PERSIST][name]


def _set(name: str, value) -> None:
    st.session_state[PERSIST][name] = value


def sidebar_params(show_scenario: bool = False) -> tuple[SessionParams, LevelParams, ScenarioParams]:
    """Gemeinsame Parameter-Regler. Startwerte aus config.yaml, Änderungen gelten seitenübergreifend."""
    sp, lp, sc = _get("sp"), _get("lp"), _get("sc")
    with st.sidebar.expander("⚙️ Definitionen", expanded=False):
        mode = st.radio("Session-Zeit", ["new_york", "fixed_utc"], index=0 if sp.mode == "new_york" else 1,
                        format_func=lambda m: "09:30–16:00 New York (DST auto)" if m == "new_york"
                        else f"fest {sp.fixed_utc_open}–{sp.fixed_utc_close} UTC (wie MMT)",
                        key="w_mode")
        wk = st.toggle("Nur Mo–Fr", value=sp.weekdays_only, key="w_wk")
        lb = st.slider("Lookback N (Sessions)", 3, 60, lp.lookback, key="w_lb")
        pf = st.slider("PROT-Faktor", 0.1, 1.5, float(lp.prot_factor), 0.05, key="w_pf")
        unit = st.radio("Extension-Einheit", ["width", "dollar"], index=0 if lp.ext_unit == "width" else 1,
                        format_func=lambda u: "IVB-Breiten" if u == "width" else "$", horizontal=True, key="w_unit")
        pool = st.radio("UP/DN-Statistik", ["separate", "pooled"], index=0 if lp.ext_pool == "separate" else 1,
                        format_func=lambda u: "je Seite" if u == "separate" else "gemeinsam",
                        horizontal=True, key="w_pool")
        zero = st.toggle("Sessions ohne Ausbruch zählen mit 0", value=lp.ext_include_zero, key="w_zero")
        ddof = st.radio("Standardabweichung", [1, 0], index=0 if lp.ext_ddof == 1 else 1,
                        format_func=lambda d: "Stichprobe (n−1)" if d == 1 else "Population (n)",
                        horizontal=True, key="w_ddof")
        st.toggle("MMT-Werte verwenden, wo eingetragen", value=_get_flag("mmt", True), key="w_mmt",
                  on_change=lambda: _set_flag("mmt", st.session_state["w_mmt"]),
                  help="PROT/EXT/STD aus reference/mmt_reference.yaml statt eigener Berechnung "
                       "(eintragen auf der Seite Validierung).")
        st.toggle("Nur Sessions mit MMT-Werten auswerten", value=_get_flag("mmt_only", True), key="w_mmt_only",
                  on_change=lambda: _set_flag("mmt_only", st.session_state["w_mmt_only"]),
                  help="Statistik, Backtest, Sessions und Vergleichsfälle nutzen nur Tage, deren Levels aus "
                       "MMT eingetragen sind – keine angenäherten Levels aus der Historie.")
        if show_scenario:
            k = st.slider("Akzeptanz: K 15m-Closes", 1, 6, sc.accept_bars, key="w_k")
            re_ = st.radio("Rücklauf in IVB", ["close_1m", "touch", "close_15m"],
                           index=["close_1m", "touch", "close_15m"].index(sc.reentry), key="w_re",
                           format_func={"close_1m": "1m-Close in IVB", "touch": "Berührung IVB-Rand",
                                        "close_15m": "15m-Close in IVB"}.get)
            sc = replace(sc, accept_bars=k, reentry=re_)
        if st.button("Auf config.yaml zurücksetzen"):
            st.session_state[PERSIST] = _defaults()
            for k_ in [k_ for k_ in st.session_state if str(k_).startswith("w_")]:
                del st.session_state[k_]
            st.rerun()
    sp = replace(sp, mode=mode, weekdays_only=wk)
    lp = replace(lp, lookback=lb, prot_factor=round(pf, 4), ext_unit=unit, ext_pool=pool,
                 ext_include_zero=zero, ext_ddof=ddof)
    _set("sp", sp), _set("lp", lp), _set("sc", sc)
    return sp, lp, sc


def _get_flag(name: str, default: bool) -> bool:
    return st.session_state.setdefault("_flags", {}).get(name, default)


def _set_flag(name: str, value: bool) -> None:
    st.session_state.setdefault("_flags", {})[name] = value


def use_mmt() -> bool:
    return _get_flag("mmt", True)


def levels_for_display(sp: SessionParams, lp: LevelParams, bars: pd.DataFrame,
                       live: pd.DataFrame) -> pd.DataFrame:
    """Berechnete Levels, an Tagen mit eingetragenen MMT-Werten durch diese ersetzt (falls aktiviert)."""
    from .validation import apply_mmt, load_reference
    lv = sessions_and_levels(sp, lp, bars, live)
    if use_mmt():
        return apply_mmt(lv, load_reference())
    out = lv.copy()
    out["level_src"] = "berechnet"
    return out


def data_panel() -> None:
    """Sidebar: Daten-Status und Button „Daten aktualisieren“."""
    cfg = get_cfg()
    root = data_dir(cfg)
    with st.sidebar.expander("🗄️ Daten", expanded=not D.parquet_path(root).exists()):
        hist = load_hist()
        if len(hist):
            st.caption(f"Historie: {hist['ts'].iloc[0]:%Y-%m-%d} – {hist['ts'].iloc[-1]:%Y-%m-%d %H:%M} UTC  "
                       f"({len(hist):,} Kerzen)")
        else:
            st.warning("Noch keine Daten. Bitte „Daten aktualisieren“ klicken (erster Lauf: einige Minuten).")
        if st.button("🔄 Daten aktualisieren", width="stretch"):
            box = st.empty()
            with st.spinner("Lade fehlende Dateien …"):
                rep = D.update_history(root, cfg["data"]["symbol"], cfg["data"]["start_month"],
                                       cfg["data"]["verify_checksum"], progress=lambda m: box.caption(m))
            box.empty()
            st.cache_data.clear()
            st.session_state["_last_update"] = rep
            st.rerun()
        rep = st.session_state.get("_last_update")
        if rep is not None:
            st.success(f"{len(rep.downloaded)} Datei(en) neu geladen.")
            if rep.errors:
                st.error("Fehler: " + "; ".join(rep.errors[:5]))
        if len(hist):
            q = _quality(hist_version())
            if q["duplicates"] == 0 and len(q["gaps"]) == 0:
                st.caption("✅ Keine Lücken, keine doppelten Zeitstempel.")
            else:
                st.warning(f"{q['duplicates']} Duplikate, {len(q['gaps'])} Lücken "
                           f"({q['missing_total']} fehlende Minuten).")
                st.dataframe(q["gaps"].sort_values("fehlende_minuten", ascending=False).head(50),
                             hide_index=True, width="stretch")


@st.cache_data(show_spinner=False)
def _quality(hv: float) -> dict:
    return D.quality_report(load_hist())


def page_setup(title: str, icon: str = "📈") -> None:
    st.set_page_config(page_title=f"IVB · {title}", page_icon=icon, layout="wide")
    st.markdown(
        """<style>
        .block-container {padding-top: 2.6rem; padding-bottom: 1rem; max-width: 1600px;}
        [data-testid="stMetricValue"] {font-size: 1.35rem;}
        .warn-small {color:#FFB74D; font-weight:600;}
        </style>""", unsafe_allow_html=True)


WOCHENTAGE = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]


def fmt_day(d) -> str:
    d = pd.Timestamp(d)
    return f"{WOCHENTAGE[d.weekday()]} {d:%d.%m.%Y}"


def display_tz() -> str:
    return get_cfg().get("display", {}).get("tz", "UTC")


def session_tz_and_len(sp: SessionParams) -> tuple[str, int]:
    tz, _, length = session_bounds(sp)
    return tz, length


# --------------------------------------------------------------------------- Ereignisse / Szenarien

@st.cache_data(show_spinner="Baue Minuten-Matrizen …", max_entries=4)
def _matrices(hv: float, live_last: str, sp: SessionParams, _bars: pd.DataFrame, _days: pd.DatetimeIndex):
    from .scenarios import build_matrices
    return build_matrices(_bars, sp, _days)


def _ref_version() -> float:
    from .validation import REF_PATH
    return REF_PATH.stat().st_mtime if REF_PATH.exists() else 0.0


@st.cache_data(show_spinner="Berechne Ereignisse und Szenarien …", max_entries=16)
def _events(hv: float, live_last: str, rv: float, mmt: bool, sp: SessionParams, lp: LevelParams,
            sc: ScenarioParams, _lv: pd.DataFrame, _bars: pd.DataFrame):
    from .scenarios import session_events
    mx = _matrices(hv, live_last, sp, _bars, _lv.index)
    return session_events(mx, _lv, sc, sp.ivb_minutes)


def analysis(sp: SessionParams, lp: LevelParams, sc: ScenarioParams, bars: pd.DataFrame,
             live: pd.DataFrame):
    """(Levels inkl. MMT-Werten, Ereignis-Tabelle, Minuten-Matrizen) – gecacht."""
    live_last = live["ts"].iloc[-1].isoformat() if len(live) else ""
    lv = levels_for_display(sp, lp, bars, live)
    ev = _events(hist_version(), live_last, _ref_version(), use_mmt(), sp, lp, sc, lv, bars)
    mx = _matrices(hist_version(), live_last, sp, bars, lv.index)
    return lv, ev, mx


def stats_params() -> dict:
    return get_cfg().get("stats", {"min_cases": 30, "confluence_usd": 150})


def mmt_only() -> bool:
    return _get_flag("mmt_only", True)


def basis(lv: pd.DataFrame, ev: pd.DataFrame) -> pd.DatetimeIndex:
    """Sessions, die in Auswertungen eingehen: abgeschlossen und – falls „nur MMT“ – mit MMT-Levels."""
    ok = ev["complete"].to_numpy(bool) & lv["prot_up"].reindex(ev.index).notna().to_numpy()
    if mmt_only():
        src = lv["level_src"].reindex(ev.index).astype(str) if "level_src" in lv else pd.Series("", index=ev.index)
        ok &= src.str.startswith("MMT").to_numpy()
    else:
        ok &= lv["ext_avg_up"].reindex(ev.index).notna().to_numpy()
    return ev.index[ok]


def basis_caption(idx: pd.DatetimeIndex) -> str:
    if len(idx) == 0:
        return "Keine Sessions in der Datenbasis."
    what = "Sessions mit MMT-Werten" if mmt_only() else "Sessions der Historie (Levels teils angenähert)"
    return f"Datenbasis: {len(idx)} {what} ({idx.min():%d.%m.%Y} – {idx.max():%d.%m.%Y})"


def fmt_table(df: pd.DataFrame, fmts: dict[str, str]) -> pd.DataFrame:
    """Zahlen als Text formatieren (fehlende Werte als „–“)."""
    out = df.copy()
    for c, f in fmts.items():
        if c in out:
            out[c] = [("–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f.format(v))
                      for v in out[c]]
    return out
