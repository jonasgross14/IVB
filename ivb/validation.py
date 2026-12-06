"""Abgleich der berechneten Levels mit Referenzwerten (z. B. aus MMT)."""
from __future__ import annotations

import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import ROOT, LevelParams
from .levels import compute_levels

REF_PATH = ROOT / "reference" / "mmt_reference.yaml"

LABELS = {
    "ivb_high": "IVB High", "ivb_mid": "IVB Mid", "ivb_low": "IVB Low",
    "prot_up": "PROT UP", "prot_dn": "PROT DN",
    "ext_avg_up": "EXT AVG UP", "ext_avg_dn": "EXT AVG DN",
    "std1_up": "STD-1 UP", "std1_dn": "STD-1 DN", "std2_up": "STD-2 UP", "std2_dn": "STD-2 DN",
    "std3_up": "STD-3 UP", "std3_dn": "STD-3 DN",
    "pd_ivb_high": "PD IVB High", "pd_ivb_mid": "PD IVB Mid", "pd_ivb_low": "PD IVB Low",
}
EXT_KEYS = ["ext_avg_up", "ext_avg_dn", "std1_up", "std1_dn", "std2_up", "std2_dn", "std3_up", "std3_dn"]


def load_reference(path: Path = REF_PATH) -> dict[pd.Timestamp, dict[str, float]]:
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {pd.Timestamp(k): {kk: vv for kk, vv in v.items() if vv is not None} for k, v in raw.items()}


def compare(levels: pd.DataFrame, ref: dict[pd.Timestamp, dict[str, float]]) -> pd.DataFrame:
    """Lange Tabelle: Datum, Level, Referenz, berechnet, Differenz."""
    rows = []
    for d, vals in sorted(ref.items()):
        have = d in levels.index
        for key, rv in vals.items():
            cv = float(levels.at[d, key]) if have and key in levels.columns else np.nan
            rows.append({"Session": d.date(), "Level": LABELS.get(key, key), "key": key,
                         "MMT": rv, "Berechnet": cv, "Diff $": cv - rv,
                         "Diff %": (cv - rv) / rv * 100 if rv else np.nan})
    return pd.DataFrame(rows)


def variant_scan(sessions: pd.DataFrame, ref: dict, base: LevelParams,
                 lookbacks: list[int] | None = None) -> pd.DataFrame:
    """Mittlere absolute Abweichung der EXT-Levels zur Referenz für verschiedene Varianten."""
    lookbacks = lookbacks or [base.lookback]
    rows = []
    for lb, unit, pool, zero, ddof in itertools.product(
            lookbacks, ["width", "dollar"], ["separate", "pooled"], [True, False], [1, 0]):
        p = replace(base, lookback=lb, ext_unit=unit, ext_pool=pool, ext_include_zero=zero, ext_ddof=ddof)
        lv = compute_levels(sessions, p)
        c = compare(lv, ref)
        c = c[c["key"].isin(EXT_KEYS)].dropna(subset=["Berechnet"])
        if c.empty:
            continue
        rel = (c["Diff $"].abs() / c["MMT"] * 100)
        rows.append({"Lookback": lb, "Einheit": "Breiten" if unit == "width" else "$",
                     "Seiten": "getrennt" if pool == "separate" else "gemeinsam",
                     "Nullen": "mit" if zero else "ohne", "ddof": ddof,
                     "Ø |Diff| $": c["Diff $"].abs().mean(), "Ø |Diff| %": rel.mean(),
                     "max |Diff| $": c["Diff $"].abs().max(), "Werte": len(c)})
    return pd.DataFrame(rows).sort_values("Ø |Diff| %").reset_index(drop=True)


# --------------------------------------------------------------------------- manuelle MMT-Werte

LADDER = ["ext_avg", "std1", "std2", "std3"]
HEADER = ('# Referenzwerte aus dem MMT-Indikator "IVB & Extension Levels v3.2.5"\n'
          "# (Session 9:30–16:00 New York: Winter 14:30–21:00 UTC, Sommer 13:30–20:00 UTC, Calibration Depth 10, Protection Reliability 80 %).\n"
          "# Abgelesen aus Screenshots bzw. in der App eingetragen. Nicht gezeichnete Levels fehlen.\n")


def mmt_factors(entry: dict[str, float], ivb_high: float, ivb_low: float) -> dict[str, float]:
    """Faktoren in IVB-Breiten aus (teilweisen) MMT-Werten eines Tages.

    MMT zeichnet PROT/EXT symmetrisch: eine Seite genügt.
    prot = Abstand PROT ↔ IVB-Rand, avg = EXT AVG ↔ IVB-Rand, std = Abstand zwischen zwei STD-Stufen.
    """
    w = ivb_high - ivb_low
    if not w or w <= 0:
        return {}
    out: dict[str, float] = {}
    for side, sign, edge in (("up", 1, ivb_high), ("dn", -1, ivb_low)):
        def dist(key):
            v = entry.get(f"{key}_{side}")
            return None if v is None else sign * (float(v) - edge) / w
        if "prot" not in out and dist("prot") is not None:
            out["prot"] = dist("prot")
        if "avg" not in out and dist("ext_avg") is not None:
            out["avg"] = dist("ext_avg")
        if "std" not in out:
            vals = [dist(k) for k in LADDER]
            for i in range(3):
                for j in range(i + 1, 4):
                    if vals[i] is not None and vals[j] is not None and "std" not in out:
                        out["std"] = (vals[j] - vals[i]) / (j - i)
    return out


def apply_mmt(levels: pd.DataFrame, ref: dict[pd.Timestamp, dict[str, float]]) -> pd.DataFrame:
    """Ersetzt PROT/EXT/STD durch MMT-Werte, wo welche eingetragen sind. Spalte ``level_src``."""
    df = levels.copy()
    df["level_src"] = "berechnet"
    for d, entry in ref.items():
        if d not in df.index:
            continue
        hi, lo = df.at[d, "ivb_high"], df.at[d, "ivb_low"]
        f = mmt_factors(entry, hi, lo)
        if not f:
            continue
        w = hi - lo
        if "prot" in f:
            df.at[d, "prot_up"], df.at[d, "prot_dn"] = hi + f["prot"] * w, lo - f["prot"] * w
        if "avg" in f:
            df.at[d, "ext_avg_up"], df.at[d, "ext_avg_dn"] = hi + f["avg"] * w, lo - f["avg"] * w
            if "std" in f:
                for k in (1, 2, 3):
                    df.at[d, f"std{k}_up"] = df.at[d, "ext_avg_up"] + k * f["std"] * w
                    df.at[d, f"std{k}_dn"] = df.at[d, "ext_avg_dn"] - k * f["std"] * w
        full = {"prot", "avg", "std"} <= f.keys()
        df.at[d, "level_src"] = "MMT" if full else "MMT (teilweise)"
    return carry_mmt(df, ref)


CARRY_DAYS = 3  # so lange gelten die letzten MMT-Faktoren als Schätzung für Tage ohne Eintrag


def last_factors(ref: dict[pd.Timestamp, dict[str, float]], levels: pd.DataFrame,
                 before: pd.Timestamp, days: int = CARRY_DAYS) -> dict[str, tuple[float, pd.Timestamp]]:
    """Jüngste MMT-Faktoren (je Faktor) aus den ``days`` Tagen vor ``before``."""
    out: dict[str, tuple[float, pd.Timestamp]] = {}
    for d in sorted((d for d in ref if before - pd.Timedelta(days=days) <= d < before), reverse=True):
        if d not in levels.index:
            continue
        for k, v in mmt_factors(ref[d], levels.at[d, "ivb_high"], levels.at[d, "ivb_low"]).items():
            out.setdefault(k, (v, d))
    return out


def carry_mmt(df: pd.DataFrame, ref: dict[pd.Timestamp, dict[str, float]]) -> pd.DataFrame:
    """Tage ohne MMT-Eintrag direkt nach MMT-Tagen: letzte MMT-Faktoren × eigene IVB-Breite.

    Im Test auf den MMT-Tagen ist das genauer als die eigene Formel (EXT AVG Ø 0,12 statt 0,25 Breiten),
    weil MMT seine Faktoren nur langsam ändert. Solche Tage zählen *nicht* als MMT-Sessions.
    """
    if not ref:
        return df
    lo_d, hi_d = min(ref), max(ref) + pd.Timedelta(days=CARRY_DAYS)
    for d in df.index[(df.index > lo_d) & (df.index <= hi_d)]:
        if d in ref:
            continue
        f = last_factors(ref, df, d)
        if not {"prot", "avg", "std"} <= f.keys():
            continue
        hi, lo = df.at[d, "ivb_high"], df.at[d, "ivb_low"]
        w = hi - lo
        if not w > 0:
            continue
        p, a, sd = f["prot"][0], f["avg"][0], f["std"][0]
        df.at[d, "prot_up"], df.at[d, "prot_dn"] = hi + p * w, lo - p * w
        df.at[d, "ext_avg_up"], df.at[d, "ext_avg_dn"] = hi + a * w, lo - a * w
        for k in (1, 2, 3):
            df.at[d, f"std{k}_up"] = hi + (a + k * sd) * w
            df.at[d, f"std{k}_dn"] = lo - (a + k * sd) * w
        df.at[d, "level_src"] = f"fortgeschrieben (MMT {max(x[1] for x in f.values()):%d.%m.})"
    return df


def save_entry(day, values: dict[str, float], path: Path = REF_PATH) -> None:
    """Trägt MMT-Werte eines Tages in die Referenzdatei ein (vorhandene Werte des Tages werden ergänzt)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    raw = {str(k): v for k, v in (raw or {}).items()}
    key = str(pd.Timestamp(day).date())
    cur = dict(raw.get(key) or {})
    cur.update({k: round(float(v), 1) for k, v in values.items() if v is not None})
    raw[key] = cur
    raw = dict(sorted(raw.items()))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")


def delete_entry(day, path: Path = REF_PATH) -> None:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = {str(k): v for k, v in raw.items() if str(k) != str(pd.Timestamp(day).date())}
    path.write_text(HEADER + yaml.safe_dump(dict(sorted(raw.items())), sort_keys=False), encoding="utf-8")
