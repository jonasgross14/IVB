"""Daten: Download von data.binance.vision (Monats-/Tagesdateien), Live-Klines über die
Futures-API, Konsolidierung in eine Parquet-Datei, Prüfung auf Lücken/Duplikate.

Alle Zeitstempel sind UTC (Spalte ``ts`` = Open-Zeit der 1m-Kerze, tz-aware UTC).
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests

BASE = "https://data.binance.vision/data/futures/um"
COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
           "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
KEEP = ["ts", "open", "high", "low", "close", "volume", "taker_buy_volume"]
PARQUET_NAME = "klines_1m.parquet"
MANIFEST_NAME = "manifest.json"
HTTP_TIMEOUT = 60

Progress = Callable[[str], None]


def _noop(_: str) -> None:
    pass


@dataclass
class UpdateReport:
    downloaded: list[str] = field(default_factory=list)
    skipped_missing: list[str] = field(default_factory=list)   # (noch) nicht veröffentlicht
    errors: list[str] = field(default_factory=list)
    rows: int = 0
    first: pd.Timestamp | None = None
    last: pd.Timestamp | None = None


# --------------------------------------------------------------------------- Pfade

def raw_dir(root: Path) -> Path:
    return root / "raw"


def parquet_path(root: Path) -> Path:
    return root / PARQUET_NAME


def _monthly_name(symbol: str, y: int, m: int) -> str:
    return f"{symbol}-1m-{y:04d}-{m:02d}.zip"


def _daily_name(symbol: str, d: date) -> str:
    return f"{symbol}-1m-{d.isoformat()}.zip"


def _monthly_url(symbol: str, name: str) -> str:
    return f"{BASE}/monthly/klines/{symbol}/1m/{name}"


def _daily_url(symbol: str, name: str) -> str:
    return f"{BASE}/daily/klines/{symbol}/1m/{name}"


# --------------------------------------------------------------------------- Download

def _download(url: str, dest: Path, verify_checksum: bool, session: requests.Session) -> bool:
    """Lädt eine Datei. True = vorhanden/geladen, False = 404 (nicht veröffentlicht)."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    r = session.get(url, timeout=HTTP_TIMEOUT)
    if r.status_code == 404:
        return False
    r.raise_for_status()
    content = r.content
    if verify_checksum:
        c = session.get(url + ".CHECKSUM", timeout=HTTP_TIMEOUT)
        if c.status_code == 200:
            expected = c.text.split()[0].strip().lower()
            got = hashlib.sha256(content).hexdigest()
            if expected != got:
                raise ValueError(f"Checksumme falsch für {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(content)
    tmp.replace(dest)
    return True


def parse_zip(path: Path) -> pd.DataFrame:
    """Liest eine Binance-Kline-ZIP (mit oder ohne Kopfzeile) in das interne Format."""
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        raw = z.read(name)
    first_line = raw.split(b"\n", 1)[0]
    has_header = not first_line[:1].isdigit()
    df = pd.read_csv(io.BytesIO(raw), header=None, names=COLUMNS, skiprows=1 if has_header else 0)
    return _normalize(df)


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    ot = pd.to_numeric(df["open_time"], errors="coerce")
    # Einige neuere Dateien liefern Mikrosekunden statt Millisekunden.
    unit = np.where(ot > 1e14, "us", "ms")
    ts = pd.to_datetime(np.where(unit == "us", ot // 1000, ot), unit="ms", utc=True)
    out = pd.DataFrame({
        "ts": ts,
        "open": pd.to_numeric(df["open"], errors="coerce"),
        "high": pd.to_numeric(df["high"], errors="coerce"),
        "low": pd.to_numeric(df["low"], errors="coerce"),
        "close": pd.to_numeric(df["close"], errors="coerce"),
        "volume": pd.to_numeric(df["volume"], errors="coerce"),
        "taker_buy_volume": pd.to_numeric(df["taker_buy_volume"], errors="coerce"),
    })
    out = out.dropna(subset=["ts", "open", "high", "low", "close"])
    out["ts"] = out["ts"].dt.floor("min")
    return out[KEEP]


def _months(start: str, end_exclusive: date) -> list[tuple[int, int]]:
    y, m = (int(x) for x in start.split("-"))
    res = []
    while date(y, m, 1) < date(end_exclusive.year, end_exclusive.month, 1):
        res.append((y, m))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return res


def update_history(root: Path, symbol: str = "BTCUSDT", start_month: str = "2020-01",
                   verify_checksum: bool = True, today: date | None = None,
                   progress: Progress = _noop) -> UpdateReport:
    """Lädt fehlende Monats-/Tagesdateien und baut die Parquet-Datei inkrementell neu.

    * Abgeschlossene Monate: Monatsdatei. Ist sie noch nicht veröffentlicht, Tagesdateien.
    * Laufender Monat: Tagesdateien bis gestern (UTC).
    * Bereits geladene ZIPs werden nicht erneut geladen; bereits eingelesene ZIPs nicht erneut geparst.
    """
    today = today or datetime.now(timezone.utc).date()
    rep = UpdateReport()
    rd = raw_dir(root)
    (rd / "monthly").mkdir(parents=True, exist_ok=True)
    (rd / "daily").mkdir(parents=True, exist_ok=True)
    http = requests.Session()

    wanted: list[Path] = []
    for (y, m) in _months(start_month, today):
        name = _monthly_name(symbol, y, m)
        dest = rd / "monthly" / name
        try:
            existed = dest.exists()
            ok = _download(_monthly_url(symbol, name), dest, verify_checksum, http)
        except Exception as e:  # noqa: BLE001
            rep.errors.append(f"{name}: {e}")
            continue
        if ok:
            if not existed:
                rep.downloaded.append(name)
                progress(f"geladen: {name}")
            wanted.append(dest)
        else:
            # Monatsdatei noch nicht da -> Tage des Monats
            d = date(y, m, 1)
            while d.month == m and d < today:
                wanted += _get_daily(rd, symbol, d, verify_checksum, http, rep, progress)
                d += timedelta(days=1)
    # laufender Monat
    d = date(today.year, today.month, 1)
    while d < today:
        wanted += _get_daily(rd, symbol, d, verify_checksum, http, rep, progress)
        d += timedelta(days=1)

    df = _consolidate(root, wanted, progress)
    rep.rows = len(df)
    if len(df):
        rep.first, rep.last = df["ts"].iloc[0], df["ts"].iloc[-1]
    return rep


def _get_daily(rd: Path, symbol: str, d: date, verify: bool, http: requests.Session,
               rep: UpdateReport, progress: Progress) -> list[Path]:
    name = _daily_name(symbol, d)
    dest = rd / "daily" / name
    try:
        existed = dest.exists()
        ok = _download(_daily_url(symbol, name), dest, verify, http)
    except Exception as e:  # noqa: BLE001
        rep.errors.append(f"{name}: {e}")
        return []
    if not ok:
        rep.skipped_missing.append(name)
        return []
    if not existed:
        rep.downloaded.append(name)
        progress(f"geladen: {name}")
    return [dest]


def _consolidate(root: Path, files: list[Path], progress: Progress) -> pd.DataFrame:
    pq = parquet_path(root)
    man_path = root / MANIFEST_NAME
    manifest = json.loads(man_path.read_text()) if man_path.exists() and pq.exists() else {"files": []}
    done = set(manifest["files"])
    new = [f for f in files if f.name not in done]
    base = pd.read_parquet(pq) if pq.exists() and done else pd.DataFrame(columns=KEEP)
    if not new:
        return base
    parts = [base] if len(base) else []
    for i, f in enumerate(new):
        if i % 12 == 0:
            progress(f"einlesen {i + 1}/{len(new)}: {f.name}")
        parts.append(parse_zip(f))
    df = pd.concat(parts, ignore_index=True)
    df = clean(df)
    df.to_parquet(pq, index=False)
    manifest["files"] = sorted(done | {f.name for f in new})
    man_path.write_text(json.dumps(manifest))
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Sortiert und entfernt doppelte Zeitstempel (letzter Eintrag gewinnt)."""
    df = df.sort_values("ts", kind="stable")
    df = df.drop_duplicates("ts", keep="last").reset_index(drop=True)
    return df


def load_history(root: Path) -> pd.DataFrame:
    pq = parquet_path(root)
    if not pq.exists():
        return pd.DataFrame(columns=KEEP)
    return pd.read_parquet(pq)


# --------------------------------------------------------------------------- Live-API

def fetch_live(start: pd.Timestamp, api_url: str, symbol: str = "BTCUSDT",
               now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Holt 1m-Klines ab ``start`` (inkl.) bis jetzt über die öffentliche Futures-API.

    Die noch laufende (unbestätigte) Kerze wird verworfen.
    """
    now = now or pd.Timestamp.now(tz="UTC")
    out = []
    cur = int(start.timestamp() * 1000)
    http = requests.Session()
    for _ in range(20):  # max. 20 × 1500 Minuten
        r = http.get(api_url, params={"symbol": symbol, "interval": "1m", "startTime": cur, "limit": 1500},
                     timeout=20)
        r.raise_for_status()
        rows = r.json()
        if not isinstance(rows, list) or not rows:
            break
        out.extend(rows)
        last_open = rows[-1][0]
        if len(rows) < 1500:
            break
        cur = last_open + 60_000
    if not out:
        return pd.DataFrame(columns=KEEP)
    df = pd.DataFrame(out, columns=COLUMNS)
    df = _normalize(df)
    df = df[df["ts"] + pd.Timedelta(minutes=1) <= now]  # nur abgeschlossene Kerzen
    return clean(df)


def merge_live(hist: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    if live is None or not len(live):
        return hist
    return clean(pd.concat([hist, live], ignore_index=True))


# --------------------------------------------------------------------------- Qualität

def quality_report(df: pd.DataFrame) -> dict:
    """Prüft auf doppelte Zeitstempel und fehlende Minuten."""
    if not len(df):
        return {"rows": 0, "duplicates": 0, "gaps": pd.DataFrame(columns=["von", "bis", "fehlende_minuten"])}
    ts = df["ts"]
    dups = int(ts.duplicated().sum())
    s = ts.drop_duplicates().sort_values()
    diff = s.diff()
    mask = diff > pd.Timedelta(minutes=1)
    gaps = pd.DataFrame({
        "von": (s.shift(1)[mask] + pd.Timedelta(minutes=1)).values,
        "bis": (s[mask] - pd.Timedelta(minutes=1)).values,
        "fehlende_minuten": ((diff[mask] / pd.Timedelta(minutes=1)) - 1).astype(int).values,
    })
    expected = int((s.iloc[-1] - s.iloc[0]) / pd.Timedelta(minutes=1)) + 1
    return {"rows": len(df), "duplicates": dups, "gaps": gaps, "expected": expected,
            "missing_total": int(gaps["fehlende_minuten"].sum()) if len(gaps) else 0,
            "first": s.iloc[0], "last": s.iloc[-1]}
