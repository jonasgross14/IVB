"""Tests: Zeitzone/Sommerzeit, IVB-Berechnung, Extensions, Level ohne Look-ahead, Datenprüfung."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ivb.config import LevelParams, SessionParams  # noqa: E402
from ivb.data import clean, quality_report  # noqa: E402
from ivb.levels import compute_levels  # noqa: E402
from ivb.sessions import build_sessions, session_open_utc, tag_session_minutes  # noqa: E402

NY = SessionParams()  # 09:30–16:00 America/New_York
UTC_FIXED = SessionParams(mode="fixed_utc")


def make_bars(start: str, end: str, price: float = 100.0) -> pd.DataFrame:
    ts = pd.date_range(start, end, freq="1min", tz="UTC", inclusive="left")
    return pd.DataFrame({"ts": ts, "open": price, "high": price + 0.5, "low": price - 0.5,
                         "close": price, "volume": 1.0, "taker_buy_volume": 0.5})


# ------------------------------------------------------------------ Zeitzone / Sommerzeit

def test_session_open_winter_and_summer():
    assert session_open_utc("2026-01-15", NY) == pd.Timestamp("2026-01-15 14:30", tz="UTC")  # EST
    assert session_open_utc("2026-07-15", NY) == pd.Timestamp("2026-07-15 13:30", tz="UTC")  # EDT


def test_dst_transition_days_2026():
    # US-Umstellung 2026: 8. März (Beginn EDT), 1. Nov. (Ende EDT)
    assert session_open_utc("2026-03-06", NY) == pd.Timestamp("2026-03-06 14:30", tz="UTC")
    assert session_open_utc("2026-03-09", NY) == pd.Timestamp("2026-03-09 13:30", tz="UTC")
    assert session_open_utc("2026-10-30", NY) == pd.Timestamp("2026-10-30 13:30", tz="UTC")
    assert session_open_utc("2026-11-02", NY) == pd.Timestamp("2026-11-02 14:30", tz="UTC")


def test_europe_us_dst_gap_week():
    # Zwischen US- und EU-Umstellung (März 2026: 8.–29.) liegt NY-Open bei 13:30 UTC = 14:30 Berlin
    o = session_open_utc("2026-03-16", NY)
    assert o == pd.Timestamp("2026-03-16 13:30", tz="UTC")
    assert o.tz_convert("Europe/Berlin").hour == 14


def test_fixed_utc_ignores_dst():
    assert session_open_utc("2026-07-15", UTC_FIXED) == pd.Timestamp("2026-07-15 14:30", tz="UTC")


def test_session_minutes_cover_390_bars_in_summer_and_winter():
    for day in ["2026-01-15", "2026-07-15"]:
        bars = make_bars(f"{day} 00:00", f"{day} 23:59")
        s = tag_session_minutes(bars, NY)
        assert len(s) == 390
        assert s["m"].min() == 0 and s["m"].max() == 389
        first = s.iloc[0]["ts"].tz_convert("America/New_York")
        last = s.iloc[-1]["ts"].tz_convert("America/New_York")
        assert (first.hour, first.minute) == (9, 30)
        assert (last.hour, last.minute) == (15, 59)


def test_weekdays_only_filter():
    bars = make_bars("2026-11-27 00:00", "2026-12-01 00:00")  # Fr, Sa, So, Mo
    all_days = build_sessions(bars, NY)
    wd = build_sessions(bars, SessionParams(weekdays_only=True))
    assert len(all_days) == 4
    assert [d.weekday() for d in wd.index] == [4, 0]


# ------------------------------------------------------------------ IVB

def _session_with_path(day: str, sp: SessionParams, ivb_hi: float, ivb_lo: float,
                       post: list[tuple[int, float, float]]) -> pd.DataFrame:
    """Baut eine Session: IVB-Minuten mit Range [ivb_lo, ivb_hi], danach flach bei Mitte,
    plus einzelne Minuten (m, high, low) nach Vorgabe."""
    o = session_open_utc(day, sp)
    ts = pd.date_range(o - pd.Timedelta(minutes=30), o + pd.Timedelta(minutes=420), freq="1min")
    mid = (ivb_hi + ivb_lo) / 2
    df = pd.DataFrame({"ts": ts, "open": mid, "high": mid + 1, "low": mid - 1, "close": mid,
                       "volume": 1.0, "taker_buy_volume": 0.5})
    m = ((df["ts"] - o) / pd.Timedelta(minutes=1)).astype(int)
    df.loc[m == 3, "high"] = ivb_hi
    df.loc[m == 11, "low"] = ivb_lo
    # Ausreißer vor Session-Open und nach IVB-Ende dürfen die IVB nicht beeinflussen
    df.loc[m == -1, "high"] = ivb_hi + 500
    df.loc[m == 15, "high"] = ivb_hi + 0  # erste Minute nach IVB
    for mm, h, l in post:
        df.loc[m == mm, "high"] = h
        df.loc[m == mm, "low"] = l
    return df


def test_ivb_uses_first_15_minutes_only():
    df = _session_with_path("2026-12-03", NY, 110, 90, post=[(15, 130, 99), (200, 101, 60)])
    s = build_sessions(df, NY).iloc[0]
    assert s["ivb_high"] == 110 and s["ivb_low"] == 90
    assert s["ivb_mid"] == 100 and s["ivb_width"] == 20
    assert s["ivb_n"] == 15
    # Extensions ab IVB-Ende bis Session-Ende
    assert s["ext_up_usd"] == 20 and s["ext_up_w"] == 1.0
    assert s["ext_dn_usd"] == 30 and s["ext_dn_w"] == 1.5
    assert s["post_high_m"] == 15 and s["post_low_m"] == 200


def test_extension_zero_and_ignores_after_close():
    df = _session_with_path("2026-12-03", NY, 110, 90, post=[(395, 200, 0)])  # nach 16:00
    s = build_sessions(df, NY).iloc[0]
    assert s["ext_up_usd"] == 0 and s["ext_dn_usd"] == 0


def test_ivb_in_summer_uses_1330_utc():
    o = session_open_utc("2026-07-15", NY)
    df = _session_with_path("2026-07-15", NY, 110, 90, post=[])
    # Spike um 14:30 UTC (= 1h nach Open in EDT) darf nicht in die IVB
    df.loc[df["ts"] == o + pd.Timedelta(hours=1), "high"] = 999
    s = build_sessions(df, NY).iloc[0]
    assert s["ivb_high"] == 110
    assert s["ext_up_usd"] == 889


# ------------------------------------------------------------------ Levels / kein Look-ahead

def _synthetic_sessions(n: int = 30, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="D")
    hi = 100 + rng.uniform(5, 15, n)
    lo = 100 - rng.uniform(5, 15, n)
    df = pd.DataFrame({"ivb_high": hi, "ivb_low": lo}, index=idx)
    df["ivb_mid"] = (hi + lo) / 2
    df["ivb_width"] = hi - lo
    df["ivb_width_pct"] = df["ivb_width"] / df["ivb_mid"] * 100
    df["ext_up_w"] = np.where(rng.random(n) < 0.3, 0.0, rng.uniform(0, 3, n))
    df["ext_dn_w"] = np.where(rng.random(n) < 0.3, 0.0, rng.uniform(0, 3, n))
    df["ext_up_usd"] = df["ext_up_w"] * df["ivb_width"]
    df["ext_dn_usd"] = df["ext_dn_w"] * df["ivb_width"]
    df["complete"] = True
    df.index.name = "session"
    return df


@pytest.mark.parametrize("pool", ["separate", "pooled"])
@pytest.mark.parametrize("zero", [True, False])
@pytest.mark.parametrize("ddof", [0, 1])
def test_ext_levels_match_manual_calc(pool, zero, ddof):
    s = _synthetic_sessions()
    p = LevelParams(lookback=10, ext_pool=pool, ext_include_zero=zero, ext_ddof=ddof)
    lv = compute_levels(s, p)
    i = 20
    prev = s.iloc[i - 10:i]
    up, dn = prev["ext_up_w"].to_numpy(), prev["ext_dn_w"].to_numpy()
    if not zero:
        up, dn = up[up > 0], dn[dn > 0]
    if pool == "pooled":
        up = dn = np.r_[up, dn]
    row = lv.iloc[i]
    w = row["ivb_width"]
    assert row["ext_avg_up"] == pytest.approx(row["ivb_high"] + up.mean() * w)
    assert row["ext_avg_dn"] == pytest.approx(row["ivb_low"] - dn.mean() * w)
    assert row["std2_up"] == pytest.approx(row["ext_avg_up"] + 2 * up.std(ddof=ddof) * w)
    assert row["std3_dn"] == pytest.approx(row["ext_avg_dn"] - 3 * dn.std(ddof=ddof) * w)
    assert row["prot_up"] == pytest.approx(row["ivb_high"] + 0.5 * w)


def test_levels_have_no_lookahead():
    s = _synthetic_sessions()
    p = LevelParams(lookback=10)
    a = compute_levels(s, p)
    s2 = s.copy()
    # Zukunft verändern: Session 20 und alles danach
    s2.iloc[20:, s2.columns.get_loc("ext_up_w")] = 99.0
    s2.iloc[20:, s2.columns.get_loc("ext_dn_w")] = 99.0
    b = compute_levels(s2, p)
    cols = ["ext_avg_up", "ext_avg_dn", "std1_up", "std3_dn"]
    pd.testing.assert_frame_equal(a[cols].iloc[:21], b[cols].iloc[:21])  # Session 20 selbst unverändert
    assert not np.allclose(a["ext_avg_up"].iloc[21], b["ext_avg_up"].iloc[21])


def test_first_sessions_without_full_history_are_nan():
    lv = compute_levels(_synthetic_sessions(), LevelParams(lookback=10))
    assert lv["ext_avg_up"].iloc[:10].isna().all()
    assert lv["ext_avg_up"].iloc[10:].notna().all()


def test_incomplete_session_excluded_from_stats():
    s = _synthetic_sessions()
    s.iloc[15, s.columns.get_loc("complete")] = False
    s.iloc[15, s.columns.get_loc("ext_up_w")] = 1000.0
    lv = compute_levels(s, LevelParams(lookback=10))
    assert lv["ext_avg_up"].iloc[16:].lt(100 + 15 + 1000 * 0.1).all()
    # Session 16 nutzt die 10 abgeschlossenen Sessions 5..14 (ohne 15)
    prev = s.drop(s.index[15]).iloc[5:15]
    assert lv["avg_up"].iloc[16] == pytest.approx(prev["ext_up_w"].mean())


def test_pd_ivb_and_position():
    s = _synthetic_sessions(3)
    s.iloc[1, s.columns.get_loc("ivb_low")] = 200
    s.iloc[1, s.columns.get_loc("ivb_high")] = 210
    lv = compute_levels(s, LevelParams(lookback=2))
    assert lv["pd_ivb_high"].iloc[1] == s["ivb_high"].iloc[0]
    assert lv["pd_position"].iloc[1] == "darüber"
    assert lv["pd_position"].iloc[2] == "darunter"
    assert pd.isna(lv["pd_position"].iloc[0])


def test_width_percentile_uses_only_past():
    s = _synthetic_sessions(5)
    s["ivb_width_pct"] = [1.0, 2.0, 3.0, 0.5, 10.0]
    lv = compute_levels(s, LevelParams(lookback=2))
    assert np.isnan(lv["width_pctile"].iloc[0])
    assert lv["width_pctile"].iloc[1] == 100.0
    assert lv["width_pctile"].iloc[3] == 0.0
    assert lv["width_pctile"].iloc[4] == 100.0


# ------------------------------------------------------------------ Datenqualität

def test_quality_report_finds_gaps_and_duplicates():
    df = make_bars("2026-01-01 00:00", "2026-01-01 01:00")
    df = df.drop(index=[10, 11, 12])
    df = pd.concat([df, df.iloc[[5]]])
    q = quality_report(df)
    assert q["duplicates"] == 1
    assert len(q["gaps"]) == 1 and q["gaps"]["fehlende_minuten"].iloc[0] == 3
    c = clean(df)
    assert c["ts"].is_unique and c["ts"].is_monotonic_increasing
