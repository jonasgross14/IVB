"""Tests: Nacht-Pfade in bp ab Session-Close, Hoch/Tief der nächsten Session, Skala ohne Blick nach vorn."""
import numpy as np
import pandas as pd

from ivb import overnight as ON


def frame(days=30, open_min=870, length=390):
    ts = pd.date_range("2026-01-01", periods=days * 1440, freq="min", tz="UTC")
    c = np.full(len(ts), 100.0)
    # jede Nacht 1 % rauf (linear), in der nächsten Session wieder auf 100 zurück
    for d in range(days):
        a = d * 1440 + open_min + length
        if a + ON.NIGHT_MIN <= len(c):
            c[a:a + ON.NIGHT_MIN] = np.linspace(100, 101, ON.NIGHT_MIN)
    df = pd.DataFrame({"ts": ts, "open": c, "high": c + 0.05, "low": c - 0.05, "close": c})
    idx = pd.date_range("2026-01-01", periods=days, freq="D")
    sess = pd.DataFrame({"ivb_high": 100.05, "ivb_low": 99.95}, index=idx)
    return df, sess


def test_night_paths_in_bp_from_session_close():
    df, sess = frame()
    N = ON.nights(df, sess, 390, 15, lambda d: d.tz_localize('UTC') + pd.Timedelta(minutes=870))
    assert len(N) == 30 - 1 - ON.SCALE_N        # letzte Nacht ohne nächste Session, erste 20 ohne Skala
    p = N["p"].iloc[0]
    assert len(p) == ON.NSTEPS + 1 and p[0] == 0
    assert abs(p[-1] - 100) < 0.5               # +1 % bis zur Eröffnung
    assert abs(N["h"].iloc[0] - 5) < 0.1         # nächste Session wieder bei 100: Hoch 100,05 = +5 bp
    assert (N["scale"] > 0).all()


def test_scale_uses_only_earlier_nights():
    df, sess = frame()
    N = ON.nights(df, sess, 390, 15, lambda d: d.tz_localize('UTC') + pd.Timedelta(minutes=870))
    r = N["r"].iloc[0]
    assert np.isclose(N["scale"].iloc[0], r, rtol=0.05)   # alle Nächte gleich → Skala = eigene Spanne


def test_comparison_nights_same_session_type():
    N = pd.DataFrame({"we": [False, True, False, False, True, True, False]})
    assert list(ON._prev(N, 6, 2)) == [2, 3]     # Werktag: nur Werktags-Nächte davor
    assert list(ON._prev(N, 5, 5)) == [1, 4]     # Wochenende: nur Wochenend-Nächte davor
    df, sess = frame()
    N = ON.nights(df, sess, 390, 15, lambda d: d.tz_localize('UTC') + pd.Timedelta(minutes=870))
    assert (N["we"] == [(d + pd.Timedelta(days=1)).weekday() >= 5 for d in N.index]).all()
