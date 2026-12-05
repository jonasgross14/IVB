"""Tests: Ausbruch, Rückkehr, Gegenseite, Close-Lage und Wendepunkte in IVB-Koordinaten."""
import numpy as np
import pandas as pd

from ivb import probability as PB
from ivb.scenarios import Matrices

L = 390
DAY = pd.Timestamp("2026-12-01")


def mx(points, spread=0.05):
    m, p = zip(*points)
    c = np.interp(np.arange(L), m, p)[None, :]
    o = np.concatenate([c[:, :1], c[:, :-1]], axis=1)
    return Matrices(pd.DatetimeIndex([DAY]), o, np.maximum(o, c) + spread, np.minimum(o, c) - spread, c)


HI, LO = np.array([110.0]), np.array([100.0])


def test_breakout_up_return_and_opposite_side():
    # raus oben bis 1,5 Breiten, zurück in die IVB, dann unten durch, Close unter der IVB
    m = mx([(0, 105), (14, 105), (40, 125), (80, 105), (150, 95), (389, 96)], spread=0)
    r = PB.session_paths(m, HI, LO).iloc[0]
    assert r["side"] == "oben" and r["returned"] and r["opp"]
    assert abs(r["depth"] - 1.5) < 0.02 and abs(r["ext"] - 1.5) < 0.02
    assert r["close"] == "Gegenseite"
    assert not r["again"]


def test_no_return_close_beyond_breakout_side():
    m = mx([(0, 105), (14, 105), (60, 92), (389, 80)])
    r = PB.session_paths(m, HI, LO).iloc[0]
    assert r["side"] == "unten" and not r["returned"] and not r["opp"]
    assert r["close"] == "Ausbruchsseite" and abs(r["ext"] - 2.0) < 0.02


def test_no_breakout():
    m = mx([(0, 105), (389, 105)])
    assert PB.session_paths(m, HI, LO).iloc[0]["side"] == "keiner"


def test_pivots_in_ivb_coordinates():
    # Hoch bei 125 (= 2,5 Breiten über Low), Tief bei 95 (= −0,5), danach Anstieg
    m = mx([(0, 105), (14, 105), (60, 125), (150, 95), (389, 115)], spread=0)
    pv = PB.pivots(m, HI, LO, rev=0.5, rev_pct=0)[0]
    assert np.allclose(pv, [2.5, -0.5], atol=0.01)


def test_pivot_before_ivb_end_not_counted():
    # Tief in der IVB (Minute 5), danach nur Anstieg: kein Wendepunkt ab IVB-Ende
    m = mx([(0, 105), (5, 100), (14, 106), (389, 130)], spread=0)
    assert len(PB.pivots(m, HI, LO, rev=0.5, rev_pct=0)[0]) == 0


def test_after_depth_counts_only_sessions_that_got_that_far():
    p = pd.DataFrame({"side": ["oben", "oben", "unten"], "returned": [True, False, False],
                      "depth": [0.3, 1.2, 2.5], "ext": [0.3, 1.2, 3.6], "opp": [True, False, False],
                      "close": ["Gegenseite", "IVB", "Ausbruchsseite"]})
    t = PB.after_depth(p).set_index("x")
    assert t.loc[0.0, "n"] == 3 and t.loc[1.0, "n"] == 2 and t.loc[2.0, "n"] == 1
    assert t.loc[1.0, "Rückkehr in die IVB"] == 0 and t.loc[2.0, "1 Breite weiter"] == 1


def test_live_states_follow_the_session():
    # raus nach oben ab Minute 20, zurück in der IVB ab ~Minute 60, danach unten durch, Close unter der IVB
    m = mx([(0, 105), (14, 105), (40, 125), (80, 105), (150, 95), (389, 96)], spread=0)
    R = PB.live_states(m, HI, LO)
    at = lambda k: R.iloc[(k - 15) // PB.LIVE_STEP]  # noqa: E731
    assert at(15)["st"] == "vor" and at(15)["out"] == 1
    r = at(30)
    assert r["st"] == "raus" and r["ret"] == 1 and r["opp"] == 1 and r["c"] == 2   # Close jenseits der Gegenseite
    assert at(100)["st"] == "zurück" and at(100)["opp"] == 1
    assert at(200)["st"] == "beide"


def test_live_table_counts_sessions_not_stands():
    m = mx([(0, 105), (14, 105), (40, 125), (389, 130)], spread=0)
    T = PB.live_table(PB.live_states(m, HI, LO))
    assert all(v[0] == 1 for v in T.values())
