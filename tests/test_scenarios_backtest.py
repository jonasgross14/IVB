"""Tests: Akzeptanz-Erkennung, Szenario-Baum, Status ohne Blick in die Zukunft, SL/TP in derselben Minute."""
import numpy as np
import pandas as pd
import pytest

from ivb.backtest import BTParams, _simulate, metrics, run
from ivb.config import ScenarioParams
from ivb.scenarios import Matrices, classify, session_events, status_at

L = 390
DAY = pd.Timestamp("2026-12-01")


def mx_from_close(close, spread=1.0):
    c = np.asarray(close, float)[None, :]
    o = np.concatenate([c[:, :1], c[:, :-1]], axis=1)
    return Matrices(pd.DatetimeIndex([DAY]), o, np.maximum(o, c) + spread, np.minimum(o, c) - spread, c)


def levels(**kw):
    base = dict(ivb_high=110.0, ivb_low=100.0, ivb_mid=105.0, prot_up=115.0, prot_dn=95.0,
                ext_avg_up=125.0, ext_avg_dn=85.0, std1_up=135.0, std1_dn=75.0, std2_up=145.0, std2_dn=65.0,
                std3_up=155.0, std3_dn=55.0, pd_ivb_high=np.nan, pd_ivb_mid=np.nan, pd_ivb_low=np.nan,
                complete=True)
    base.update(kw)
    return pd.DataFrame(base, index=[DAY])


def path(points):
    """Lineare Kursbahn durch (Minute, Preis)-Stützpunkte über 390 Minuten."""
    m, p = zip(*points)
    return np.interp(np.arange(L), m, p)


def test_acceptance_needs_k_consecutive_15m_closes():
    # IVB 0–14 um 105; ab Minute 15 über PROT (115): 15m-Kerzen schließen bei m=29, 44, 59 …
    close = path([(0, 105), (14, 105), (20, 118), (389, 118)])
    ev = session_events(mx_from_close(close, 0.1), levels(), ScenarioParams(accept_bars=2))
    assert ev.at[DAY, "t_acc_up"] == 44          # zweite 15m-Kerze (Close 15:15) jenseits PROT
    ev3 = session_events(mx_from_close(close, 0.1), levels(), ScenarioParams(accept_bars=3))
    assert ev3.at[DAY, "t_acc_up"] == 59


def test_acceptance_interrupted_run_does_not_count():
    close = np.full(L, 105.0)
    close[15:] = 112.0                 # in der IVB-Nähe, unter PROT
    close[29] = 118.0                  # 1. 15m-Close über PROT
    close[44] = 112.0                  # 2. 15m-Close wieder darunter → Serie unterbrochen
    close[59] = 118.0
    close[74] = 118.0                  # jetzt 2 in Folge → Akzeptanz bei m=74
    ev = session_events(mx_from_close(close, 0.1), levels(), ScenarioParams(accept_bars=2))
    assert ev.at[DAY, "t_acc_up"] == 74


def test_scenario_tree():
    sc = ScenarioParams()
    # A: nichts berührt
    ev = session_events(mx_from_close(np.full(L, 105.0), 0.1), levels(), sc)
    assert ev.at[DAY, "scenario"] == "A"
    # B: Akzeptanz, kein Rücklauf, STD-2 nicht erreicht
    ev = session_events(mx_from_close(path([(0, 105), (14, 105), (30, 120), (389, 128)]), 0.1), levels(), sc)
    assert ev.at[DAY, "scenario"] == "B"
    # D: bis STD-2
    ev = session_events(mx_from_close(path([(0, 105), (14, 105), (200, 150), (389, 150)]), 0.1), levels(), sc)
    assert ev.at[DAY, "scenario"] == "D"
    # C: PROT gestochen ohne Akzeptanz, 15m-Close zurück in IVB
    ev = session_events(mx_from_close(path([(0, 105), (14, 105), (20, 116), (26, 108), (389, 106)]), 0.1),
                        levels(), sc)
    assert ev.at[DAY, "scenario"] == "C"
    # E: beide Seiten
    ev = session_events(mx_from_close(path([(0, 105), (14, 105), (40, 117), (100, 93), (389, 100)]), 0.1),
                        levels(), sc)
    assert ev.at[DAY, "scenario"] == "E"
    # F: Akzeptanz, danach Rücklauf
    ev = session_events(mx_from_close(path([(0, 105), (14, 105), (20, 118), (80, 118), (120, 104), (389, 104)]),
                                      0.1), levels(), sc)
    assert ev.at[DAY, "scenario"] == "F"


def test_status_uses_only_known_events():
    close = path([(0, 105), (14, 105), (20, 118), (389, 118)])
    ev = session_events(mx_from_close(close, 0.1), levels(), ScenarioParams())
    assert status_at(ev, 30).iloc[0]["acc"] == np.False_         # Akzeptanz erst bei m=44
    assert status_at(ev, 45).iloc[0]["acc"] == np.True_
    assert status_at(ev, 15).iloc[0]["side"] == "keine"


def test_sl_and_tp_in_same_minute_is_sl():
    o = np.array([100.0, 100.0, 100.0])
    h = np.array([100.5, 100.5, 111.0])   # Minute 2: TP 110 …
    l = np.array([99.5, 99.5, 89.0])      # … und SL 90 in derselben Minute
    c = np.array([100.0, 100.0, 100.0])
    m, px, why = _simulate(o, h, l, c, 0, 100.0, 90.0, 110.0, True, 1)
    assert (m, px, why) == (2, 90.0, "SL")


def test_entry_minute_only_checks_sl():
    o = np.array([100.0, 101.0]); h = np.array([111.0, 101.5]); l = np.array([99.9, 100.5]); c = np.array([101.0, 101.0])
    m, px, why = _simulate(o, h, l, c, 0, 100.0, 90.0, 110.0, True, 1)
    assert why == "Session-Ende" and m == 1


def test_costs_in_r_and_metrics():
    close = path([(0, 105), (14, 105), (30, 118), (60, 118), (75, 114.9), (120, 130), (389, 130)])
    mx = mx_from_close(close, 0.1)
    lv = levels()
    ev = session_events(mx, lv, ScenarioParams())
    tr = run(mx, lv, ev, BTParams(rules=("B",), min_rr_enabled=False, fee_pct=0.0, slippage_pct=0.0))
    assert len(tr) == 1 and tr.iloc[0]["exit_reason"] == "TP"
    assert tr.iloc[0]["R"] == pytest.approx((125 - 115) / (115 - 110))
    tr2 = run(mx, lv, ev, BTParams(rules=("B",), min_rr_enabled=False, fee_pct=0.1, slippage_pct=0.0))
    assert tr2.iloc[0]["R"] < tr.iloc[0]["R"]
    assert metrics(tr)["Trades"] == 1
