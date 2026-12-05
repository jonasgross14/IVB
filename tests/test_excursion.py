import numpy as np
import pandas as pd
import pytest

from ivb import excursion as X
from ivb.scenarios import Matrices


def _mx(o, h, l, c):
    a = lambda v: np.array([v], dtype=float)  # noqa: E731
    return Matrices(pd.DatetimeIndex(["2026-01-01"]), a(o), a(h), a(l), a(c))


def _sig(**k):
    s = {"session": pd.Timestamp("2026-01-01"), "rule": "C", "long": True, "m": 0, "entry": 100.0, "w": 10.0,
         "limit": False, "i": 0}
    s.update(k)
    return s


def test_stop_before_target_and_same_minute_is_stop():
    # Minute 0: +2 / −1 Punkte, Minute 1: −6 (Stop 0,5 Breiten = 5 Punkte), Minute 2: +20
    mx = _mx([100, 100, 95], [102, 100, 120], [99, 94, 95], [100, 95, 119])
    o = X.outcomes(mx, [_sig()], 0.0).iloc[0]
    assert o[X.key(0.5, 1.0)] == pytest.approx(-1.0)          # Stop in Minute 1 vor dem Ziel
    assert o[X.key(1.5, 1.0)] == pytest.approx(1.0 / 1.5)     # Ziel 1 Breite vor Stop 1,5 Breiten
    assert o["mae"] == pytest.approx(0.6) and o["mfe"] == pytest.approx(2.0)
    # beides in derselben Minute → Stop
    mx2 = _mx([100], [111], [94], [100])
    assert X.outcomes(mx2, [_sig()], 0.0).iloc[0][X.key(0.5, 1.0)] == pytest.approx(-1.0)


def test_limit_fill_minute_counts_only_stop_and_session_end_exit():
    mx = _mx([100, 101], [115, 103], [99, 100], [101, 102])
    o = X.outcomes(mx, [_sig(limit=True)], 0.0).iloc[0]
    # Ziel 1 Breite (110) nur in der Füll-Minute erreicht → zählt nicht; Ausstieg zum Close 102
    assert o[X.key(0.5, 1.0)] == pytest.approx(0.2 / 0.5)


def test_short_and_costs():
    mx = _mx([100, 100], [101, 100], [100, 89], [100, 90])
    o = X.outcomes(mx, [_sig(long=False)], 0.025).iloc[0]
    fee = 2 * 100 * 0.00025 / (0.5 * 10)
    assert o[X.key(0.5, 1.0)] == pytest.approx(2.0 - fee)
