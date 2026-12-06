"""Tests: ✓ gehalten / ✗ gebrochen an einem Level und Auswahl nach ähnlicher IVB-Breite."""
import numpy as np

from ivb import reaction as RX
from ivb import selfcheck as SC


def bars(path):
    c = np.array(path, float)
    return c + 0.5, c - 0.5, c   # Hoch, Tief, Close


def test_level_held_and_broken():
    # IVB 100–110 (Breite 10), Level 120: Preis läuft hin und 5 (= 0,5 Breiten) zurück → gehalten
    H, L, C = bars([105] * 15 + [112, 116, 119.6, 117, 114, 110, 108])
    assert RX.react(H, L, C, 120.0, 10.0, 15) == (17, 1, 19)   # Tief 113,5 ≤ 115
    # Preis läuft 5 über das Level → gebrochen
    H, L, C = bars([105] * 15 + [112, 116, 119.6, 122, 125.5])
    assert RX.react(H, L, C, 120.0, 10.0, 15)[1] == -1
    # nie berührt
    assert RX.react(H, L, C, 200.0, 10.0, 15) == (-1, 0, -1)
    # berührt, aber bis Session-Ende nichts entschieden → offen
    H, L, C = bars([105] * 15 + [116, 119.6, 118, 119])
    assert RX.react(H, L, C, 120.0, 10.0, 15)[1:] == (0, -1)


def test_support_from_above():
    H, L, C = bars([105] * 15 + [98, 93, 90.4, 93, 96.5])
    assert RX.react(H, L, C, 90.0, 10.0, 15) == (17, 1, 19)


def test_similar_width_selection():
    W = [10.0] * 20 + [5.0, 10.0, 20.0, 5.0]
    lr = SC.rel_width(W)
    assert lr[:20].tolist() == [0.0] * 20 and np.isclose(lr[20], np.log(0.5))
    # Kandidaten jüngste zuerst: die schmale Session 20 passt am besten zu Session 23
    assert SC.near([22, 21, 20], 23, lr, 1) == [20]
    assert SC.near([22, 21, 20], 23, None, 2) == [22, 21]
