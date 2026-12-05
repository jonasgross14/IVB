import pandas as pd
import pytest

from ivb.validation import apply_mmt, load_reference, mmt_factors, save_entry


def test_factors_from_one_side_and_symmetry():
    # IVB 100..110, Breite 10; PROT 0.4 → 114, EXT AVG 1.5 → 125, STD-Abstand 2 → STD-1 145
    f = mmt_factors({"prot_up": 114, "ext_avg_up": 125, "std1_up": 145}, 110, 100)
    assert f == pytest.approx({"prot": 0.4, "avg": 1.5, "std": 2.0})
    g = mmt_factors({"prot_dn": 96, "ext_avg_dn": 85, "std2_dn": 45}, 110, 100)
    assert g == pytest.approx({"prot": 0.4, "avg": 1.5, "std": 2.0})


def test_apply_mmt_fills_ladder_both_sides():
    d = pd.Timestamp("2026-12-01")
    lv = pd.DataFrame({"ivb_high": [110.0], "ivb_low": [100.0], "prot_up": [0.0], "prot_dn": [0.0],
                       "ext_avg_up": [0.0], "ext_avg_dn": [0.0]}, index=[d])
    out = apply_mmt(lv, {d: {"prot_dn": 96, "ext_avg_dn": 85, "std1_dn": 65}})
    r = out.loc[d]
    assert r["level_src"] == "MMT"
    assert (r["prot_up"], r["prot_dn"]) == pytest.approx((114, 96))
    assert (r["ext_avg_up"], r["std3_up"], r["std3_dn"]) == pytest.approx((125, 185, 25))


def test_apply_mmt_partial_and_untouched_days():
    d1, d2 = pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")
    lv = pd.DataFrame({"ivb_high": [110.0, 110.0], "ivb_low": [100.0, 100.0],
                       "prot_up": [1.0, 1.0], "prot_dn": [1.0, 1.0]}, index=[d1, d2])
    out = apply_mmt(lv, {d1: {"prot_up": 115}})
    assert out.at[d1, "level_src"] == "MMT (teilweise)" and out.at[d1, "prot_dn"] == pytest.approx(95)
    assert out.at[d2, "level_src"] == "berechnet" and out.at[d2, "prot_up"] == 1.0


def test_carry_last_mmt_factors():
    d = [pd.Timestamp("2026-12-01") + pd.Timedelta(days=i) for i in range(6)]
    lv = pd.DataFrame({"ivb_high": [110.0, 220.0, 110, 110, 110, 110], "ivb_low": [100.0, 200.0, 100, 100, 100, 100],
                       "prot_up": 1.0, "prot_dn": 1.0, "ext_avg_up": 1.0, "ext_avg_dn": 1.0}, index=d)
    out = apply_mmt(lv, {d[0]: {"prot_up": 114, "ext_avg_up": 125, "std1_up": 145}})
    r = out.loc[d[1]]  # Breite 20: Faktoren 0,4 / 1,5 / 2 übernommen
    assert r["level_src"].startswith("fortgeschrieben") and not r["level_src"].startswith("MMT")
    assert (r["prot_up"], r["ext_avg_dn"], r["std2_up"]) == pytest.approx((228, 170, 330))
    assert out.at[d[3], "level_src"].startswith("fortgeschrieben")
    assert out.at[d[4], "level_src"] == "berechnet" and out.at[d[4], "prot_up"] == 1.0


def test_save_entry_merges(tmp_path):
    p = tmp_path / "ref.yaml"
    save_entry("2026-12-01", {"prot_up": 114.04}, p)
    save_entry("2026-12-01", {"ext_avg_up": 125}, p)
    save_entry("2026-11-30", {"prot_dn": 90}, p)
    ref = load_reference(p)
    assert list(ref) == [pd.Timestamp("2026-11-30"), pd.Timestamp("2026-12-01")]
    assert ref[pd.Timestamp("2026-12-01")] == {"prot_up": 114.0, "ext_avg_up": 125.0}
