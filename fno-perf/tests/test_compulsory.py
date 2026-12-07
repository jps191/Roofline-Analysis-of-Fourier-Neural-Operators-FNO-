"""Unit tests: compulsory.py must reproduce the proposal's Tables 2 and 3."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fnoperf import compulsory as cm  # noqa: E402


@pytest.mark.parametrize("k,fp32,mixed", [(8, 50, 35), (16, 96, 68), (32, 190, 134)])
def test_table2_nstar(k, fp32, mixed):
    # Table 2: E2, B=4, C=128; the table rounds to ~1%
    assert cm.n_star(k, 128, 4) == pytest.approx(fp32, rel=0.015)
    assert cm.n_star(k, 128, 4, "mixed", "proposal") == pytest.approx(mixed, rel=0.015)
    assert cm.n_star(k, 128, 4, "mixed", "proposal") == pytest.approx(cm.n_star(k, 128, 4) / math.sqrt(2))


def test_eq6_closed_form():
    for k in (8, 16, 32):
        for C, B in ((128, 4), (64, 4), (64, 8), (32, 64)):
            assert cm.n_star(k, C, B) ** 2 == pytest.approx(k * (k + 1) * (C + 2 * B) / B)


@pytest.mark.parametrize("k,M,mb", [(8, 144, 4.7), (16, 544, 17.8), (32, 2112, 69.2)])
def test_table3_weight_bytes(k, M, mb):
    assert cm.M_modes(k) == M
    assert cm.weight_bytes(64, k) / 1e6 == pytest.approx(mb, abs=0.05)


def test_e2_weight_range_and_intensities():
    # Sec. 4.5: E2 weights 18.9-277 MB; Sec. 4.4: I_c ~ 3.8, I_FFT 3.75-5.0
    assert cm.weight_bytes(128, 8) / 1e6 == pytest.approx(18.9, abs=0.05)
    assert cm.weight_bytes(128, 32) / 1e6 == pytest.approx(277, abs=0.5)
    c = cm.compulsory(64, 16, 128, 4)
    assert c["contraction"]["I"] == pytest.approx(512 / 136)
    assert c["fft_total"]["I"] == pytest.approx(0.625 * 6)
    assert cm.compulsory(256, 16, 128, 4)["fft_total"]["I"] == pytest.approx(5.0)


def test_sec42_example():
    # B=64, C=128 -> I_c = 32
    assert cm.compulsory(128, 16, 128, 64)["contraction"]["I"] == pytest.approx(32)


def test_e3_extra_point():
    assert cm.weight_bytes(32, 8) / 1e6 == pytest.approx(1.18, abs=0.01)


def test_mixed_observed_ratio():
    # Checkpoint 1: N*_mixed/N*_fp32 = sqrt((4/3)(C+B)/(C+2B)) ~ 1.14 at C=128, B=4
    r = cm.n_star(16, 128, 4, "mixed", "observed") / cm.n_star(16, 128, 4)
    assert r == pytest.approx(math.sqrt(4 / 3 * 132 / 136))
    assert r == pytest.approx(1.138, abs=0.002)


def test_tf32_same_bytes_as_fp32():
    assert cm.n_star(16, 64, 4, "tf32") == cm.n_star(16, 64, 4, "fp32")
