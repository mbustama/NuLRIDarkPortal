"""The CMB bound on invisible neutrino decay drawn on the L_e - L_alpha and dark-portal figures
(analysis/existing_bounds.py): Chen, Oldengott, Pierobon & Wong (arXiv:2203.09075) Eqs. (15), (17), (36), checked
against the statements of that paper, and the superseded Escudero & Fairbairn line kept for cross-checks."""
import os

import numpy as np
import pytest

from analysis import existing_bounds as eb

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CFG = os.path.join(REPO, "analysis", "configs", "campaign_final_sm", "now_ic26", "le_lmu_ul__b0.json")


def test_F_as_stated_in_the_paper():
    # "For x ~ 1e-10 -> 0.1, F(x) evaluates to ~ 20 -> 1"
    assert 19.0 < float(eb.chen_F(1e-10)) < 23.0
    assert 1.0 < float(eb.chen_F(0.1)) < 1.5
    # their small-x expansion, Eq. (16) (our parents need x = 0.12 m_i / 0.05 eV <= 0.15). Their large-x form
    # 2.4 exp(-x) / x^1.5 (for x > 2, m_i > 0.8 eV) does not match Eq. (15) as transcribed (factor ~6 at x = 2;
    # Eq. (15) itself goes as 2 exp(-x) / x^2); it plays no role here, so it is not tested.
    x = 0.05
    g = 0.5772156649
    sm = (-0.5 + 2 * x - x ** 2 - x ** 3 / 9 + x ** 4 / 96 - x ** 5 / 900 + x ** 6 / 8640
          + (g + np.log(x)) * (x ** 2 / 2 - 1))
    assert float(eb.chen_F(x)) == pytest.approx(sm, rel=1e-6)


def test_Phi_limits():
    assert eb.chen_Phi(0.0) == 1.0 and eb.chen_Phi(1.0) == 0.0
    ys = np.linspace(0.01, 0.99, 50)
    assert np.all(np.diff([eb.chen_Phi(y) for y in ys]) < 0)
    # "proportional to (Dm^2 / m^2)^2 in the limit of a small squared mass gap": Phi -> (1 - y^2)^2 / 3
    y = 0.999
    assert eb.chen_Phi(y) == pytest.approx((1 - y * y) ** 2 / 3, rel=1e-2)


def test_tau_min_scaling():
    # Eq. (36) at m_H = 0.05 eV, massless daughter: 1.2e6 s F(0.12)
    assert eb.chen_tau_min_s(0.05, 0.0) == pytest.approx(1.2e6 * float(eb.chen_F(0.12)), rel=1e-12)
    # the (m_H / 0.05 eV)^5 scaling, at fixed F argument ratio
    r = eb.chen_tau_min_s(0.1, 0.0) / eb.chen_tau_min_s(0.05, 0.0)
    assert r == pytest.approx(32 * float(eb.chen_F(0.24) / eb.chen_F(0.12)), rel=1e-12)
    # a daughter of nearly the parent's mass weakens it
    assert eb.chen_tau_min_s(0.06, 0.059) < 1e-2 * eb.chen_tau_min_s(0.06, 0.0)


def test_line_rises_over_the_superseded_one():
    M = np.array([1e-26, 1e-20, 1e-12])
    _, new = eb.cmb_lifetime(CFG, M)
    _, old = eb.cmb_lifetime(CFG, M, bound="escudero2019")
    d = np.log10(new) - np.log10(old)
    assert np.all(np.isfinite(d)) and np.all((d > 1.5) & (d < 2.0))
    # no decay is open above m_3 - m_1 ~ 0.05 eV
    _, closed = eb.cmb_lifetime(CFG, np.array([0.1]))
    assert np.isnan(closed[0])
