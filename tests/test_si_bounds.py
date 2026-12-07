"""The secret-interaction bounds added on 2026-12-07 (analysis/existing_bounds.py; docs/dev/MISSED_BOUNDS_2026-12-07.md,
section 5): every file loads for every panel it is registered on, and the coupling conversions in the file headers hold
between the files of one source."""
import numpy as np
import pytest

from analysis import existing_bounds as eb

NEW = ["he_uhe_estes", "franklin_point_sources", "fiorillo_sn1987a", "akita_sn1987a", "lixu_planck_neff",
       "lixu_planck_neff_v", "sandner_planck", "venzor_planck", "luo_planck_dirac"]


@pytest.mark.parametrize("key", NEW)
def test_loads_on_each_panel(key):
    b = eb.BOUNDS[key]
    for model in b["models"]:
        M, g = eb.load(key, model)
        assert len(M) > 3 and np.all(np.isfinite(np.log10(M))) and np.all(np.isfinite(np.log10(g)))
        assert np.all(g < 1e3) and np.all(M > 1e-32) and np.all(M < 1e10)


def test_sandner_coupling_factors():
    # scalar: G = lambda (Majorana, a = 1), lambda / sqrt2 (Dirac); vector: G = (sqrt3/2) a lambda
    s_maj = eb.load("sandner_planck", "si_scalar_majorana_universal")[1]
    s_dir = eb.load("sandner_planck", "si_scalar_dirac_universal")[1]
    v_maj = eb.load("sandner_planck", "si_vector_majorana_universal")[1]
    v_dir = eb.load("sandner_planck", "si_vector_dirac_universal")[1]
    assert np.allclose(s_dir / s_maj, np.sqrt(0.5), rtol=1e-3)
    assert np.allclose(v_dir / v_maj, np.sqrt(2.0), rtol=1e-3)
    # their stated reach, "couplings on the order of 1e-13", at the bottom of the scalar region
    assert 1e-13 < s_maj.min() < 1e-12


def test_venzor_value():
    # g_eff < 1.94e-7 with g_eff = xi^(1/4) G, xi = pi^3 / (2592 zeta(3)^2) (Forastieri et al., Eq. 20)
    xi = np.pi ** 3 / (2592 * 1.2020569 ** 2)
    M, g = eb.load("venzor_planck", "si_scalar_majorana_universal")
    assert g.min() == pytest.approx(1.94e-7 / xi ** 0.25, rel=1e-4)
    assert M.max() == pytest.approx(1e-3)


def test_fiorillo_band_in_g_times_m():
    # lower edge g m = 8.7e-10 MeV below ~50 MeV (their text: g <~ 1e-9 MeV / m)
    M, g = eb.load("fiorillo_sn1987a", "si_scalar_majorana_universal")
    low = (M < 1e7) & (g * M / 1e6 < 1e-8)
    assert np.allclose(g[low] * M[low] / 1e6, 8.7e-10, rtol=0.05)


def test_bbn_blocks():
    lx = np.array([-30.0, 0.0, 6.0, 6.5, 7.0])
    edge = eb.equilibrium_block(2.3e6, lx)
    assert np.isnan(edge[3]) and np.isnan(edge[4]) and np.all(np.isfinite(edge[:3]))
    assert edge[0] == pytest.approx(np.log10(10 * (eb.H_2MEV_EV / (0.0036 * 2e6)) ** 0.25))
    assert eb.BOUNDS["sabti_bbn_planck_v"]["m_max_eV"] == pytest.approx(8.3e6)
