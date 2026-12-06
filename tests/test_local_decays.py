"""Tests of dp_local_decays, the decays from the Sun on (docs/dev/SUN_EARTH_DECAYS_2026-12-06.md): the segment march
equals the old march; with the decays off the joint handover equals the old per-kind one; a batch equals its inputs
one by one; the decays act where they should and not elsewhere; the switch turns them off. One L_e - L_mu point on a
coarse grid (the cosmology in seconds)."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [REPO, os.path.join(REPO, "src")]

import dark_portal_solver as dps  # noqa: E402
import dp_local_decays as LD  # noqa: E402
import dp_spatial  # noqa: E402
import dp_transit  # noqa: E402
import dp_sky  # noqa: E402
from dp_core import d_sun_eV_inv  # noqa: E402

GRID = {"E_min_eV": 1e13, "E_max_eV": 1e16, "n_E_bins": 31, "n_z_bins": 40}


def _point(M, g, local=None, m_l=0.1):
    dp = {"m_Zd_eV": M, "g_D": g, "u_e": 0.0, "u_mu": 0.0, "u_tau": 0.0, "epsilon_prime": 0.0}
    if local is not None:
        dp["local_decays"] = local
    cfg = {"cosmology": {"m_lightest_eV": m_l}, "grid": GRID, "execution": {"n_cores": 4, "verbose": 0},
           "model": {"name": "L_e-L_mu"}, "dark_portal": dp}
    E, p = dps.build_solver_params(cfg)
    setup = dps._flux_setup(E, p)
    return E, p, setup


@pytest.fixture(scope="module")
def strong():
    """An allowed point where the decays from the Sun on act (step 1, 2026-12-05): M = 1e-18 eV, g' = 1e-21."""
    E, p, setup = _point(1e-18, 1e-21)
    costh = np.sort(-np.sin(dp_sky.default_dec_band_edges()))
    arr = dps._flux_from_setup(E, p, setup, dps.injection_weights(p), None, arrival_only=True)
    H = [(a, dict(k, earth_band_costh=costh)) for a, k in arr["handover"]]
    return E, p, setup, np.stack(arr["P"]), H


def test_march_between_is_the_old_march(strong):
    E, p, setup, P, H = strong
    k = LD._kind_prefix(E, P[0], *H[0])
    tab, coef2 = k["tab"], 2.0 * k["coef_abs"]
    ca, w = dp_transit.sun_paths(8)
    D = d_sun_eV_inv
    t_max = LD._t_max_paths(tab, E, coef2, k["n_bg"], k["n_sun"], k["m_eff"], D, ca)
    for p_ in (0, 7):
        for i in (0, len(E) // 2, len(E) - 1):
            old = np.empty((3, 3), dtype=np.complex128)
            new = np.empty((3, 3), dtype=np.complex128)
            dp_transit.march_path(E[i], E[i] * coef2, k["n_bg"], k["n_sun"], k["m_eff"], D, ca[p_], t_max[p_],
                                  k["rho"][i], tab["sig"], tab["nu"], tab["W"], tab["K"], tab["Q"], tab["Mp"],
                                  tab["s"], tab["floor"], dp_transit._GLX8, dp_transit._GLW8, old)
            LD._march_between(E[i], E[i] * coef2, k["n_bg"], k["n_sun"], k["m_eff"], D, ca[p_], t_max[p_], 0.0,
                              k["rho"][i], tab["sig"], tab["nu"], tab["W"], tab["K"], tab["Q"], tab["Mp"], tab["s"],
                              tab["floor"], dp_transit._GLX8, dp_transit._GLW8, new)
            assert np.array_equal(old, new)


def test_decays_off_equal_the_old_handover(strong):
    E, p, setup, P, H = strong
    old = [dp_spatial.propagate_earth_spatial(E, P[s], *H[s][0], **H[s][1]) for s in range(2)]
    LH = LD.LocalHandover(E, H, np.zeros((3, 3), dtype=np.complex128), setup["U_pmns_base"], p["m_nu_bg_arr"],
                          p["m_Zd_eV"], decay_min=-1.0)
    new = LH.run(P)
    for s in range(2):
        tot = old[s][0].sum(axis=1, keepdims=True)
        assert np.max(np.abs(new[s][0] - old[s][0]) / tot) < 1e-10
        assert np.max(np.abs(new[s][1] - old[s][1]) / tot[None]) < 1e-10


def test_decays_act_and_a_batch_equals_its_inputs(strong):
    E, p, setup, P, H = strong
    LH = LD.LocalHandover(E, H, p["G_coupling"], setup["U_pmns_base"], p["m_nu_bg_arr"], p["m_Zd_eV"])
    assert LH.active and LH.bound > 1.0
    one = LH.run(P)
    old = [dp_spatial.propagate_earth_spatial(E, P[s], *H[s][0], **H[s][1]) for s in range(2)]
    tot = old[0][0].sum(axis=1, keepdims=True)
    assert np.max(np.abs(one[0][0] - old[0][0]) / tot) > 0.05            # step 1: a large effect here
    Fb = np.broadcast_to(P[None, None], (2, 20) + P.shape).copy()
    rb = LH.run_bands(Fb)
    for s in range(2):
        assert np.max(np.abs(rb[0, :, s] - one[s][1]) / tot[None]) < 1e-12
        assert np.max(np.abs(rb[1, :, s] - one[s][1]) / tot[None]) < 1e-12
    # number: no growth (daughters below the grid leave it)
    dE = E * (np.sqrt(E[1] / E[0]) - np.sqrt(E[0] / E[1]))
    n_in = float(np.sum(P.sum(axis=2) * dE[None]))
    n_out = float(np.sum(np.stack([o[0] for o in one]).sum(axis=2) * dE[None]))
    assert n_out <= n_in * (1.0 + 1e-9)


def test_gate_and_switch():
    E, p, setup = _point(1e-18, 1e-30)
    arr = dps._flux_from_setup(E, p, setup, dps.injection_weights(p), None, arrival_only=True)
    LH = LD.LocalHandover(E, arr["handover"], p["G_coupling"], setup["U_pmns_base"], p["m_nu_bg_arr"], p["m_Zd_eV"])
    assert not LH.active                                                  # a tiny coupling: the old path
    assert not dps._local_decays_on(False, True, "lagrangian", 1e-18)
    assert not dps._local_decays_on(None, True, "lagrangian", 1e4)        # above 1 keV: no local potentials
    assert dps._local_decays_on(None, True, "lagrangian", 1e-18) == dps.LOCAL_DECAYS
