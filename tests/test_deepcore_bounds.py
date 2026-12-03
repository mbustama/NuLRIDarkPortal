"""The IceCube DeepCore bounds on L_e - L_alpha (tools/deepcore_bounds.py, analysis/existing_bounds.py): registered for
both models, on our g', and equal to their sources (an independent trace of Garg's L_e - L_mu curve, and the data
release of Cardenas & Bustamante) where those are on disk."""
import json
import os

import numpy as np
import pytest

from analysis import existing_bounds as eb

EARTH = os.path.expanduser("~/Research/NuLRIEarth")
TRACE = os.path.join(EARTH, "resources", "previous_limits", "garg2026gwx_fig1_LeLmu.txt")
RELEASE = os.path.join(EARTH, "public_repo", "data", "limits.json")


@pytest.mark.parametrize("model", ["le_lmu", "le_ltau"])
def test_drawn_on_both_models_over_their_mass_ranges(model):
    keys = eb.for_model(model)
    assert "garg_deepcore" in keys and "cardenas_deepcore" in keys
    M, g = eb.load("garg_deepcore", model)
    assert np.log10(M[0]) < -34.5 and -12.5 < np.log10(M[-1]) < -12.0
    assert np.all(np.diff(M) > 0) and np.all(np.log10(g) <= -24.1)
    # the readings off Garg's Fig. 1: 1.7e-27 at 1e-30 eV, the plateau 5.8e-27 from 1e-25 to 1e-20 eV
    assert np.interp(-30, np.log10(M), np.log10(g)) == pytest.approx(-26.77, abs=0.05)
    assert np.allclose(np.interp([-25, -22, -20], np.log10(M), np.log10(g)), -26.24, atol=0.05)
    M, g = eb.load("cardenas_deepcore", model)
    assert np.allclose(np.log10(M), np.arange(-15, -8.99, 0.25))


@pytest.mark.skipif(not os.path.exists(TRACE), reason="the NuLRIEarth trace of Garg's curve is not on disk")
def test_garg_trace_matches_the_independent_trace_of_its_blue_curve():
    """digitize_garg2026gwx.py (NuLRIEarth) traced the blue curve alone above 10^-18.3 eV; ours traces both colors."""
    o = np.loadtxt(TRACE)
    M, g = eb.load("garg_deepcore", "le_lmu")
    d = np.interp(o[:, 0], np.log10(M), np.log10(g)) - o[:, 1]
    assert np.median(np.abs(d)) < 0.03 and np.max(np.abs(d)) < 0.1      # 0.1 dex at most on the steep rise


@pytest.mark.skipif(not os.path.exists(RELEASE), reason="the data release of arXiv:2611.14642 is not on disk")
@pytest.mark.parametrize("model,sym", [("le_lmu", "L_e - L_mu"), ("le_ltau", "L_e - L_tau")])
def test_cardenas_equals_its_data_release(model, sym):
    d = json.load(open(RELEASE))
    s = d["symmetries"][sym]
    assert s["charge_factor_k"] == 1.0 and s["coupling"] == "g'"
    M, g = eb.load("cardenas_deepcore", model)
    assert np.allclose(M, d["mediator_mass_eV"], rtol=1e-4)
    assert np.allclose(g, s["upper_limit"]["90"]["observed"], rtol=1e-4)
