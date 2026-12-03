"""tools/join_extension.py: the final campaign's ultralight dark-portal planes joined with their extension below
g_D = 1e-8, on a small plane made up here, and on the joined planes of the limits export (read with the limits' own
reading, analysis.exclusion.field)."""
import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO, "tools"))
import join_extension as je  # noqa: E402
from analysis import exclusion as ex  # noqa: E402

NAMES = ["m_Zd_eV", "g_D_trace"]
SM = 9.88
NOT_MODELLED = {"longitudinal_left_out": {"slope": 1.0, "intercept": -2.0}}


def chi2(k, q):
    """A plane whose edge follows a fixed g/M: excluded from g/M = 10^-0.5 up (k = 4 log10 m, q = 4 log10 g)."""
    return SM + (10.0 if q - k >= -2 else 0.0)


def summary(d, ks, qs, f, sm=None):
    os.makedirs(d, exist_ok=True)
    s = dict(kind="plane", names=NAMES, grids=[[10 ** (k / 4) for k in ks], [10 ** (q / 4) for q in qs]],
             log=[True, True], chi2=[[f(k, q) for q in qs] for k in ks])
    if sm is not None:
        s["chi2_sm"] = sm
    json.dump(s, open(os.path.join(d, "plane_m_Zd_eV_g_D_trace.json"), "w"))


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "nulri_set1_final"
    main = r / je.MAIN / "now_icecube" / "dp_e_ul"
    # the final campaign: masses 1e-10 to 1e-8 eV, couplings from 1e-8; 1e-10 eV is excluded at its smallest coupling
    summary(str(main / "data"), [-40, -36, -32], range(-32, -23), chi2, sm=SM)
    json.dump({"not_modelled": NOT_MODELLED}, open(main / "limits.json", "w"))
    # the extension: masses 1e-9 and 1e-8 eV, couplings 1e-10 to 1e-8; at 1e-8 it shares the main campaign's points,
    # one of them with a smaller chi^2
    summary(str(r / je.EXT / "now_icecube" / "dp_e_ul" / "p0" / "data"), [-36, -32], range(-40, -31),
            lambda k, q: chi2(k, q) - (0.05 if (k, q) == (-32, -32) else 0.0))
    return str(r)


def test_join_keeps_smaller_chi2_drops_unextended_masses_and_keeps_main_reference(root, tmp_path):
    res = je.join(root, "now_icecube", "dp_e_ul", str(tmp_path / "tmp"))
    s = json.load(open(os.path.join(root, je.OUT, "now_icecube", "dp_e_ul", "data", "plane_m_Zd_eV_g_D_trace.json")))
    assert np.allclose(np.log10(s["grids"][0]), [-9, -8])                   # 1e-10 eV is left out
    assert np.allclose(np.log10(s["grids"][1]), np.arange(-10, -5.99, 0.25))
    assert s["chi2"][1][8] == pytest.approx(chi2(-32, -32) - 0.05)            # the shared point: the smaller chi^2
    assert s["chi2_sm"] == SM
    assert res["not_modelled"] == NOT_MODELLED
    assert res["shared_points"] == 2 and res["max_abs_dchi2_shared"] == pytest.approx(0.05)
    assert sorted(b["dir"] for b in res["blocks"]) == [f"{je.EXT}/now_icecube/dp_e_ul/p0/data", f"{je.MAIN}/now_icecube/dp_e_ul"]


def test_joined_edges_follow_fixed_g_over_m(root, tmp_path):
    res = je.join(root, "now_icecube", "dp_e_ul", str(tmp_path / "tmp"))
    edges = {c["log10_m"]: c["lowest_excluded_log10_g"] for c in res["columns"]}
    assert not any(c["limit_below_grid"] for c in res["columns"])
    ratio = [g - m for m, g in edges.items()]
    assert max(ratio) - min(ratio) < 0.06 and -0.75 <= min(ratio) and max(ratio) <= -0.5


def test_off_lattice_point_is_refused(tmp_path):
    summary(str(tmp_path), [-36], [-33], chi2)
    p = os.path.join(str(tmp_path), "plane_m_Zd_eV_g_D_trace.json")
    s = json.load(open(p))
    s["grids"][1] = [1.1e-8]
    json.dump(s, open(p, "w"))
    with pytest.raises(ValueError):
        je.lattice(p)


EXPORT = os.path.join(REPO, "output", "analysis", "limits_20261127", "nulri_set1_final")
PLANES = [(ds, f"dp_{t}_ul{c}") for ds in je.DATASETS for t in ("e", "mu", "tau") for c in ("", "_fx")]


@pytest.mark.skipif(not os.path.isdir(os.path.join(EXPORT, je.OUT)), reason="no joined planes in the limits export")
@pytest.mark.parametrize("ds,name", PLANES)
def test_export_edges_follow_fixed_g_over_m_below_1e_minus_4_eV(ds, name):
    """The joined planes, read as the figures read them: same no-effect chi^2 as the final campaign; at every mass
    from 1e-9 to 1e-4 eV the lowest excluded coupling lies above the smallest computed and follows a fixed g_D/M."""
    p = ex.plane(os.path.join(EXPORT, je.OUT), ds, name)
    main = json.load(open(ex.plane(os.path.join(EXPORT, je.MAIN), ds, name)))
    assert json.load(open(p))["chi2_sm"] == main["chi2_sm"]
    lx, G, F, _, _ = ex.field(p)
    ratio = []
    for k, m in enumerate(lx):
        if m > -4 + 1e-9:
            continue
        exc = np.asarray(F[:, k].filled(-1) > 0)
        assert exc.any() and not exc[0]
        ratio.append(G[np.argmax(exc)] - m)
    assert len(ratio) == 6 and max(ratio) - min(ratio) < 0.1
