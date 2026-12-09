"""
Runs in parallel (analysis/model.py FlavorModel.prefetch, analysis/scans.py _Runners; 2026-10-18): an evaluation's
solver runs computed by another model (a worker process in the campaign) and kept by this one give the same fluxes
bit for bit as the runs made one by one, in sky mode (broken power law, Galactic component, detector sites) and not;
the Galactic part is computed once per point; runs already on disk are read, not recomputed; and a global fit from
one start is the same with its runs in parallel.
"""
import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "tests"))

from analysis import config as config_mod  # noqa: E402


def _sky_raw():
    from test_gradient_fit import _raw
    return _raw()


def _flux_raw():
    raw = json.load(open(os.path.join(REPO, "analysis", "configs", "pion_2050_case_5_potential_emu_gal.json")))
    raw["solver"]["grid"].update(n_E_bins=24, n_z_bins=40, n_sun_paths=1, n_earth_chords=2)
    return raw


def _executor(other, calls):
    def run(tasks):
        calls.append([t[2] for t in tasks])
        return [other._sky_compute(cfg, g) if kind == "sky" else other._fluxes_compute(cfg, g)
                for kind, cfg, g in tasks]
    return run


def _evaluate(m, points):
    out = []
    for v in points:
        if m.sky:
            out.append(m.band_fluxes(v))
            out.extend(m.site_band_fluxes(v, lat) for lat in m.site_lats)
        else:
            out.append(m.fluxes(v))
            out.append(m.fractions(v))
    return out


def _flat(x):
    if isinstance(x, dict):
        return [a for k in sorted(x) for a in _flat(x[k])]
    if isinstance(x, (tuple, list)):
        return [a for y in x for a in _flat(y)]
    return [] if x is None else [np.asarray(x)]


@pytest.mark.slow     # 30-90 s on CI's runners (2026-10-24): Tycho's suite runs it
@pytest.mark.parametrize("mode", ["sky", "flux"])
def test_prefetched_runs_equal_runs_one_by_one(mode, monkeypatch):
    monkeypatch.delenv("NULRI_FLUX_CACHE", raising=False)
    raw = _sky_raw() if mode == "sky" else _flux_raw()
    cfg = config_mod.from_dict(raw)
    if mode == "sky":
        pts = [dict(m_Zd_eV=1e-13, g_D_eps_trace=1e-40, p_index=2.6, p_index_low=1.2),
               dict(m_Zd_eV=3e-13, g_D_eps_trace=1e-39, p_index=2.8, p_index_low=1.6)]
    else:
        names = cfg.free_names
        pts = [{k: v for k, v in dict(m_Zd_eV=1e-13, g_D_eps_u2=1e-40, g_D_eps_trace=1e-40, p_index=2.6).items()
                if k in names}]
    one = cfg.model()
    ref = _evaluate(one, pts)
    par = cfg.model()
    calls = []
    par.executor = _executor(cfg.model(), calls)
    got = _evaluate(par, pts)
    for a, b in zip(_flat(got), _flat(ref)):
        assert np.array_equal(a, b)
    assert calls, "nothing was prefetched"
    assert par.n_solver_calls == one.n_solver_calls
    if one.galactic:
        assert all(sum(c) == 1 for c in calls)          # the Galactic part once per point


def test_prefetch_reads_runs_on_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("NULRI_FLUX_CACHE", str(tmp_path))
    cfg = config_mod.from_dict(_sky_raw())
    v = dict(m_Zd_eV=1e-13, g_D_eps_trace=1e-40, p_index=2.6, p_index_low=1.2)
    ref = cfg.model().band_fluxes(v)
    par = cfg.model()
    calls = []
    par.executor = _executor(cfg.model(), calls)
    got = par.band_fluxes(v)
    assert not calls and par.n_solver_calls == 0 and par.n_disk_hits > 0
    for a, b in zip(_flat(got), _flat(ref)):
        assert np.array_equal(a, b)


@pytest.mark.slow
def test_global_fit_with_parallel_runs(tmp_path, monkeypatch):
    """One start: the same fit, evaluation for evaluation, with its runs in two worker processes."""
    monkeypatch.delenv("NULRI_FLUX_CACHE", raising=False)
    from analysis import scans
    raw = _sky_raw()
    raw["fit"].update(max_evals=60)
    cfg = config_mod.from_dict(raw)
    r1 = scans.global_fit(cfg, None, workers=1, log=lambda *a: None)
    r2 = scans.global_fit(cfg, None, workers=2, log=lambda *a: None)
    assert r1["chi2"] == r2["chi2"] and r1["values"] == r2["values"] and r1["nfev"] == r2["nfev"]


@pytest.mark.slow
def test_plane_with_parallel_runs(monkeypatch):
    """A plane of the exact profile, one point per chain: the same points with its points one after
    another and each evaluation's runs in two worker processes (NULRI_SCAN_RUNNERS=1, scans._PointRunners; the centred
    models get the executor too) as with one point per worker, to 1e-3 in chi^2; and a repair pass runs in that mode."""
    monkeypatch.delenv("NULRI_FLUX_CACHE", raising=False)
    from analysis import scans
    from test_exact_profile import _raw as exact_raw
    raw = exact_raw()
    raw["exact_profile"] = dict(raw.get("exact_profile") or {}, chain_length=1)
    cfg = config_mod.from_dict(raw)
    best = {p.name: p.start for p in cfg.parameters}
    xs, ys = np.array([1e-13, 1e-12]), np.array([1e-31, 1e-30])
    centre = (1.0 / 3.0, 2.0 / 3.0)

    def run(flag, passes):
        monkeypatch.setenv("NULRI_SCAN_RUNNERS", flag)
        return scans.plane(cfg, "m_Zd_eV", "g_D_eps_trace", xs, ys, best, centre, workers=2, max_passes=passes,
                           log=lambda *a: None)

    a, b = run("0", 0), run("1", 0)
    assert len(a.points) == len(b.points) == 4
    for p, q in zip(a.points, b.points):
        # equal to ~5e-9 in chi^2 (Tycho 1195124), not bit for bit: the profiler's state carried between points differs
        # between the two orders; limits need ~1e-2 (his 2026-12-07)
        assert p["index"] == q["index"] and abs(p["chi2"] - q["chi2"]) < 1e-3
        assert all(np.isclose(p["values"][k], q["values"][k], rtol=1e-3, atol=1e-9) for k in p["values"])
    c = run("1", 1)
    assert c.passes == 1
    assert all(q["chi2"] <= p["chi2"] for p, q in zip(b.points, c.points))


@pytest.mark.slow
def test_plane_parts(monkeypatch, tmp_path):
    """NULRI_SCAN_ONLY (tools/plane_parts.py): a job restricted to some points fits only those, with the same chi^2 as
    the whole plane; a repair pass restricted to one point checks only it; merging the parts' checkpoints gives the
    plane every point."""
    monkeypatch.delenv("NULRI_FLUX_CACHE", raising=False)
    monkeypatch.setenv("NULRI_SCAN_RUNNERS", "1")
    from analysis import scans
    from test_exact_profile import _raw as exact_raw
    raw = exact_raw()
    raw["exact_profile"] = dict(raw.get("exact_profile") or {}, chain_length=1)
    cfg = config_mod.from_dict(raw)
    best = {p.name: p.start for p in cfg.parameters}
    xs, ys = np.array([1e-13, 1e-12]), np.array([1e-31, 1e-30])
    centre = (1.0 / 3.0, 2.0 / 3.0)
    whole = scans.plane(cfg, "m_Zd_eV", "g_D_eps_trace", xs, ys, best, centre, workers=2, max_passes=0,
                        log=lambda *a: None)
    ck = {}
    for part in ("0,1", "1,0;1,1", "0,0"):
        monkeypatch.setenv("NULRI_SCAN_ONLY", part)
        ck[part] = str(tmp_path / f"part_{part.replace(';', '_').replace(',', '')}.jsonl")
        r = scans.plane(cfg, "m_Zd_eV", "g_D_eps_trace", xs, ys, best, centre, workers=2, max_passes=0,
                        checkpoint=ck[part], log=lambda *a: None)
        want = {tuple(int(x) for x in p.split(",")) for p in part.split(";")}
        assert {tuple(p["index"]) for p in r.points} == want
        for p in r.points:
            q = next(w for w in whole.points if w["index"] == p["index"])
            assert abs(p["chi2"] - q["chi2"]) < 1e-3
    merged = tmp_path / "plane.jsonl"
    merged.write_text("".join(open(ck[p]).read() for p in ck))
    monkeypatch.setenv("NULRI_SCAN_ONLY", "1,1")
    r = scans.plane(cfg, "m_Zd_eV", "g_D_eps_trace", xs, ys, best, centre, workers=2, max_passes=1,
                    checkpoint=str(merged), log=lambda *a: None)
    assert len(r.points) == 4
    marks = [json.loads(l) for l in open(merged) if '"repair_checked"' in l]
    assert {tuple(m["index"]) for m in marks} == {(1, 1)}


@pytest.mark.slow
def test_plane_research(monkeypatch, tmp_path):
    """NULRI_SCAN_RESEARCH (analysis/scans.py _run_research; 2026-12-08): after the repair passes a chosen point is
    profiled again from a scan of the lightest mass; a lower fit is written as a record of its own and wins, the point
    is marked once, a rerun does not search it again, and the other point is untouched."""
    monkeypatch.delenv("NULRI_FLUX_CACHE", raising=False)
    monkeypatch.setenv("NULRI_SCAN_RUNNERS", "1")
    from analysis import scans
    from test_exact_profile import _raw as exact_raw
    raw = exact_raw()
    raw["parameters"]["m_lightest_eV"] = {"start": 0.05, "bounds": [1e-6, 0.1]}
    raw["exact_profile"] = dict(raw.get("exact_profile") or {}, chain_length=1)
    cfg = config_mod.from_dict(raw)
    best = {p.name: p.start for p in cfg.parameters}
    xs, ys = np.array([1e-13]), np.array([1e-31, 1e-30])
    centre = (1.0 / 3.0, 2.0 / 3.0)
    ck = tmp_path / "plane.jsonl"
    first = scans.plane(cfg, "m_Zd_eV", "g_D_eps_trace", xs, ys, best, centre, workers=2, max_passes=0,
                        checkpoint=str(ck), log=lambda *a: None)
    plain = {tuple(p["index"]): p["chi2"] for p in first.points}
    # the point's recorded fit made worse on purpose (its chi^2 raised by 10): the research must replace it
    lines = [json.loads(l) for l in open(ck) if l.strip()]
    for r in lines:
        if r.get("index") == [0, 1] and "chi2" in r:
            r["chi2"] += 10.0
    ck.write_text("".join(json.dumps(r) + "\n" for r in lines))
    monkeypatch.setenv("NULRI_SCAN_RESEARCH", "0,1")
    r = scans.plane(cfg, "m_Zd_eV", "g_D_eps_trace", xs, ys, best, centre, workers=2, max_passes=0,
                    checkpoint=str(ck), log=lambda *a: None)
    recs = [json.loads(l) for l in open(ck) if l.strip()]
    found = [x for x in recs if x.get("research")]
    marks = [x for x in recs if x.get("research_checked")]
    assert [tuple(m["index"]) for m in marks] == [(0, 1)]
    assert len(found) == 1 and tuple(found[0]["index"]) == (0, 1) and found[0]["scan_runs"] > 0
    got = {tuple(p["index"]): p["chi2"] for p in r.points}
    assert got[(0, 1)] == found[0]["chi2"] and got[(0, 1)] <= plain[(0, 1)] + 1e-2
    assert got[(0, 0)] == plain[(0, 0)]
    n = len(recs)
    scans.plane(cfg, "m_Zd_eV", "g_D_eps_trace", xs, ys, best, centre, workers=2, max_passes=0,
                checkpoint=str(ck), log=lambda *a: None)
    assert len([l for l in open(ck) if l.strip()]) == n
