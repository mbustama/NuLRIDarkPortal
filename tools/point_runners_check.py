"""Refits finished points of a plane with their evaluations' solver runs in parallel (analysis/scans.py
_PointRunners, NULRI_SCAN_RUNNERS=1; 2026-12-07) and compares each with its record from the campaign, where it was
fitted alone in one worker. With the default stopping settings chi^2, values and solver runs must agree exactly; with
looser ones (--ftol, --stop, --accept, --trunc-tol; his 2026-12-07 "Even 1e-6 is too strict") chi^2 must agree within
0.01, the accuracy a limit read at Delta chi^2 = 3.84 needs. The times are the measured speed-up.

Reads the campaign's folders (fit.json, the plane's checkpoint) and writes nothing there. Usage, on Tycho from the
repository root, one CASE per point (CONFIG::ASIMOV_DIR::I,J), the points one after another:
    sbatch --cpus-per-task=32 --mem=48G --partition=tycho1_short --time=01:00:00 slurm/tool.sh point_runners_check.py \
        CASE [CASE ...] [--workers 16] [--ftol 1e-4 --stop 0.01 --accept 1e-3 --trunc-tol 1e-3]
"""
import argparse
import dataclasses
import json
import os
import sys
import time
from dataclasses import asdict

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))

from analysis import config as config_mod  # noqa: E402
from analysis import run as run_mod  # noqa: E402
from analysis import scans  # noqa: E402


def check(case: str, a, out: list):
    config, asimov_dir, ij = case.split("::")
    i, j = (int(x) for x in ij.split(","))
    cfg = config_mod.load(config)
    if a.ftol is not None:
        cfg.fit = dataclasses.replace(cfg.fit, ftol=a.ftol)
    exact = dict(cfg.exact or {})
    for k in ("stop", "accept", "trunc_tol"):
        v = getattr(a, k)
        if v is not None:
            exact[k] = v
    if cfg.exact is not None:
        cfg.exact = exact
    plane = cfg.planes[0]
    centre = run_mod.asimov_centre(cfg)
    best = json.load(open(os.path.join(asimov_dir, "fit.json")))["values"]
    ckpt = os.path.join(asimov_dir, f"plane_{plane.x}_{plane.y}.jsonl")
    ident = scans.scan_identity(cfg, [plane.x, plane.y], [plane.x_grid, plane.y_grid], centre)
    ref = [r for r in scans._read_jsonl(ckpt, ident) if r.get("index") == [i, j] and "chi2" in r
           and int(r.get("pass", 0)) == 0]
    if not ref:
        print(f"SKIP {case}: no pass-0 record under this configuration's identity", flush=True)
        return
    ref = ref[0]
    held = {plane.x: float(plane.x_grid[i]), plane.y: float(plane.y_grid[j])}
    settings = {**asdict(cfg.fit), "n_random": 0}
    name = os.path.basename(config).replace(".json", "")
    print(f"== {name} point [{i}, {j}] at {held}: campaign chi2 = {ref['chi2']!r}, {ref['solver_runs']} solver runs, "
          f"{ref['seconds'] / 3600:.2f} h; ftol {cfg.fit.ftol}, exact {cfg.exact}", flush=True)
    t0 = time.perf_counter()
    with scans._PointRunners(cfg, centre, a.workers):
        rec = scans._run_chain(([((i, j), held)], best, settings, None))[0]
    wall = time.perf_counter() - t0
    d = rec["chi2"] - ref["chi2"]
    same = rec["chi2"] == ref["chi2"] and rec["values"] == ref["values"]
    print(f"   now: chi2 = {rec['chi2']!r} (difference {d:+.2e}), {rec['solver_runs']} solver runs, "
          f"{wall / 60:.1f} min wall; speed-up {ref['seconds'] / wall:.1f}x; "
          + ("IDENTICAL" if same else ("WITHIN 0.01" if abs(d) < 0.01 else "DIFFERS BY MORE THAN 0.01")), flush=True)
    out.append(dict(case=case, reference=ref, now=rec, wall_seconds=wall, identical=same, difference=d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+", help="CONFIG::ASIMOV_DIR::I,J")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--ftol", type=float, default=None)
    ap.add_argument("--stop", type=float, default=None)
    ap.add_argument("--accept", type=float, default=None)
    ap.add_argument("--trunc-tol", dest="trunc_tol", type=float, default=None)
    ap.add_argument("--tag", default="check")
    a = ap.parse_args()
    out = []
    for case in a.cases:
        check(case, a, out)
        json.dump(out, open(f"point_runners_{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
