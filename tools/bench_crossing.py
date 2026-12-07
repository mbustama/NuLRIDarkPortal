"""How the Milky Way crossing's cost grows with the number of spectra carried at once (2026-12-07, lever 2 of his
"Do 1-3"): one solver run of a real configuration, with dp_galactic_path.crossing_populations wrapped to time the
call as the run makes it (C columns) and again with its input repeated N times along the columns (N C), checking that
each repeated block returns the run's own result. If the time grows much less than N-fold, carrying a point's spectral-
index nodes across the Galaxy in one pass would pay; the solver itself is not changed here.

Usage, on Tycho from the repository root:
    sbatch --cpus-per-task=4 --time=00:45:00 slurm/tool.sh bench_crossing.py CONFIG ASIMOV_DIR I J [--repeat 9]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))

from analysis import config as config_mod  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("asimov_dir")
    ap.add_argument("i", type=int)
    ap.add_argument("j", type=int)
    ap.add_argument("--repeat", type=int, default=9)
    a = ap.parse_args()

    import dp_galactic_path
    orig = dp_galactic_path.crossing_populations
    log = []

    def timed(E, P, *args, **kw):
        t0 = time.perf_counter()
        out = orig(E, P, *args, **kw)
        t1 = time.perf_counter()
        PN = np.concatenate([P] * a.repeat, axis=0)
        outN = orig(E, PN, *args, **kw)
        t2 = time.perf_counter()
        C = P.shape[0]
        same = all(np.array_equal(outN[:, k * C:(k + 1) * C], out) for k in range(a.repeat))
        log.append(dict(C=int(C), shape=list(P.shape), t1=t1 - t0, tN=t2 - t1, repeat=a.repeat, identical=bool(same)))
        print(f"crossing: C = {C}, P {P.shape}: {t1 - t0:.1f} s; {a.repeat} x C: {t2 - t1:.1f} s "
              f"({(t2 - t1) / max(t1 - t0, 1e-9):.2f}x the time for {a.repeat}x the spectra); blocks identical: {same}",
              flush=True)
        return out

    dp_galactic_path.crossing_populations = timed
    cfg = config_mod.load(a.config)
    plane = cfg.planes[0]
    best = json.load(open(os.path.join(a.asimov_dir, "fit.json")))["values"]
    v = dict(best, **{plane.x: float(plane.x_grid[a.i]), plane.y: float(plane.y_grid[a.j])})
    model = cfg.model()
    x, templated = model._evaluation_values(v)[0]
    run_cfg = model._run_cfg(model._overrides(x, templated))
    t0 = time.perf_counter()
    model._sky_compute(run_cfg, with_galactic=False)
    print(f"whole run (with the repeated crossing): {time.perf_counter() - t0:.1f} s", flush=True)
    json.dump(log, open("bench_crossing.json", "w"), indent=1)


if __name__ == "__main__":
    main()
