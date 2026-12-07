"""Where one plane point's fit spends its time (2026-12-07): the fit of tools/point_runners_check.py (the solver runs
in parallel, analysis/scans.py _PointRunners) under cProfile in this process for MINUTES, then the profile, sorted by
cumulative and by own time. The solver runs happen in the worker processes; here they show as the wait in pool.map.

Usage, on Tycho from the repository root:
    sbatch --cpus-per-task=16 --mem=32G --partition=tycho1_short --time=00:30:00 slurm/tool.sh profile_point_fit.py \
        CONFIG ASIMOV_DIR I J [--workers 8] [--minutes 22]
"""
import argparse
import cProfile
import io
import json
import os
import pstats
import signal
import sys
import time
from dataclasses import asdict

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))

from analysis import config as config_mod  # noqa: E402
from analysis import run as run_mod  # noqa: E402
from analysis import scans  # noqa: E402


class Stop(BaseException):
    """Raised by the alarm; a BaseException, so no `except Exception` in the fit swallows it."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("asimov_dir")
    ap.add_argument("i", type=int)
    ap.add_argument("j", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=22.0)
    ap.add_argument("--ftol", type=float, default=None)
    ap.add_argument("--stop", type=float, default=None)
    ap.add_argument("--accept", type=float, default=None)
    ap.add_argument("--trunc-tol", dest="trunc_tol", type=float, default=None)
    a = ap.parse_args()

    cfg = config_mod.load(a.config)
    if a.ftol is not None:
        import dataclasses
        cfg.fit = dataclasses.replace(cfg.fit, ftol=a.ftol)
    if cfg.exact is not None:
        cfg.exact = dict(cfg.exact, **{k: getattr(a, k) for k in ("stop", "accept", "trunc_tol")
                                       if getattr(a, k) is not None})
    plane = cfg.planes[0]
    centre = run_mod.asimov_centre(cfg)
    best = json.load(open(os.path.join(a.asimov_dir, "fit.json")))["values"]
    held = {plane.x: float(plane.x_grid[a.i]), plane.y: float(plane.y_grid[a.j])}
    settings = {**asdict(cfg.fit), "n_random": 0}

    def alarm(*_):
        raise Stop()

    signal.signal(signal.SIGALRM, alarm)
    pr = cProfile.Profile()
    with scans._PointRunners(cfg, centre, a.workers):
        t0 = time.perf_counter()
        signal.alarm(int(a.minutes * 60))
        pr.enable()
        finished = False
        try:
            rec = scans._run_chain(([((a.i, a.j), held)], best, settings, None))[0]
            finished = True
        except Stop:
            pass
        finally:
            pr.disable()
            signal.alarm(0)
        wall = time.perf_counter() - t0
        model = scans._W["objective"].model
        print(f"point [{a.i}, {a.j}], {a.workers} workers: profiled {wall / 60:.1f} min, "
              + (f"fit finished, chi2 = {rec['chi2']!r}" if finished else "stopped by the alarm"), flush=True)
        pr.dump_stats(f"profile_point_{a.i}_{a.j}.prof")
        for key in ("cumulative", "tottime"):
            s = io.StringIO()
            pstats.Stats(pr, stream=s).strip_dirs().sort_stats(key).print_stats(45)
            print(f"===== sorted by {key}\n" + s.getvalue(), flush=True)
        print("solver calls in this process:", getattr(model, "n_solver_calls", None), flush=True)
    os._exit(0)                       # no waiting on the workers' queued runs


if __name__ == "__main__":
    main()
