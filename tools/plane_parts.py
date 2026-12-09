"""Splits the open points of a plane into jobs that run at the same time, and merges their results back (2026-12-07,
his "Do 1-3": the forecast rerun's last points, ~2 h each with the solver runs in parallel, ran one after another).

Each part is a copy of the configuration whose output_dir is its own folder, seeded with the plane's fit.json and
checkpoint, and fitted with NULRI_SCAN_ONLY set to its one point (analysis/scans.py). The checkpoint records carry
the scan's identity, which the output folder does not enter, so merging appends a part's new records to the plane's
checkpoint as they are. Two phases per plane: the points not yet fitted (--repair-passes 0), then, after merging,
the first repair pass of every point not yet checked in it (--repair-passes 1); the plane's own job then resumes
from the merged checkpoint for any later pass and the summary.

  python tools/plane_parts.py make CONFIG... --phase points|repair [--list FILE]   # part configs + array list
  python tools/plane_parts.py merge CONFIG...                                       # parts -> plane checkpoint
  python tools/plane_parts.py status CONFIG...
"""
import argparse
import json
import os
import shutil
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))

PARTS_DIR = os.path.join("analysis", "configs", "campaign_sd", "parts")


def _plane_file(out_dir):
    names = [f for f in os.listdir(out_dir) if f.startswith("plane_") and f.endswith(".jsonl")] if os.path.isdir(out_dir) else []
    if len(names) != 1:
        raise SystemExit(f"{out_dir}: expected one plane checkpoint, found {names}")
    return os.path.join(out_dir, names[0])


def _records(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def _state(cpath, raw):
    """(asimov dir, checkpoint, shape, identity, done indices, pass-1 checked indices, not-allowed indices)."""
    from analysis import config as config_mod, run as run_mod, scans
    cfg = config_mod.load(cpath)
    plane = cfg.planes[0]
    centre = run_mod.asimov_centre(cfg) if run_mod.asimov_only(cfg) else None   # today's data: no re-centring
    ident = scans.scan_identity(cfg, [plane.x, plane.y], [plane.x_grid, plane.y_grid], centre)
    # the run's own subfolder (analysis.run: "asimov" for the forecasts, "data" for today's data; 2026-12-08)
    _state.sub = "asimov" if run_mod.asimov_only(cfg) else "data"
    out_dir = os.path.join(REPO, raw["output_dir"], _state.sub)
    path = os.path.join(out_dir, f"plane_{plane.x}_{plane.y}.jsonl")
    recs = [r for r in _records(path) if r.get("id") == ident]
    done = {tuple(r["index"]) for r in recs if "chi2" in r and int(r.get("pass", 0)) == 0}
    na = {tuple(r["index"]) for r in recs if r.get("not_allowed")}
    checked1 = {tuple(r["index"]) for r in recs if r.get("repair_checked") == 1}
    shape = (len(plane.x_grid), len(plane.y_grid))
    _state.checked = lambda k: {tuple(r["index"]) for r in recs if r.get("repair_checked") == k}
    _state.improved = lambda k: {tuple(r["index"]) for r in recs if "chi2" in r and int(r.get("pass", 0)) == k}
    return out_dir, path, shape, ident, done | na, checked1, na


def _neighbours(ix, shape):
    out = []
    for ax in range(2):
        for st in (-1, 1):
            nb = list(ix)
            nb[ax] += st
            if 0 <= nb[ax] < shape[ax]:
                out.append(tuple(nb))
    return out


def make(configs, phase, list_path, k=1, points=None, chunk=1):
    os.makedirs(os.path.join(REPO, PARTS_DIR), exist_ok=True)
    lines = []
    for cpath in configs:
        raw = json.load(open(cpath))
        out_dir, path, shape, ident, done, checked1, na = _state(cpath, raw)
        allix = [(i, j) for i in range(shape[0]) for j in range(shape[1])]
        flag = ""
        if phase == "points":
            todo, passes = [ix for ix in allix if ix not in done], 0
        elif phase == "research":
            # the lightest mass searched again at the points given (analysis/scans.py _run_research; 2026-12-08), after
            # the repair passes (none run here: repair passes 0)
            want = [tuple(int(x) for x in p.split(",")) for p in (points or "").split(";") if p.strip()]
            bad = [ix for ix in want if ix not in done or ix in na]
            if bad or not want:
                raise SystemExit(f"{cpath}: research points {bad or want} not fitted, not allowed or none given")
            todo, passes, flag = want, 0, " research"
        else:
            missing = [ix for ix in allix if ix not in done]
            if missing:
                raise SystemExit(f"{cpath}: points {missing} not fitted yet; run the points phase first")
            if k == 1:
                todo, passes = [ix for ix in allix if ix not in checked1 and ix not in na], 1
            else:
                # pass k (analysis/scans.py): the points that improved in pass k-1 and their neighbours, not yet
                # checked; pass k-1 is complete when its own set (not every point) is checked (2026-12-08)
                def pass_set(m):
                    if m == 1:
                        return [ix for ix in allix if ix not in na]
                    changed = _state.improved(m - 1)
                    return [ix for ix in allix if ix not in na
                            and (ix in changed or any(nb in changed for nb in _neighbours(ix, shape)))]
                prev = [ix for ix in pass_set(k - 1) if ix not in _state.checked(k - 1)]
                if prev:
                    raise SystemExit(f"{cpath}: pass {k - 1} not complete ({prev}); merge its parts first")
                todo = [ix for ix in pass_set(k) if ix not in _state.checked(k)]
                passes = k
        base = os.path.basename(cpath).replace(".json", "")
        # chunk > 1 (2026-12-08): several points per part, one after another in its job (the job's start -- compile,
        # Asimov data -- shared); the part is named after its first point
        groups = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
        for grp in groups:
            ix = grp[0]
            tag = f"part_{ix[0]}_{ix[1]}"
            part = dict(raw, output_dir=raw["output_dir"] + f"__{tag}")
            p_out = os.path.join(REPO, part["output_dir"], _state.sub)
            if os.path.isdir(p_out):
                # a part starts from the plane's current state -- but never wipe records not merged yet (2026-12-08: a
                # make after a failed merge deleted 12 finished points of one plane)
                pf = os.path.join(p_out, os.path.basename(path))
                have = {l.strip() for l in open(path)} if os.path.exists(path) else set()
                lost = [l for l in (open(pf) if os.path.exists(pf) else []) if l.strip() and l.strip() not in have]
                if lost:
                    raise SystemExit(f"{p_out}: {len(lost)} record(s) not merged into {path}; merge first")
                shutil.rmtree(p_out)
            os.makedirs(p_out)
            for f in ("fit.json", "fit.jsonl"):
                if os.path.exists(os.path.join(out_dir, f)):
                    shutil.copy2(os.path.join(out_dir, f), p_out)
            if os.path.exists(path):            # a plane not started yet (2026-12-08: campaign_sdh) has none
                shutil.copy2(path, p_out)
            ppath = os.path.join(PARTS_DIR, f"{base}__{tag}.json")
            json.dump(part, open(os.path.join(REPO, ppath), "w"), indent=1)
            only = ";".join(f"{q[0]},{q[1]}" for q in grp)
            lines.append(f"{ppath} {only} {passes}{flag}")
        print(f"{base}: {len(todo)} {phase} part(s) {todo}")
    if list_path:
        open(list_path, "w").write("\n".join(lines) + ("\n" if lines else ""))
        print(f"{len(lines)} parts -> {list_path}")


def merge(configs):
    for cpath in configs:
        raw = json.load(open(cpath))
        out_dir, path, shape, ident, done, checked1, na = _state(cpath, raw)
        have = {line.strip() for line in open(path) if line.strip()} if os.path.exists(path) else set()
        parent = os.path.dirname(os.path.join(REPO, raw["output_dir"]))
        stem = os.path.basename(raw["output_dir"]) + "__part_"
        new = []
        for d in sorted(os.listdir(parent)):
            if not d.startswith(stem):
                continue
            ppath = os.path.join(parent, d, _state.sub, os.path.basename(path))
            for line in (open(ppath) if os.path.exists(ppath) else []):
                line = line.strip()
                if not line or line in have:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("id") != ident:
                    raise SystemExit(f"{ppath}: a record under another identity; nothing merged")
                new.append(line)
                have.add(line)
        if new:
            os.makedirs(os.path.dirname(path), exist_ok=True)     # a plane run only in parts has no folder yet
            with open(path, "a") as f:
                f.write("\n".join(new) + "\n")
        print(f"{os.path.basename(cpath)}: {len(new)} new record(s) merged into {os.path.relpath(path, REPO)}")


def status(configs):
    for cpath in configs:
        raw = json.load(open(cpath))
        out_dir, path, shape, ident, done, checked1, na = _state(cpath, raw)
        n = shape[0] * shape[1]
        print(f"{os.path.basename(cpath)}: {len(done)}/{n} points, pass 1 checked {len(checked1)}/{n - len(na)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["make", "merge", "status"])
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--phase", choices=["points", "repair", "research"], default="points")
    ap.add_argument("--points", default=None, help='phase research: "i,j;k,l"')
    ap.add_argument("--chunk", type=int, default=1, help="points per part")
    ap.add_argument("--list", default=None)
    ap.add_argument("--pass", dest="k", type=int, default=1, help="repair pass (phase repair)")
    a = ap.parse_args()
    if a.action == "make":
        make(a.configs, a.phase, a.list, a.k, a.points, a.chunk)
    elif a.action == "merge":
        merge(a.configs)
    else:
        status(a.configs)


if __name__ == "__main__":
    main()
