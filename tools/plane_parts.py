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
    centre = run_mod.asimov_centre(cfg)
    ident = scans.scan_identity(cfg, [plane.x, plane.y], [plane.x_grid, plane.y_grid], centre)
    out_dir = os.path.join(REPO, raw["output_dir"], "asimov")
    path = os.path.join(out_dir, f"plane_{plane.x}_{plane.y}.jsonl")
    recs = [r for r in _records(path) if r.get("id") == ident]
    done = {tuple(r["index"]) for r in recs if "chi2" in r and int(r.get("pass", 0)) == 0}
    na = {tuple(r["index"]) for r in recs if r.get("not_allowed")}
    checked1 = {tuple(r["index"]) for r in recs if r.get("repair_checked") == 1}
    shape = (len(plane.x_grid), len(plane.y_grid))
    return out_dir, path, shape, ident, done | na, checked1, na


def make(configs, phase, list_path):
    os.makedirs(os.path.join(REPO, PARTS_DIR), exist_ok=True)
    lines = []
    for cpath in configs:
        raw = json.load(open(cpath))
        out_dir, path, shape, ident, done, checked1, na = _state(cpath, raw)
        allix = [(i, j) for i in range(shape[0]) for j in range(shape[1])]
        if phase == "points":
            todo, passes = [ix for ix in allix if ix not in done], 0
        else:
            missing = [ix for ix in allix if ix not in done]
            if missing:
                raise SystemExit(f"{cpath}: points {missing} not fitted yet; run the points phase first")
            todo, passes = [ix for ix in allix if ix not in checked1 and ix not in na], 1
        base = os.path.basename(cpath).replace(".json", "")
        for ix in todo:
            tag = f"part_{ix[0]}_{ix[1]}"
            part = dict(raw, output_dir=raw["output_dir"] + f"__{tag}")
            p_out = os.path.join(REPO, part["output_dir"], "asimov")
            if os.path.isdir(p_out):
                shutil.rmtree(p_out)            # a part starts from the plane's current state
            os.makedirs(p_out)
            for f in ("fit.json", "fit.jsonl"):
                if os.path.exists(os.path.join(out_dir, f)):
                    shutil.copy2(os.path.join(out_dir, f), p_out)
            shutil.copy2(path, p_out)
            ppath = os.path.join(PARTS_DIR, f"{base}__{tag}.json")
            json.dump(part, open(os.path.join(REPO, ppath), "w"), indent=1)
            lines.append(f"{ppath} {ix[0]},{ix[1]} {passes}")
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
            ppath = os.path.join(parent, d, "asimov", os.path.basename(path))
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
    ap.add_argument("--phase", choices=["points", "repair"], default="points")
    ap.add_argument("--list", default=None)
    a = ap.parse_args()
    if a.action == "make":
        make(a.configs, a.phase, a.list)
    elif a.action == "merge":
        merge(a.configs)
    else:
        status(a.configs)


if __name__ == "__main__":
    main()
