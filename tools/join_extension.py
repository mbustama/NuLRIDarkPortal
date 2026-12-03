"""
join_extension.py -- the ultralight dark-portal planes of the final campaign joined with their extension below
g_D = 1e-8 (2026-12-01; his go 2026-11-30, "Yes, launch it", and 2026-12-01, "Yes, update Fig. 12").

The extension (Tycho checkout nulri_set1_final, campaign_ext, 2026-11-30 to 12-01) computed the planes dp_<flavor>_ul
and dp_<flavor>_ul_fx at couplings from 10^-15.75 up to 10^-8 and masses from 1e-9 eV up to 1e-3 eV (forecasts) or
1e-4 eV (today's data), on the final campaign's lattice (quarter decades in g, one mass per decade). Its plane
summaries are kept in the limits export, under <limits>/nulri_set1_final/campaign_ext/<data set>/<plane>/<part>/.

Each joined plane:
  - holds every lattice point of both campaigns; a point that both computed keeps its smaller chi^2, as
    tools/export_limits.py joins blocks (the two agree there to |dchi^2| <= 0.11);
  - starts at the extension's lightest mass, 1e-9 eV: the final campaign's lighter columns stop at g = 1e-8, where
    they are already excluded, so a reading below it would not hold;
  - keeps the final campaign's no-effect chi^2 (chi2_sm) and not-modelled lines.
Written, as tools/export_limits.py writes a plane, to <limits>/nulri_set1_final/campaign_final_ext/<data set>/<plane>/
{data/plane_m_Zd_eV_g_D_trace.json, limits.json}, plus index.json.

  python tools/join_extension.py [--limits output/analysis/limits_20261127]
"""
import argparse
import glob
import json
import os
import sys
import tempfile

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(REPO, "src"), REPO, os.path.join(REPO, "tools")]
from analysis import exclusion as ex  # noqa: E402
import export_limits  # noqa: E402

CHECKOUT = "nulri_set1_final"
MAIN, EXT, OUT = "campaign_final", "campaign_ext", "campaign_final_ext"
DATASETS = ("now_icecube", "proj_future_planA")


def lattice(path):
    """(names, {(k, q): chi2}, chi2_sm) of a plane summary, with k = 4 log10 m and q = 4 log10 g (integers)."""
    s = json.load(open(path))
    pts = {}
    for i, m in enumerate(s["grids"][0]):
        for j, g in enumerate(s["grids"][1]):
            v = s["chi2"][i][j]
            if v is None or not np.isfinite(v):
                continue
            k, q = 4 * np.log10(m), 4 * np.log10(g)
            if abs(k - round(k)) > 1e-6 or abs(q - round(q)) > 1e-6:
                raise ValueError(f"{path}: ({m}, {g}) is off the quarter-decade lattice")
            pts[(int(round(k)), int(round(q)))] = float(v)
    return s["names"], pts, s.get("chi2_sm")


def write_block(d, names, pts):
    """A plane summary of the points `pts` on the lattice, in directory `d` (a block that export_limits reads)."""
    ks, qs = sorted({k for k, _ in pts}), sorted({q for _, q in pts})
    chi = [[pts.get((k, q)) for q in qs] for k in ks]
    os.makedirs(d, exist_ok=True)
    json.dump(dict(kind="plane", names=names, grids=[[10 ** (k / 4) for k in ks], [10 ** (q / 4) for q in qs]],
                   log=[True, True], chi2=chi), open(os.path.join(d, f"plane_{names[0]}_{names[1]}.json"), "w"))


def join(root, ds, name, tmp):
    """Join plane `name` of data set `ds` under `root` (<limits>/<checkout>); returns limits.json's content."""
    main_path = ex.plane(os.path.join(root, MAIN), ds, name)
    parts = sorted(glob.glob(os.path.join(root, EXT, ds, name, "*", "*", "plane_*.json")))
    if not main_path or not parts:
        raise FileNotFoundError(f"{ds}/{name}: main plane {main_path or 'missing'}, {len(parts)} extension parts")
    names, main, sm = lattice(main_path)
    ext = {}
    for p in parts:
        n, pts, _ = lattice(p)
        if n != names:
            raise ValueError(f"{p}: axes {n}, not {names}")
        for key, v in pts.items():
            ext[key] = min(v, ext.get(key, np.inf))
    k0 = min(k for k, _ in ext)
    shared = sorted(set(main) & set(ext))
    dmax = max(abs(main[key] - ext[key]) for key in shared) if shared else None
    dirs = [os.path.join(tmp, ds, name, MAIN, "data")]
    write_block(dirs[0], names, {key: v for key, v in main.items() if key[0] >= k0})
    labels = {dirs[0]: f"{MAIN}/{ds}/{name}"}
    for p in parts:
        part = os.path.relpath(os.path.dirname(p), os.path.join(root, EXT, ds, name))
        d = os.path.join(tmp, ds, name, part.replace(os.sep, "__"), "data")
        write_block(d, names, {key: v for key, v in lattice(p)[1].items()})
        dirs.append(d)
        labels[d] = f"{EXT}/{ds}/{name}/{part}"
    main_lim = json.load(open(os.path.join(os.path.dirname(os.path.dirname(main_path)), "limits.json")))
    res = export_limits.export(os.path.join(ds, name), dirs, os.path.join(root, OUT), chi2_sm=sm,
                               not_modelled=main_lim.get("not_modelled"))
    for b in res["blocks"]:
        b["dir"] = labels[b["dir"]]
    res["joined"] = (f"{MAIN} (masses from 1e{k0 / 4:g} eV) and {EXT}: a point in both keeps its smaller chi^2; "
                     f"chi2_sm and not_modelled from {MAIN} (tools/join_extension.py)")
    res["shared_points"] = len(shared)
    res["max_abs_dchi2_shared"] = dmax
    json.dump(res, open(os.path.join(root, OUT, ds, name, "limits.json"), "w"), indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--limits", default=os.path.join(REPO, "output", "analysis", "limits_20261127"))
    a = ap.parse_args(argv)
    root = os.path.join(a.limits, CHECKOUT)
    index = []
    with tempfile.TemporaryDirectory() as tmp:
        for ds in DATASETS:
            for name in sorted(os.listdir(os.path.join(root, EXT, ds))):
                r = join(root, ds, name, tmp)
                low = [c["lowest_excluded_log10_g"] for c in r["columns"] if c.get("lowest_excluded_log10_g") is not None]
                index.append({"plane": f"{ds}/{name}", "blocks": len(r["blocks"]), "shared_points": r["shared_points"],
                              "max_abs_dchi2_shared": r["max_abs_dchi2_shared"],
                              "limit_below_grid": any(c.get("limit_below_grid") for c in r["columns"])})
                print(f"{ds}/{name}: {len(r['blocks'])} blocks, {r['shared_points']} shared points "
                      f"(max |dchi2| {r['max_abs_dchi2_shared']:.3f}), lowest excluded log10 g {min(low):.2f}, "
                      f"excluded down to the grid's bottom: {index[-1]['limit_below_grid']}", flush=True)
    json.dump(index, open(os.path.join(root, OUT, "index.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
