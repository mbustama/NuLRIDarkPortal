"""Configs of the rerun with the decays from the Sun on (2026-12-06; docs/dev/SUN_EARTH_DECAYS_2026-12-06.md): the
campaign_final_sm planes' points where step 1 found the decays acting (depth >= 1e-3, output/analysis/
sun_earth_decay_scan.json) between 0.5 dex below them and 1 dex above each column's stored 95% edge, on the planes' own
grid (couplings 0.5 dex apart; from 0.5 dex below the lower of that and the edge, 2026-12-06). One point per chain
(exact_profile.chain_length 1: every worker busy). Two mass columns per config (the runner needs nx >= 2: the column and the next grid
mass), at most 8 couplings (16 points, one worker each); the campaign's settings otherwise.

  python tools/mk_sun_decay_configs.py <limits export root> <scan json> [out folder]   -> analysis/configs/<out>/*.json

2026-12-08: the heavy mediators (0.01 eV-1 keV, decays inside the Earth; out folder campaign_sdh, scan
scratch_earthdec/scan_lattice.json, the same rules).
"""
import copy
import json
import math
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [REPO, os.path.join(REPO, "src")]
from analysis import exclusion as ex  # noqa: E402

PLANES = [("now_ic26", "now_icecube"), ("proj_future", "proj_future_planA")]
MODELS = [("le_lmu", "L_e-L_mu"), ("le_ltau", "L_e-L_tau")]
CFG = os.path.join(REPO, "analysis", "configs", "campaign_final_sm")
OUT = os.path.join(REPO, "analysis", "configs", "campaign_sd")   # the default out folder
MAX_NY = 8


def _set_conversion():
    """tools/make_set_configs.SETS: the data sets of the stored limits (now_icecube: the released MESE grid, flavors
    weighted by MESE's events over 5 TeV-10 PeV, the combined-fit segments; proj_future_planA: All8 with the
    antineutrino share free). 2026-12-06: the rerun's first configs took the blocks before this conversion (the
    older surface, flux weighting over 10 TeV-30 PeV; All8_base, share fixed) -- not the stored limits' likelihood."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_set_configs", os.path.join(REPO, "tools", "make_set_configs.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SETS


def main(root, scan_path, out_name="campaign_sd"):
    global OUT
    OUT = os.path.join(REPO, "analysis", "configs", out_name)
    SETS = _set_conversion()
    scan = json.load(open(scan_path))
    E = np.array(scan["E"])
    fit = (E >= 1e13) & (E <= 1e16)
    os.makedirs(OUT, exist_ok=True)
    names = []
    for model, mname in MODELS:
        dep = {}
        for r in scan["res"]:
            if r["model"] != mname:
                continue
            v = max(np.array(r["sun_depth"])[fit].max(), np.array(r["earth_depth"])[fit].max())
            k = (r["lm"], r["lg"])
            dep[k] = max(dep.get(k, 0.0), v)
        for cdir, edir in PLANES:
            for suf in ("", "_fx"):
                plane = f"{model}_ul{suf}"
                path = ex.plane(root, edir, plane)
                summ = json.load(open(path))
                x = np.round(np.log10(summ["grids"][0]), 6)
                y = np.round(np.log10(summ["grids"][1]), 6)
                lx, G, F, _, _ = ex.field(path)
                Fv = np.ma.filled(F, np.nan)
                valid = ~np.ma.getmaskarray(F)
                cols = {}
                for lm in x:
                    lows = [lg for (m, lg), v in dep.items() if abs(m - lm) < 0.01 and v >= 1e-3]
                    if not lows:
                        continue
                    j = int(np.argmin(abs(lx - lm)))
                    e = np.where((Fv[:, j] > 0) & valid[:, j])[0]
                    edge = G[e[0]] if len(e) else y[-1]
                    # from 0.5 dex below the lower of the decays' onset and the stored edge (2026-12-06: the rerun's
                    # fits find chi^2 ~0.2 below the stored ones at no effect, so a stored edge left outside the window
                    # could move with the merged column minimum), to 1 dex above the edge
                    sel = y[(y >= min(min(lows), edge) - 0.5 - 1e-9) & (y <= edge + 1.0 + 1e-9)]
                    if len(sel):
                        cols[float(lm)] = (float(sel.min()), float(sel.max()))
                done = set()
                for lm in sorted(cols):
                    if lm in done:
                        continue
                    pair = [lm] + ([lm + 1.0] if (lm + 1.0) in cols else [])
                    done.update(pair)
                    lo = min(cols[m][0] for m in pair)
                    hi = max(cols[m][1] for m in pair)
                    ys = np.arange(lo, hi + 1e-9, 0.5)
                    base = next(f for f in sorted(os.listdir(os.path.join(CFG, cdir)))
                                if f.startswith(plane + "__b") and _covers(os.path.join(CFG, cdir, f), lm))
                    d0 = json.load(open(os.path.join(CFG, cdir, base)))
                    for c0 in range(0, len(ys), MAX_NY):
                        yy = ys[c0:c0 + MAX_NY]
                        if len(yy) == 1:
                            yy = np.array([yy[0], yy[0] + 0.5])
                        d = copy.deepcopy(d0)
                        # the stored limits' data set (make_set_configs.convert's rule)
                        st = SETS[edir]
                        data = json.loads(json.dumps(st["data"]))
                        if edir in ("now_mese_dr2", "proj_future_planA") and "flavor_band_eV" in d["data"]:
                            data["flavor_band_eV"] = d["data"]["flavor_band_eV"]
                        d["data"] = data
                        d["parameters"] = dict(d["parameters"], **st["parameters"])
                        pl = d["planes"][0]
                        pl.update(x_range=[10 ** lm, 10 ** (lm + 1.0)], nx=2, y_range=[10 ** yy[0], 10 ** yy[-1]],
                                  ny=len(yy))
                        name = f"{plane}_m{int(round(lm))}_g{yy[0]:.1f}".replace("-", "m").replace(".", "p")
                        d["name"] = name
                        # one point per chain (2026-12-06: chains of 8 along <= 8 couplings left 14 of 16 workers idle);
                        # each point from the global best fit, then the repair passes' neighbours as before
                        d.setdefault("exact_profile", {})["chain_length"] = 1
                        d["_comment"] = (f"Rerun with the decays from the Sun on (2026-12-06) from campaign_final_sm/"
                                         f"{cdir}/{base}: masses 1e{lm:g}, 1e{lm + 1:g} eV, couplings "
                                         f"1e{yy[0]:.1f}..1e{yy[-1]:.1f}.")
                        d["output_dir"] = f"output/analysis/{out_name}/{edir}/{name}"
                        json.dump(d, open(os.path.join(OUT, f"{edir}__{name}.json"), "w"), indent=1)
                        names.append(f"{edir}__{name}")
    open(os.path.join(OUT, "list.txt"), "w").write("\n".join(names) + "\n")
    n_pts = sum(2 * json.load(open(os.path.join(OUT, n + ".json")))["planes"][0]["ny"] for n in names)
    print(f"{len(names)} configs, {n_pts} points -> {OUT}/list.txt")


def _covers(path, lm):
    pl = json.load(open(path))["planes"][0]
    a, b = math.log10(pl["x_range"][0]), math.log10(pl["x_range"][1])
    return a - 1e-9 <= lm <= b + 1e-9


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
