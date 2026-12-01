"""
deepcore_bounds.py -- the IceCube DeepCore limits on L_e - L_mu and L_e - L_tau drawn in gray in the paper's Fig. of
the L_e - L_alpha limits (his go 2026-12-01: "Proceed", on the to-do item of 2026-11-28 "We will add previous bounds
later"). Writes three files to src/data/existing_bounds/ (columns log10(M/eV), log10(g'), excluded above):

  garg_2601.01220_fig1.txt
      Garg, Krishnamoorthi, Kumar & Agarwalla, arXiv:2601.01220 (Garg:2026gwx), Fig. 1: 90% C.L., L_e - L_mu (solid
      blue curve) and L_e - L_tau (dashed red curve), traced off the figure's raster image. The two curves coincide
      within the line width (their limits on the potential, 8.9e-15 and 9.2e-15 eV, Eq. (7), differ by 3%, so the
      couplings by 2%), and each hides part of the other, so one trace of the union of their pixels serves both models.
      Adapted from Mauricio's NuLRIEarth/resources/previous_limits/digitize_garg2026gwx.py (same axis calibration),
      which traced the blue curve above 10^-18.3 eV only; here over the whole axis (10^-35 eV up to where the curves
      leave the top).
  cardenas_2611.14642_{emu,etau}.txt
      Cardenas & Bustamante, arXiv:2611.14642 (Cardenas:2026vop): the observed 90% C.L. upper limits on g' at its 25
      masses, 1e-15 to 1e-9 eV, copied from its data release (NuLRIEarth/public_repo/data/limits.json, the C.L. its
      figures draw).

Both papers' g' is the coupling of our Eq. (lag_le): charges +1 for e and nu_e, -1 for nu_alpha (Cardenas: its
Lagrangian, Eq. (lagrangian) of its main.tex, with charge factor k = 1; Garg: the "effective coupling" of L_e - L_alpha,
the axis on which Cardenas Fig. 1 draws Garg's curve).

  python tools/deepcore_bounds.py [--pdf <2601.01220 PDF>] [--earth <NuLRIEarth/public_repo/data/limits.json>]
"""
import argparse
import json
import os
import subprocess
import tempfile

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(REPO, "src", "data", "existing_bounds")
EARTH = os.path.expanduser("~/Research/NuLRIEarth")
PDF = os.path.join(EARTH, "resources", "biblio",
                   "2601.01220 First Constraints on Long-Range Neutrino Interactions using IceCube DeepCore.pdf")
LIMITS = os.path.join(EARTH, "public_repo", "data", "limits.json")

# Garg Fig. 1, raster 1825 x 1872 px: the left frame (10^-35 eV) at x = 305.5, 56.53 px per decade of mass (10^-30 and
# 10^-15 eV at x = 588.5 and 1436.5); 217.2 px per decade of coupling (10^-25 and 10^-30 at rows 368.5 and 1454.5);
# the top of the axes at row 187 (calibration of digitize_garg2026gwx.py)
LEFT, PX_DEC_X, PX_DEC_Y, TOP = 305.5, (1436.5 - 588.5) / 15.0, (1454.5 - 368.5) / 5.0, 187
# the arrows that hang below the curves at 10^-23.3 to 10^-22.6 eV (x = 955 to 1015): those columns are skipped (the
# curves are flat there)
ARROWS = (955, 1015)
# the legend box (its blue and red line samples would otherwise be picked up across a gap); the curves pass above it
LEGEND = (slice(830, 990), slice(570, 1460))
BLUE = lambda r, g, b: (b > 170) & (r < 90) & (g < 90)       # noqa: E731
RED = lambda r, g, b: (r > 200) & (g < 140) & (b < 90)        # noqa: E731


def log_mass(x):
    return -35.0 + (np.asarray(x, float) - LEFT) / PX_DEC_X


def log_coupling(y):
    return -25.0 - (np.asarray(y, float) - 368.5) / PX_DEC_Y


def trace(mask, x0, y0, step, x_stop):
    """(x, y, clipped) of the curve, column by column from (x0, y0), following the run of pixels nearest the row
    predicted from the last points found (their slope carries the trace across the gaps of a dashed curve and the
    columns where the other curve covers this one), within 40 px of it, plus 15 px for each empty column just passed
    (a dash gap at a bend; at most 100 px)."""
    out, x, miss = [], x0, 0
    while x != x_stop:
        if len(out) >= 2:
            xs, ys_ = np.array([p[0] for p in out[-8:]], float), np.array([p[1] for p in out[-8:]])
            slope = np.polyfit(xs, ys_, 1)[0] if np.ptp(xs) > 0 else 0.0
            y_pred = out[-1][1] + slope * (x - out[-1][0])
        else:
            y_pred = out[-1][1] if out else y0
        w = 40 + 15 * min(miss, 4)
        lo, hi = int(max(y_pred - w, TOP)), int(min(y_pred + w, 1669))
        if ARROWS[0] <= x <= ARROWS[1]:
            x += step
            continue
        ys = np.nonzero(mask[lo:hi, x])[0] + lo
        if len(ys):
            runs = np.split(ys, np.nonzero(np.diff(ys) > 2)[0] + 1)
            run = min(runs, key=lambda q: abs(q.mean() - y_pred))
            y = 0.5 * (run.min() + run.max())
            out.append((x, y, run.min() <= TOP + 1))
            miss = 0
        elif y_pred < TOP + 13:
            break                                    # the curve has left the axes at the top
        else:
            miss += 1
        x += step
    return out


def garg(pdf):
    """Writes garg_2601.01220_fig1.txt."""
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdfimages", "-png", "-f", "1", "-l", "1", pdf, os.path.join(tmp, "fig")], check=True)
        im = np.asarray(Image.open(os.path.join(tmp, "fig-000.png")).convert("RGB")).astype(int)
    if im.shape[:2] != (1872, 1825):
        raise ValueError(f"{pdf}: Fig. 1 image is {im.shape[1]} x {im.shape[0]} px, not 1825 x 1872")
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mask = BLUE(r, g, b) | RED(r, g, b)
    mask[LEGEND] = False
    y0 = np.nonzero(mask[600:680, 900])[0]
    y0 = 600 + 0.5 * (y0.min() + y0.max())                          # the plateau at 10^-24 eV
    pts = trace(mask, 900, y0, -1, int(LEFT) + 2)[::-1] + trace(mask, 901, y0, 1, 1717)
    pts = [p for p in pts if not p[2]]                               # columns clipped by the top of the axes
    lm, lg = log_mass([p[0] for p in pts]), log_coupling([p[1] for p in pts])
    lg = np.array([np.median(lg[max(0, i - 2):i + 3]) for i in range(len(lg))])
    grid = np.arange(np.ceil(lm.min() * 50) / 50, lm.max(), 0.02)
    path = os.path.join(OUT, "garg_2601.01220_fig1.txt")
    np.savetxt(path, np.column_stack([grid, np.interp(grid, lm, lg)]), fmt="%.3f", delimiter="\t", header="\n".join([
        "Garg, Krishnamoorthi, Kumar & Agarwalla, arXiv:2601.01220 (Phys. Rev. D 114, 095042 (2026)), Fig. 1; curves: "
        "L_e - L_mu (solid blue) and L_e - L_tau (dashed red), 8-yr IceCube DeepCore, normal ordering; they coincide "
        "within the line width (potential limits 8.9e-15 and 9.2e-15 eV, their Eq. (7)): one trace of both",
        "C.L.: 90% (Fig. 1 caption)",
        "coupling convention: their 'effective coupling g'' of L_e - L_alpha = our g' (charges +1 for e, nu_e; "
        "-1 for nu_alpha); Cardenas & Bustamante, arXiv:2611.14642, Fig. 1, draws this curve on the same g'",
        "excluded side: above the curve (larger g' at fixed M)",
        "method: tools/deepcore_bounds.py traces the middle of the run of blue or red pixels in each column of the "
        "figure's raster image (pdfimages; axes calibrated on the major ticks: 56.53 px per decade of M, 217.2 px per "
        "decade of g'; legend and the arrows at 10^-23.3..-22.6 eV masked), running median over five columns; ends "
        "where the curves leave the top of the axes (g' = 10^-24.15)",
        "columns: log10(M/eV)  log10(g')"]))
    print(f"{path}: {len(grid)} points, M = 10^{grid[0]:.2f} to 10^{grid[-1]:.2f} eV")


def cardenas(limits):
    d = json.load(open(limits))
    m = np.array(d["mediator_mass_eV"], float)
    for key, sym in (("emu", "L_e - L_mu"), ("etau", "L_e - L_tau")):
        s = d["symmetries"][sym]
        if s["coupling"] != "g'" or s["charge_factor_k"] != 1.0:
            raise ValueError(f"{sym}: coupling {s['coupling']}, k = {s['charge_factor_k']}")
        g = np.array([np.nan if v is None else v for v in s["upper_limit"]["90"]["observed"]], float)
        ok = np.isfinite(g)
        path = os.path.join(OUT, f"cardenas_2611.14642_{key}.txt")
        np.savetxt(path, np.column_stack([np.log10(m[ok]), np.log10(g[ok])]), fmt="%.5f", delimiter="\t",
                   header="\n".join([
                       f"Cardenas & Bustamante, arXiv:2611.14642, 'Earth-sized tests of long-range neutrino "
                       f"interactions'; curve: {sym}, observed upper limit (8-yr IceCube DeepCore, potential along "
                       f"each path through the Earth)",
                       "C.L.: 90% (Delta chi^2 = 1.64, one-sided; the C.L. of its figures)",
                       "coupling convention: g' of its Lagrangian, charges +1 for e and nu_e, -1 for nu_alpha (charge factor k = 1) "
                       "= our g'",
                       "excluded side: above the curve (larger g' at fixed M)",
                       f"method: copied from its data release (data/limits.json, upper_limit['90']['observed']; "
                       f"repository {d['paper'].get('repository', '')}) by tools/deepcore_bounds.py; "
                       f"{int((~ok).sum())} masses without a limit left out",
                       "columns: log10(M/eV)  log10(g')"]))
        print(f"{path}: {ok.sum()} points, M = 10^{np.log10(m[ok][0]):.2f} to 10^{np.log10(m[ok][-1]):.2f} eV")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pdf", default=PDF)
    ap.add_argument("--earth", default=LIMITS)
    a = ap.parse_args(argv)
    garg(a.pdf)
    cardenas(a.earth)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
