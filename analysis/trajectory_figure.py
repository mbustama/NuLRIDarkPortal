"""
trajectory_figure.py -- the paper's figure of the six species along the trip (2026-11-07, Mauricio's request: the flux
of each flavor of neutrinos and antineutrinos vs. position, from the sources to the detector, for every family of
models; columns lined up with Fig. 3's panels, the Universe, the Milky Way, near the Sun, inside the Earth).
compute() runs src/dp_trajectory.py's stages for the benchmarks (sources in one redshift shell, one observed energy)
and caches them in output/analysis/trajectory_figure.npz; figure() draws from the cache. Called from
notebooks/paper_figures.ipynb (Sec. 8), in the repository's style (analysis.figure_style.use() first).

Benchmarks (2026-11-22, his choice: the examples of the ingredients figure, Fig. 7, in every illustrative figure; the
1e-26 eV row dropped), one row each, ordered by where along the trip they act:
  si     -- secret interactions, a Majorana scalar on nu_tau, 10 MeV, g = 0.18: absorption in the Universe;
  dp     -- the dark portal on nu_tau (u_tau = 1/sqrt 2, g_D = 1.124e-6: g_D |U_tau4|^2 = 5.62e-7), 1e-3 eV: decays
            and scatterings on the relics in the Universe;
  le_20  -- L_e - L_mu, 1e-20 eV, g' = 1e-21: decays in the Universe; the Milky Way's potential turns the states into
            flavors and opens decays into antineutrinos.
The cache of 2026-11-22 (trajectory_figure_fig7.npz) comes from Tycho runs of compute() with these parameters, one
row per campaign checkout (nulri_refit_set for si, nulri_set1_sm for dp and le_20; ~/stage_scan/species_fig7.py).
"""
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CACHE = os.path.join(REPO, "output", "analysis", "trajectory_figure_fig7.npz")
#: The sources' redshift shell and the observed energy (eV) of every row.
SHELL = (1.8, 2.2)
E_OBS = 5e14
#: The lightest neutrino mass (eV; normal ordering), the smallest the fits allow; cores of the local runs.
M_LIGHTEST = 1e-6
N_CORES = 4
#: The grid: 10 TeV to 30 PeV, as the method figures (method_figures.GRID), finer in energy than the redshift grid.
#: The top (30.6 PeV) puts a grid point at exactly E_OBS = 500 TeV, the 59th of 120 (his choice 2026-11-28: 500 TeV,
#: not the 495 TeV nearest it on a grid that ended at 30 PeV).
GRID = {"E_min_eV": 1e13, "E_max_eV": 1e13 * 50.0 ** (119.0 / 58.0), "n_E_bins": 120, "n_z_bins": 80}

ROWS = [("si", r"Secret interactions: scalar on $\nu_\tau$, Majorana $\nu$, $M = 10$ MeV, $g = 0.18$"),
        ("dp", r"Dark portal: coupled to $\nu_\tau$, $M = 10^{-3}$ eV, $g_D |U_{\tau 4}|^2 = 5.6 \times 10^{-7}$"),
        ("le_20", r"Lepton-number $L_e - L_\mu$: $M = 10^{-20}$ eV (range 132 AU), $g' = 10^{-21}$"),
        # the same mass with a weaker coupling, where the Sun's potential sets the flavor (his request, 2026-11-28)
        ("le_24", r"Lepton-number $L_e - L_\mu$: $M = 10^{-20}$ eV (range 132 AU), $g' = 10^{-24}$")]
#: The zoom-in insets of the last column (his request, 2026-11-28): row key -> (y range, inset place in axes fraction).
INSETS = {"si": ((0.0032, 0.0037), (0.30, 0.38, 0.62, 0.40)),
          "le_24": ((0.2120, 0.2176), (0.30, 0.22, 0.62, 0.40))}
FLAVOR_COLORS = ["#d95f02", "#7570b3", "#1b9e77"]
FLAVORS = [r"$\nu_e$", r"$\nu_\mu$", r"$\nu_\tau$"]
ANTI_DASH = (0, (3.2, 1.6))
#: Fig. 3's panels (analysis.trip_illustration.PANELS, inches across 7.0) and titles.
FIG3 = [(0.04, 2.62), (2.80, 4.30), (4.48, 5.40), (5.58, 6.96)]
TITLES = ["The Universe", "The Milky Way", "Near the Sun", "Inside the Earth"]


def _solver():
    sys.path.insert(0, os.path.join(REPO, "src"))
    os.environ.setdefault("TQDM_DISABLE", "1")
    import dark_portal_solver as dps
    import dp_trajectory as tj
    return dps, tj


def _mixing():
    with open(os.path.join(REPO, "analysis", "configs", "campaign_ml", "now_ic26", "le_lmu_mev.json")) as f:
        return json.load(f)["solver"]["standard_mixing"]


def _params(key, grid):
    dps, _ = _solver()
    base = {"cosmology": {"m_lightest_eV": M_LIGHTEST}, "standard_mixing": _mixing(), "source": {"p_index": 2.5},
            "grid": grid, "execution": {"n_cores": N_CORES, "verbose": 0}}
    if key == "si":
        cfg = dict(base, secret_interactions={"enabled": True, "mediator": "scalar", "neutrino_type": "majorana",
                                              "m_phi_eV": 1e7, "g_phi": 0.18, "texture": "tau"})
    elif key == "dp":
        cfg = dict(base, model={"name": "dark_portal"},
                   dark_portal={"m_Zd_eV": 1e-3, "g_D": 2 * 5.62e-7, "u_e": 0.0, "u_mu": 0.0, "u_tau": 2 ** -0.5,
                                "epsilon_prime": 0.0, "use_debye_screening": True, "thermal_products": True})
    else:
        m, g = {"le_20": (1e-20, 1e-21), "le_24": (1e-20, 1e-24)}[key]
        cfg = dict(base, model={"name": "L_e-L_mu"},
                   dark_portal={"m_Zd_eV": m, "g_D": g, "u_e": 0.0, "u_mu": 0.0, "u_tau": 0.0, "epsilon_prime": 0.0})
    return dps.build_solver_params(cfg)


#: Per row, the grid's changes: secret interactions on 4 (n - 1) + 1 energies (the default grid's nodes among them,
#: so the same observed energy): dp_si's redshift step is one energy bin, and a resonance that absorbs fully refills
#: the flux one bin at a time -- finer bins, finer steps (sub-steps within a bin show the bins as a staircase instead)
ROW_GRID = {"si": {"n_E_bins": 4 * (GRID["n_E_bins"] - 1) + 1}}


def compute(path=CACHE, grid=None, keys=None):
    """Every row's species along the trip at the observed energy nearest E_OBS: per row, the positions and the fluxes
    (2 kinds, N_pos, 3 flavors) of each stage, saved to `path`."""
    _, tj = _solver()
    grid = dict(GRID, **(grid or {}))
    out = dict(np.load(path)) if (keys and os.path.exists(path)) else {}
    # every row at the default grid's energy nearest E_OBS (a node of the finer rows' grids too)
    E0 = np.geomspace(grid["E_min_eV"], grid["E_max_eV"], grid["n_E_bins"])
    E_target = float(E0[np.argmin(np.abs(np.log(E0 / E_OBS)))])
    for key, _ in ROWS:
        if keys and key not in keys:
            continue
        E, p = _params(key, dict(grid, **ROW_GRID.get(key, {})))
        i = int(np.argmin(np.abs(np.log(E / E_target))))
        u = tj.universe(E, p, source_z=SHELL)
        out[f"{key}/E"] = E[i]
        out[f"{key}/z"] = u["z"]
        out[f"{key}/universe"] = np.stack([u["F_nu"][:, i], u["F_nb"][:, i]])
        if not u["si"]:
            ga = tj.galaxy(E, p, u)
            su = tj.sun(E, u, ga)
            ea = tj.earth(E, u, su)
            for name, x, d in (("galaxy", ga["d_kpc"], ga), ("sun", su["x_au"], su), ("earth", ea["l_km"], ea)):
                out[f"{key}/{name}_x"] = x
                out[f"{key}/{name}"] = np.stack([d["F_nu"][:, i], d["F_nb"][:, i]])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **out)
    return out


def load(path=CACHE):
    return dict(np.load(path)) if os.path.exists(path) else compute(path)


def figure(data=None):
    """The figure: one row per benchmark, one column per stage of the trip (Fig. 3's), the flux of each species over
    the total once the shell's sources stop emitting."""
    d = data or load()
    W = 7.0
    left, right = 0.62, 0.16
    scale = (W - left - right) / (FIG3[-1][1] - FIG3[0][0])
    cols = [(left + (a - FIG3[0][0]) * scale, (b - a) * scale) for a, b in FIG3]
    top, bottom, rgap = 0.55, 0.66, 0.32      # his layout of 2026-11-22: rows further apart; legend in the first panel
    rh = 1.35 if len(ROWS) > 3 else 1.68      # row height (inches); the figure's height follows from the rows
    H = top + bottom + rgap * (len(ROWS) - 1) + rh * len(ROWS)
    L_chord = float(d["le_20/earth_x"][-1])
    fig = plt.figure(figsize=(W, H))
    for r, (key, label) in enumerate(ROWS):
        y0 = H - top - (r + 1) * rh - r * rgap
        axs = [fig.add_axes([x / W, y0 / H, w / W, rh / H]) for x, w in cols]
        z, U = d[f"{key}/z"], d[f"{key}/universe"]
        norm = U[:, int(np.argmax(z <= SHELL[0]))].sum()
        stages = [(z, U)]
        if f"{key}/galaxy" in d:
            S = d[f"{key}/sun"]
            stages += [(np.maximum(d[f"{key}/galaxy_x"], 2e-3), d[f"{key}/galaxy"]),
                       # no potential acts beyond the Sun path's start: the Galaxy's end out to the panel's edge
                       (np.concatenate([[1e4], np.maximum(d[f"{key}/sun_x"], 5e-5)]),
                        np.concatenate([S[:, :1], S], axis=1)),
                       (d[f"{key}/earth_x"], d[f"{key}/earth"])]
        else:                       # secret interactions: no potential, no local process; the arrival, unchanged
            last = np.repeat(U[:, -1:], 2, axis=1)
            stages += [(np.array([30.0, 2e-3]), last), (np.array([1e4, 5e-5]), last), (np.array([0.0, L_chord]), last)]
        ymax = 0.0
        for ax, (x, F) in zip(axs, stages):
            for s, ls in ((0, "-"), (1, ANTI_DASH)):
                for f in range(3):
                    y = F[s, :, f] / norm
                    ax.plot(x, y, color=FLAVOR_COLORS[f], ls=ls, lw=1.5 if s == 0 else 1.2)
                    ymax = max(ymax, float(np.max(y)))
        if key in INSETS:                  # zoom into the last panel, where the species lie close together
            (ylo, yhi), place = INSETS[key]
            x, F = stages[-1]
            ins = axs[-1].inset_axes(place)
            for s, ls in ((0, "-"), (1, ANTI_DASH)):
                for f in range(3):
                    ins.plot(x, F[s, :, f] / norm, color=FLAVOR_COLORS[f], ls=ls, lw=1.2 if s == 0 else 1.0)
            ins.set_xlim(0.0, L_chord)
            ins.set_ylim(ylo, yhi)
            ins.set_xticks([])
            ins.set_yticks([ylo + 0.2 * (yhi - ylo), yhi - 0.2 * (yhi - ylo)])
            ins.yaxis.set_major_formatter(plt.FormatStrFormatter("%.4f" if yhi < 0.01 else "%.3f"))
            ins.tick_params(labelsize=6, length=2.0, width=0.5, pad=1)
            ins.minorticks_off()
            # the zoomed region and four leaders, one from each of its corners to the inset's (his request)
            ax = axs[-1]
            ax.add_patch(Rectangle((0.0, ylo), L_chord, yhi - ylo, fill=False, ec="0.4", lw=0.6, zorder=5))
            for (xa, ya), (xb, yb) in zip([(0.0, ylo), (L_chord, ylo), (0.0, yhi), (L_chord, yhi)],
                                          [(0, 0), (1, 0), (0, 1), (1, 1)]):
                ax.add_artist(ConnectionPatch(xyA=(xa, ya), coordsA=ax.transData, xyB=(xb, yb),
                                              coordsB=ins.transAxes, color="0.4", lw=0.6, zorder=5))
        for c, ax in enumerate(axs):
            ax.set_ylim(0.0, 1.12 * ymax)
            ax.tick_params(labelsize=8, which="major", length=3.0, width=0.6, pad=2)
            ax.tick_params(axis="x", which="major", pad=4)          # the x labels further from the axis
            ax.tick_params(which="minor", length=1.5, width=0.5)
            if c > 0:
                ax.set_yticklabels([])
            if r < len(ROWS) - 1:
                ax.set_xticklabels([])
            if r == 0:
                fig.text((cols[c][0] + 0.5 * cols[c][1]) / W, (y0 + rh + 0.3) / H, TITLES[c], fontsize=10,
                         ha="center", va="bottom")
        if r == 0:
            ax_legend = axs[0]
        axs[0].set_xlim(SHELL[1], 0.0)
        axs[0].axvspan(SHELL[0], SHELL[1], color="0.9", lw=0, zorder=0)
        axs[1].set_xscale("log")
        axs[1].set_xlim(30.0, 2e-3)
        axs[1].set_xticks([10.0, 1.0, 0.1, 0.01])
        axs[2].set_xscale("log")
        axs[2].set_xlim(1e4, 5e-5)
        axs[2].set_xticks([1e3, 1e0, 1e-3])
        axs[3].set_xlim(0.0, L_chord)
        axs[3].set_xticks([0, 2000, 4000, 6000, 8000])
        axs[3].xaxis.set_minor_locator(plt.MultipleLocator(1000))
        if r < len(ROWS) - 1:              # tick labels on the bottom row only (set_xticks above re-enables them)
            for ax in axs:
                ax.tick_params(labelbottom=False)
        fig.text(cols[0][0] / W, (y0 + rh + 0.05) / H, label, fontsize=8.5, va="bottom", ha="left")
        if r == 0:
            axs[0].text(np.mean(SHELL), 0.5 * ymax, "Sources", rotation=90, ha="center", va="center", fontsize=7.5,
                        color="0.4")
        if r == len(ROWS) - 1:
            axs[0].set_xlabel(r"Redshift, $z$", fontsize=10)
            axs[1].set_xlabel("Distance to\nthe Sun [kpc]", fontsize=10)
            axs[2].set_xlabel("Distance to\nthe Earth [AU]", fontsize=10)
            axs[3].set_xlabel("Distance inside\nthe Earth [km]", fontsize=10)
    # one y label for all rows, on one line
    y_lo = bottom / H
    y_hi = (H - top) / H
    # the axis labels at the column titles' size, the y label nearer the axis (his requests, 2026-11-28)
    fig.text(0.018, 0.5 * (y_lo + y_hi), "Flux of each species / total at emission", rotation=90, ha="left",
             va="center", fontsize=10)
    handles = [Line2D([], [], color=FLAVOR_COLORS[f], lw=1.5, label=FLAVORS[f]) for f in range(3)]
    handles += [Line2D([], [], color="k", lw=1.5, ls="-", label=r"$\nu$"),
                Line2D([], [], color="k", lw=1.2, ls=ANTI_DASH, label=r"$\bar\nu$")]
    # two legends in the first panel (his request): the flavors, then neutrinos and antineutrinos below them
    kw = dict(fontsize=8, frameon=True, edgecolor="k", fancybox=False, handlelength=2.0, borderaxespad=0.4)
    leg1 = ax_legend.legend(handles=handles[:3], loc="upper right", **kw)
    leg1.get_frame().set_linewidth(0.6)
    ax_legend.add_artist(leg1)
    # the second box right under the first, measured after drawing (a fixed anchor overlapped when the labels changed)
    fig.canvas.draw()
    bb = leg1.get_window_extent(fig.canvas.get_renderer()).transformed(ax_legend.transAxes.inverted())
    kw2 = dict(kw, borderaxespad=0.0)
    leg2 = ax_legend.legend(handles=handles[3:], loc="upper right", bbox_to_anchor=(bb.x1, bb.y0 - 0.03), **kw2)
    leg2.get_frame().set_linewidth(0.6)
    return fig
