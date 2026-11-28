"""
stops_spectra_figure.py -- the paper's figure of the energy spectrum of each flavor at the stops of the trip
(2026-11-28, Mauricio's request: "a figure that shows how the energy spectrum of each flavor changes at each of the
four steps ... analogous to Fig. 6"; it replaces the appendix on the flux at each stage, whose two L_e - L_mu cases
were not the paper's examples). One row per example of the ingredients figure (Fig. 7; analysis.three_classes_figure
.COLUMNS, the same solver settings: the final campaigns' configurations, extragalactic sources only), ordered as in
Fig. 6 (analysis.trajectory_figure.ROWS); one column per stop of dark_portal_solver.flux_stops: arriving at the Milky
Way, after it, near the Earth (after the Sun, the Moon and the Earth's exterior), at the detector. Each panel: the
flux of each flavor, neutrinos plus antineutrinos, over the all-flavor flux without a new interaction.

compute() runs flux_stops for the L_e - L_mu and dark-portal examples on the grid that the solver extends above its
top (_grid_extension), so that every stop holds the neutrinos injected above 30 PeV, as the detector's flux does; it
takes the secret interactions' flux and every reference without a new interaction from three_classes_figure's cache
(secret interactions at 10 MeV act only in the Universe: no potential, no decay, no Galactic process, so every stop
is the arrival; flux_stops does not follow their path). It checks that its detector flux matches that cache's.
figure() draws from output/analysis/stops_spectra_figure.npz. Called from notebooks/paper_figures.ipynb, in the
repository's style (analysis.figure_style.use() first).
"""
import copy
import json
import os
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CACHE = os.path.join(REPO, "output", "analysis", "stops_spectra_figure.npz")
#: The stops at the end of each stage of Fig. 6, titled as its columns (his request, 2026-11-28: the same titles).
STOPS = [("universe", "The Universe"), ("galaxy", "The Milky Way"), ("earth", "Near the Sun"),
         ("detector", "Inside the Earth")]
#: Rows as in Fig. 6 (trajectory_figure.ROWS): where along the trip each example acts, first to last; then L_e - L_mu
#: at the same mass with a weaker coupling, where the Sun's potential sets the flavor (his request, 2026-11-28: "add a
#: fourth row with g' = 1e-24"; the case of the appendix this figure replaces).
ROW_KEYS = ["si", "dp", "le", "le24"]
#: Extra rows: key, the column of three_classes_figure.COLUMNS whose settings it takes, its values.
EXTRA = [("le24", "le", dict(m_Zd_eV=1e-20, g_D=1e-24))]
#: Each row's key in trajectory_figure.ROWS, whose labels this figure shares with Fig. 6.
TJ_KEY = {"si": "si", "dp": "dp", "le": "le_20", "le24": "le_24"}
#: The gap (points) between the x label and the tick labels, as measured in Fig. 6.
X_GAP_PT = 4.0


def compute(n_cores=4, path=CACHE, rows=None):
    """The flux of each flavor at each stop, neutrinos and antineutrinos apart ((2, N_E, 3): kind, energy, flavor),
    for every row (or only `rows`, merged into the cache); the all-flavor references without a new interaction
    (N_E x 3, neutrinos plus antineutrinos); the energies (eV). The secret interactions' stops are their detector
    flux: at 10 MeV nothing acts on them after the Universe (no potential, no decay, no Galactic process)."""
    sys.path[:0] = [REPO, os.path.join(REPO, "src")]
    os.environ.setdefault("TQDM_DISABLE", "1")
    import dark_portal_solver as dps
    from analysis import three_classes_figure as tc
    from analysis.model import split_analysis_keys

    ref = np.load(tc.CACHE)
    E = ref["E"]
    N = len(E)
    out = dict(np.load(path)) if (rows and os.path.exists(path)) else {}
    out["E"] = E
    cols = {c[0]: c for c in tc.COLUMNS}
    todo = [(key, cfg, sec, values) for key, cfg, sec, values, _, _ in tc.COLUMNS]
    todo += [(key, cols[src][1], cols[src][2], values) for key, src, values in EXTRA]
    for key, cfg, sec, values in todo:
        if rows and key not in rows:
            continue
        # no new interaction: the same for every row of a family
        out[f"{key}/none"] = ref[f"{key if key in cols else key[:2]}_none"]
        base = copy.deepcopy(split_analysis_keys(json.load(open(os.path.join(tc.CONFIGS, cfg)))["solver"])[0])
        base["galactic"] = dict(base.get("galactic", {}), enabled=False)
        base["execution"] = {"n_cores": n_cores, "verbose": 0}
        E_cfg, p = dps.build_solver_params(tc._solver_params(base, values, sec, {}))
        if not np.allclose(E_cfg, E):
            raise ValueError(f"{key}: the configuration's grid differs from three_classes_figure's cache")
        p["show_progress"] = False
        E_run, k = dps._grid_extension(E, p)
        t0 = time.time()
        if key == "si":
            F_nu, F_nb = dps._flux_runs(E_run, p, dps._flux_setup(E_run, p), [(dps.injection_weights(p), None)])[0]
            st = {s: np.stack([F_nu, F_nb]) for s, _ in STOPS}
        else:
            st = dps.flux_stops(E_run, p, by_kind=True)
        print(f"{key}: {len(E_run)} bins (extension {k}) in {time.time() - t0:.0f} s", flush=True)
        for s, _ in STOPS:
            out[f"{key}/{s}"] = np.ascontiguousarray(st[s][:, :N])
        # the detector's flux against the ingredients figure's full calculation (same settings, one extension)
        if f"{key}_full" in ref:
            dev = np.max(np.abs(out[f"{key}/detector"].sum((0, 2)) / ref[f"{key}_full"].sum(1) - 1.0))
            print(f"{key}: detector vs three_classes full, max |ratio - 1| = {dev:.2e}", flush=True)
            out[f"{key}/check"] = dev
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **out)
    return out


def load(path=CACHE):
    return dict(np.load(path)) if os.path.exists(path) else compute(path=path)


def figure(data=None):
    """One row per case, one column per stage of Fig. 6, the flux at its end: each species' flux over the all-flavor
    flux without a new interaction (neutrinos solid, antineutrinos dashed, as in Fig. 6), and each flavor's share per
    kind without it (dotted; without a new interaction neutrinos and antineutrinos carry the same flavor shares, to
    the Standard Model potential in the Earth, below 3.3e-3 of a mass state's flavor share above 1 TeV, Sec. III).
    Layout, titles and label positions as Fig. 6's (trajectory_figure)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator
    sys.path[:0] = [REPO]
    from analysis import trajectory_figure as tj

    d = data or load()
    EG = d["E"] / 1e9
    labels = dict(tj.ROWS)
    W, rh = 7.0, 1.2                       # width and row height (inches); the height follows from the rows
    left, right, top, bottom, rgap, cgap = 0.62, 0.12, 0.55, 0.50, 0.34, 0.08
    H = top + bottom + rgap * (len(ROW_KEYS) - 1) + rh * len(ROW_KEYS)
    cw = (W - left - right - cgap * (len(STOPS) - 1)) / len(STOPS)
    fig = plt.figure(figsize=(W, H))
    grid = []
    for r, key in enumerate(ROW_KEYS):
        y0 = H - top - (r + 1) * rh - r * rgap
        tot = d[f"{key}/none"].sum(axis=1)
        row = []
        for c, (s, title) in enumerate(STOPS):
            x0 = left + c * (cw + cgap)
            ax = fig.add_axes([x0 / W, y0 / H, cw / W, rh / H])
            for f in range(3):
                ax.plot(EG, 0.5 * d[f"{key}/none"][:, f] / tot, color=tj.FLAVOR_COLORS[f], lw=0.9, ls=":")
                for k, ls, lw in ((0, "-", 1.5), (1, tj.ANTI_DASH, 1.2)):
                    ax.plot(EG, d[f"{key}/{s}"][k, :, f] / tot, color=tj.FLAVOR_COLORS[f], ls=ls, lw=lw)
            ax.set_xscale("log")
            ax.set_xlim(EG[0], EG[-1])
            ax.set_ylim(0.0, 0.3)                  # his direction, 2026-11-28: up to 0.3
            ax.set_xticks([1e4, 1e5, 1e6, 1e7])
            ax.yaxis.set_major_locator(MultipleLocator(0.1))
            ax.yaxis.set_minor_locator(MultipleLocator(0.025))
            ax.tick_params(labelsize=8, which="major", length=3.0, width=0.6, pad=2)
            ax.tick_params(axis="x", which="major", pad=4)
            ax.tick_params(which="minor", length=1.5, width=0.5)
            if c > 0:
                ax.set_yticklabels([])
            if r < len(ROW_KEYS) - 1:
                ax.tick_params(labelbottom=False)
            if r == 0:                     # Fig. 6's titles, at its distance from the panels
                fig.text((x0 + 0.5 * cw) / W, (y0 + rh + 0.3) / H, title, fontsize=10, ha="center", va="bottom")
            row.append(ax)
        grid.append(row)
        fig.text(left / W, (y0 + rh + 0.05) / H, labels[TJ_KEY[key]], fontsize=8.5, va="bottom", ha="left")
    # the dotted lines named in the first panel; one legend, three columns, center right in the second panel
    grid[0][0].text(EG[-1] / 1.4, 0.178, "No new interaction", fontsize=7.5, color="0.25", ha="right",
                    va="bottom")
    handles = [Line2D([], [], color=tj.FLAVOR_COLORS[f], lw=1.5, label=tj.FLAVORS[f]) for f in range(3)]
    handles += [Line2D([], [], color="k", lw=1.5, ls="-", label=r"$\nu$"),
                Line2D([], [], color="k", lw=1.2, ls=tj.ANTI_DASH, label=r"$\bar\nu$")]
    # two legends in the second panel, as in Fig. 6: the flavors (three columns), and below them neutrinos and
    # antineutrinos (two columns), the second placed under the first as measured after drawing
    kw = dict(fontsize=8, frameon=True, edgecolor="k", fancybox=False, handlelength=1.6, columnspacing=0.8,
              handletextpad=0.4)
    leg1 = grid[0][1].legend(handles=handles[:3], loc="upper right", ncol=3, borderaxespad=0.3, **kw)
    leg1.get_frame().set_linewidth(0.6)
    grid[0][1].add_artist(leg1)
    fig.canvas.draw()
    bb = leg1.get_window_extent(fig.canvas.get_renderer()).transformed(grid[0][1].transAxes.inverted())
    leg2 = grid[0][1].legend(handles=handles[3:], loc="upper right", ncol=2, borderaxespad=0.0,
                             bbox_to_anchor=(bb.x1, bb.y0 - 0.025), **kw)
    leg2.get_frame().set_linewidth(0.6)
    # the x label at Fig. 6's distance from the tick labels; the y label at Fig. 6's place
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    y_tl = min(tl.get_window_extent(rend).y0 for ax in grid[-1] for tl in ax.get_xticklabels() if tl.get_text())
    fig.text((left + 0.5 * (W - left - right)) / W, (y_tl - X_GAP_PT * fig.dpi / 72.0) / (H * fig.dpi),
             r"Neutrino energy, $E$ [GeV]", fontsize=10, ha="center", va="top")
    fig.text(0.018, (bottom + 0.5 * (H - top - bottom)) / H,
             "Flux of each species / total without a new interaction", rotation=90, ha="left", va="center",
             fontsize=10)
    return fig
