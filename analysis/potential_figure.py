"""
potential_figure.py -- the paper's figure of the L_e - L_mu potential along the trip (2026-11-28, Mauricio: "Draft the
potential-along-the-trip figure"). For the two L_e - L_mu cases of Fig. 6 (analysis.trajectory_figure: M = 1e-20 eV,
g' = 1e-21 and 1e-24, the same settings and paths), the potential over the oscillation term, sigma / Delta m^2_21
with sigma = 2 E (1 + z) V (the quantity of the appendix on decays in a medium), at Fig. 6's observed energy, along
the stages of Fig. 6: the Universe (versus redshift), one line of sight across the Milky Way (Fig. 6's), one path past
the Sun (perpendicular to the direction to it), one chord through the Earth (Fig. 6's). Where it crosses 1, the
potential starts to set the flavor.

Every number is the solver's own: the cosmological potential today (dark_portal_solver._local_frame's n_cos, carried to
redshift z as the cosmological phase does: (1 + z)^3 in density, the Yukawa horizon at z, sigma with E (1 + z)); the
Galaxy's coef2 x density per segment of the line (dp_trajectory.galaxy); the Sun's density at distance r,
n_sun(1 AU) (1 AU / r) exp(-M (r - 1 AU)), over the Galaxy's (dp_trajectory.sun); the chord's density, the transit's
ambient one plus the Earth's own Yukawa-smoothed one (dp_spatial.yukawa_profile_density), as at the detector
(dark_portal_solver._local_frame). The horizontal lines: the potential at the detector, the one the earlier estimate
applied along the whole trip.

compute() runs the cosmological phase and the Galaxy line of each case (dp_trajectory.universe, galaxy) and caches the
profiles in output/analysis/potential_figure.npz; figure() draws from it. Called from notebooks/paper_figures.ipynb,
in the repository's style (analysis.figure_style.use() first).
"""
import os
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CACHE = os.path.join(REPO, "output", "analysis", "potential_figure.npz")
KEYS = ["le_20", "le_24"]


def compute(path=CACHE, keys=KEYS):
    """Per case: sigma / Delta m^2_21 along each stage (positions as Fig. 6's axes) and at the detector."""
    sys.path[:0] = [REPO, os.path.join(REPO, "src")]
    from analysis import trajectory_figure as tf
    dps, tj = tf._solver()
    import dp_spatial
    from dp_cosmo import calc_H_Hubble, yukawa_horizon_inv_m2

    dm21 = float(tf._mixing()["dm21_sq"])
    out = dict(np.load(path)) if os.path.exists(path) else {}
    for key in keys:
        t0 = time.time()
        E, p = tf._params(key, tf.GRID)
        i = int(np.argmin(np.abs(np.log(E / tf.E_OBS))))
        E0 = float(E[i])
        uni = tj.universe(E, p, source_z=tf.SHELL)
        gal = tj.galaxy(E, p, uni)
        frames = tj._kind_frames(E, uni)
        fr = frames[0]                                  # neutrinos; |Coef| is the antineutrinos' too
        coef2, m = fr["coef2"], fr["m_eff"]
        # the Universe: today's cosmic density, carried to z as the cosmological phase (density (1 + z)^3, the Yukawa
        # horizon at z), and sigma = E (1 + z) coef2 n
        _, coef2_l, n_cos, n_det = dps._local_frame(E, uni["handover"][0], True)
        assert abs(coef2_l / coef2 - 1.0) < 1e-12
        z = np.linspace(0.0, tf.SHELL[1], 221)
        M2 = float(p["m_Zd_eV"]) ** 2
        inv0 = yukawa_horizon_inv_m2(M2, 1.0 / calc_H_Hubble(0.0, p["H0_eV"], p["Omega_m"], p["Omega_L"]))
        hz = np.array([yukawa_horizon_inv_m2(M2, 1.0 / calc_H_Hubble(zz, p["H0_eV"], p["Omega_m"], p["Omega_L"]))
                       for zz in z])
        out[f"{key}/z"] = z
        out[f"{key}/universe"] = E0 * (1 + z) * coef2 * n_cos * (1 + z) ** 3 * hz / inv0 / dm21
        # the Milky Way: Fig. 6's line, sigma = E coef2 n per segment
        out[f"{key}/galaxy_edges_kpc"] = gal["edges_kpc"]
        out[f"{key}/galaxy"] = E0 * gal["cseg"][0] / dm21
        # past the Sun: Fig. 6's path (perpendicular to the direction to the Sun), the Galaxy's density plus the Sun's
        _, n_amb, info = tj._transit_info(E, fr, np.zeros((len(E), 3)), 0.0)
        D = dp_spatial.d_sun_eV_inv
        x_au = np.geomspace(1e4, 1e-4, 400)
        xe = x_au * tj.AU_M * dp_spatial.m_to_eV_inv
        r = np.sqrt(D * D + xe * xe)
        n_sun = info["n_sun_eV3"] * (D / r) * np.exp(-m * (r - D))
        out[f"{key}/sun_x_au"] = x_au
        out[f"{key}/sun"] = E0 * coef2 * (info["n_gal_eV3"] + n_sun) / dm21
        # inside the Earth: Fig. 6's chord (cos zenith -0.64), the ambient density plus the Earth's own at radius r
        yk = fr["st"]["earth_yk"]
        R_km = float(yk[0][2])
        L_km = float(np.load(tf.CACHE)[f"{key}/earth_x"][-1])
        c = L_km / (2.0 * R_km)
        l = np.linspace(0.0, L_km, 300)
        rr = np.sqrt(np.maximum(R_km ** 2 + l ** 2 - 2.0 * R_km * l * c, 0.0))
        n_e = n_amb + np.array([dp_spatial.yukawa_profile_density(x, yk) for x in rr]) * dp_spatial.cm_inv3_to_eV3
        out[f"{key}/earth_l_km"] = l
        out[f"{key}/earth"] = E0 * coef2 * n_e / dm21
        # the detector: the earlier estimate's potential, applied along the whole trip
        out[f"{key}/detector"] = E0 * coef2 * n_det / dm21
        out[f"{key}/E"] = E0
        print(f"{key}: {time.time() - t0:.0f} s; sigma/dm21 today: cosmic {out[f'{key}/universe'][0]:.3g}, "
              f"Galaxy at the Sun {out[f'{key}/galaxy'][0]:.3g}, at 1 AU from the Sun {out[f'{key}/sun'][-1]:.3g}, "
              f"detector {out[f'{key}/detector']:.3g}", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **out)
    return out


def load(path=CACHE):
    return dict(np.load(path)) if os.path.exists(path) else compute(path)


def figure(data=None):
    """One row, Fig. 6's columns: sigma / Delta m^2_21 along each stage for g' = 1e-21 and 1e-24 (solid), the value
    at the detector, which the earlier estimate applied along the whole trip (dotted), and 1 (gray dashed)."""
    import matplotlib.pyplot as plt
    sys.path[:0] = [REPO]
    from analysis import trajectory_figure as tf

    d = data or load()
    # Fig. 6's layout (trajectory_figure.figure): its widths, margins, row height and title spacing (his request)
    W, rh = 7.0, 1.35
    left, right, top, bottom = 0.62, 0.16, 0.55, 0.66
    H = top + bottom + rh
    scale = (W - left - right) / (tf.FIG3[-1][1] - tf.FIG3[0][0])
    cols = [(left + (a - tf.FIG3[0][0]) * scale, (b - a) * scale) for a, b in tf.FIG3]
    fig = plt.figure(figsize=(W, H))
    axs = [fig.add_axes([x / W, bottom / H, w / W, rh / H]) for x, w in cols]
    colors = {"le_20": "#9b2226", "le_24": "#005f73"}
    labels = {"le_20": r"$g' = 10^{-21}$", "le_24": r"$g' = 10^{-24}$"}
    for key in KEYS:
        col = colors[key]
        e = d[f"{key}/galaxy_edges_kpc"]
        g = d[f"{key}/galaxy"]
        stages = [(d[f"{key}/z"], d[f"{key}/universe"]),
                  # the last segment out to the panel's edge, as Fig. 6 (no Galactic structure that close)
                  (np.concatenate([[2e-3], np.repeat(e, 2)[1:-1]]), np.concatenate([[g[0]], np.repeat(g, 2)])),
                  (d[f"{key}/sun_x_au"], d[f"{key}/sun"]),
                  (d[f"{key}/earth_l_km"], d[f"{key}/earth"])]
        for ax, (x, y) in zip(axs, stages):
            ax.plot(x, y, color=col, lw=1.6, label=labels[key])
            ax.axhline(float(d[f"{key}/detector"]), color=col, lw=1.0, ls=":")
    for ax in axs:
        ax.axhline(1.0, color="0.5", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_ylim(1e-12, 1e17)
        ax.set_yticks([1e-12, 1e-8, 1e-4, 1e0, 1e4, 1e8, 1e12, 1e16])
        # "1" for 10^0 (his request, 2026-11-28)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(
            lambda v, _: "1" if abs(v - 1.0) < 1e-9 else r"$10^{%d}$" % int(round(np.log10(v)))))
        ax.tick_params(labelsize=8, which="major", length=3.0, width=0.6, pad=2)
        ax.tick_params(axis="x", which="major", pad=4)
        ax.tick_params(which="minor", length=1.5, width=0.5)
    for ax in axs[1:]:
        ax.set_yticklabels([])
    axs[0].set_xlim(tf.SHELL[1], 0.0)
    axs[1].set_xscale("log")
    axs[1].set_xlim(30.0, 2e-3)
    axs[1].set_xticks([10.0, 1.0, 0.1, 0.01])
    axs[2].set_xscale("log")
    axs[2].set_xlim(1e4, 5e-5)
    axs[2].set_xticks([1e3, 1e0, 1e-3])
    axs[3].set_xlim(0.0, float(d["le_20/earth_l_km"][-1]))
    axs[3].set_xticks([0, 2000, 4000, 6000, 8000])
    axs[3].xaxis.set_minor_locator(plt.MultipleLocator(1000))
    for c, ax in enumerate(axs):
        fig.text((cols[c][0] + 0.5 * cols[c][1]) / W, (bottom + rh + 0.3) / H, tf.TITLES[c], fontsize=10,
                 ha="center", va="bottom")
    axs[0].set_xlabel(r"Redshift, $z$", fontsize=10)
    axs[1].set_xlabel("Distance to\nthe Sun [kpc]", fontsize=10)
    axs[2].set_xlabel("Distance to\nthe Earth [AU]", fontsize=10)
    axs[3].set_xlabel("Distance inside\nthe Earth [km]", fontsize=10)
    fig.text(0.018, (bottom + 0.5 * rh) / H, "Potential / oscillation term", rotation=90,
             ha="left", va="center", fontsize=10)
    # the case above the first panel, as Fig. 6's rows
    fig.text(cols[0][0] / W, (bottom + rh + 0.05) / H,
             r"Lepton-number $L_e - L_\mu$: $M = 10^{-20}$ eV (range 132 AU), at $E = 500$ TeV", fontsize=8.5,
             va="bottom", ha="left")
    # in place, no legend (his rule: label curves and lines where they are)
    a0 = axs[0]
    a1 = axs[1]                            # the couplings by their curves, near the Sun's end of the Galaxy
    a1.text(0.06, 3e5, labels["le_20"], color=colors["le_20"], fontsize=8, ha="center", va="bottom")
    a1.text(0.06, 3e-5, labels["le_24"], color=colors["le_24"], fontsize=8, ha="center", va="top")
    a0.text(0.03, 1e12, "Potential at detector (earlier estimate)", transform=a0.get_yaxis_transform(),
            color="0.35", fontsize=7, ha="left", va="center")      # his wording, 2026-11-28
    return fig
