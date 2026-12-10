"""A vertical reel of the animation, for Instagram (1080x1920, 30 fps, about a minute, silent).

Drawn for the 9:16 frame itself, with the full video's own drawing code (make_video.py): each world of the trip fills
the screen, seen by a vertical camera that follows the full video's (same zooms and cross-fades; the framing set per
world by RULES); the panel of bars is laid out for a phone; the triangle, the spectrum, the limits and the four stops
are drawn in the tall frame with make_video's helpers (triangle_in, spectrum_in, limit_panel_in, stop_picture): the
full video's plots, not crops of its frames. Captions sit between the app's top bar and the bottom 3 inches, which
are left to the app's caption and buttons. It writes build/reel.mp4; the full video is untouched. make_video.verify()
checks the full video's text against the paper as submitted, and reel_verify() the reel's numbers. Its scenes, sizes
and captions follow NuFlavorGalacticPlane's reel.

    python make_reel.py --stills            # stills of each scene, build/reel_stills/, and a contact sheet
    python make_reel.py -j 16 [--arxiv N]   # the reel, build/reel.mp4 (on Tycho: sbatch tycho_render.sh reel [N])
"""

import argparse
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_video as mv                                              # noqa: E402
import matplotlib.pyplot as plt                                      # noqa: E402

RW, RH, DPI = 9.0, 16.0, 120                 # the reel's frame, inches, and dpi: 1080 x 1920
FPS = 30

#: The reel's scenes and their lengths (s).
#: The trip (universe, matter, icecube) keeps most of the time (his: "The cool part of this is the transport").
SPEC = [("hook", 4.5), ("universe", 12.0), ("matter", 9.0), ("icecube", 9.5), ("earth", 7.5), ("limits", 8.5),
        ("stops", 5.0), ("end", 5.0)]
SCENES = [(k, float(a), float(a + n)) for (k, n), a in zip(SPEC, np.cumsum([0.0] + [n for _, n in SPEC])[:-1])]
DURATION = SCENES[-1][2]
HOOK = ["Do neutrinos have interactions", "beyond the weak one?"]          # his choice, 2026-12-10
YOUTUBE_LINE = "Full animation on YouTube"
#: The reel's captions, (t0, t1, lines) in the scene's time: the full video's, shortened (about 40 characters a line).
CAPTIONS = {
    "universe": [(0.2, 4.3, ["On the way, they cross relic neutrinos", "left over from the early Universe."]),
                 (4.5, 8.2, ["With secret interactions, a relic", "neutrino can absorb a high-energy one."]),
                 (8.4, 11.8, ["With the other two, heavier", "neutrinos decay into lighter ones."])],
    "matter": [(0.3, 4.4, [r"Only $L_e - L_\mu$ feels the matter of the", "Milky Way, the Sun, and the Earth."]),
               (4.6, 8.8, ["Its potential sets the flavor", "of the neutrinos."])],
    "icecube": [(0.3, 4.4, ["They cross the Earth on their way", "to IceCube, at the South Pole."]),
                (4.8, 9.3, ["IceCube measures their flavors", "and energies."])],
    "earth": [(0.2, 3.6, ["The flavor composition disfavors", r"$L_e - L_\mu$ and the dark portal."]),
              (3.9, 7.3, ["The spectrum disfavors", "secret interactions."])],
    "limits": [(0.2, 3.7, ["With the full transport, the limits are", "up to 10 orders of magnitude weaker",
                           "than earlier ones."]),
               (4.0, 8.3, ["Future telescopes could strengthen", "the limits by factors of 2 to 70."])],
    "stops": [(0.2, 2.3, ["Each mediator acts at different", "stops of the trip."]),
              (2.5, 4.8, ["Modeling the full transport", "in detail is essential."])],
}
#: Each number in the reel's captions, and what the paper as submitted (make_video.verify's main.tex) must say.
TEX_SOURCES = [("up to 10 orders of magnitude", "up to 10 orders of magnitude weaker than previous ones"),
               ("factors of 2 to 70", "strengthen them by factors of 2--70")]


def reel_verify():
    mv.verify()
    p = os.path.join(mv.REPO, "paper", "arXiv_v1", "main.tex")
    tex = " ".join(open(p).read().split())
    shown = " ".join(" ".join(l) for v in CAPTIONS.values() for _, _, l in v)
    for in_reel, in_tex in TEX_SOURCES:
        if in_reel not in shown:
            raise SystemExit(f"not in the reel's captions: {in_reel!r}")
        if in_tex not in tex:
            raise SystemExit(f"main.tex no longer says: {in_tex!r}")


# ------------------------------------------------------------------------------------------------ text, 9:16

CAP_SIZE, CAP_Y, CAP_DY = 29, 13.45, 0.58


def halo(alpha):
    """make_video's halo, fading with its text (a fixed one darkens text that is fading in or out)."""
    return [mv.patheffects.withStroke(linewidth=4, foreground=mv.BG, alpha=0.85 * alpha)]


def text(top, x, y, s, alpha, size=CAP_SIZE, color=mv.WHITE, **kw):
    if alpha > 0.01:
        top.text(x, y, s, ha="center", va="center", fontsize=size, color=color, alpha=alpha, zorder=30,
                 path_effects=halo(alpha), **kw)


def caption(top, lines, alpha, size=CAP_SIZE, y=CAP_Y, dy=CAP_DY):
    n = len(lines)
    for i, line in enumerate(lines):
        text(top, RW / 2, y + ((n - 1) / 2.0 - i) * dy, line, alpha, size=size)


# ------------------------------------------------------------------------------------------------ the trip, 9:16

class VCam(mv.Cam):
    """A camera for the 9:16 frame: as tall as RH/RW times its width."""
    @property
    def h(self):
        return self.w * RH / RW


#: How each world is framed in 9:16, from its 16:9 camera (cx, cy, w): the vertical camera's center is (cx + a w,
#: cy + b w) and its width k w. One rule for all worlds at any time, so that the zooms and their cross-fades line up as
#: in the full video; it changes during the zooms. The trip sits between the caption (82-86% of the height) and the
#: panel (19-36%): in the Universe the head at 40% across and 64% up; the Milky Way's center at 60% up; the Sun and
#: the Earth (their midpoint) at 58%; the Earth at 60%; IceCube's center at 48%.
RULES = [(43.0, (-0.15, -0.079, 0.5)), (46.0, (0.0, -0.133, 0.75)), (56.5, (0.0, -0.133, 0.75)),
         (59.0, (-0.05, -0.09, 0.75)), (62.3, (-0.05, -0.09, 0.75)), (64.5, (-0.2167, -0.0933, 0.75)),
         (67.0, (-0.2167, -0.0933, 0.75)), (69.8, (-0.167, -0.086, 0.75))]


def rule(T):
    if T <= RULES[0][0]:
        return RULES[0][1]
    for (t0, r0), (t1, r1) in zip(RULES[:-1], RULES[1:]):
        if T <= t1:
            f = mv.ramp(T, t0, t1)
            return tuple(x0 + f * (x1 - x0) for x0, x1 in zip(r0, r1))
    return RULES[-1][1]


def vcam(c, T, clamp=None):
    a, b, k = rule(T)
    v = VCam(c.cx + a * c.w, c.cy + b * c.w, k * c.w, c.roll, c.pivot if c.roll else None)
    if clamp:                                  # keep the view on the art (the Universe's ends at its edges)
        x0, x1, y0, y1 = clamp
        cx = float(np.clip(v.cx, x0 + v.w / 2, x1 - v.w / 2))
        cy = float(np.clip(v.cy, y0 + v.h / 2, y1 - v.h / 2))
        v = VCam(cx, cy, v.w)
    return v


def worlds(fig, T):
    """The worlds of the trip at the full video's time T, as make_video.frame draws them, seen in 9:16."""
    mv.NOW = T
    if T < 46.0:
        mv.draw_universe(fig, T, vcam(mv.cam_u(T), T, clamp=(0.0, mv.UW, 0.0, mv.UH)), 1.0)
    a_mw = mv.ramp(T, 45.4, 46.0) * (1 - mv.ramp(T, 58.5, 59.0))
    if a_mw > 0:
        mv.draw_galaxy_world(fig, T, vcam(mv.cam_mw(T), T), a_mw)
    a_sun = mv.ramp(T, 58.5, 59.0) * (1 - mv.ramp(T, 64.0, 64.5))
    if a_sun > 0:
        mv.draw_sun_world(fig, T, vcam(mv.cam_sun(T), T), a_sun)
    a_earth = mv.ramp(T, 64.0, 64.5)
    if a_earth > 0:
        mv.draw_earth_world(fig, T, vcam(mv.cam_earth(T), T), a_earth)


def universe_9x16(fig, center, w, alpha):
    """The Universe's art (stars, the cosmic web, galaxies, the source) on the whole 9:16 frame."""
    ax = fig.add_axes([0, 0, 1, 1], zorder=1)
    ax.axis("off")
    ax.patch.set_alpha(0.0)
    h = w * RH / RW
    cx = float(np.clip(center[0], w / 2, mv.UW - w / 2))
    cy = float(np.clip(center[1], h / 2, mv.UH - h / 2))
    cam = VCam(cx, cy, w)
    ax.set_xlim(cx - w / 2, cx + w / 2)
    ax.set_ylim(cy - h / 2, cy + h / 2)
    mv.raster(ax, ax.transData, "universe", cam, alpha)
    return ax


# ------------------------------------------------------------------------------------------------ the panel, 9:16

CARD = (0.45, 3.0, 8.1, 2.75)                # the panel: x, y, width, height in the reel's inches
#: Labels the narrower frame would cut or hide behind the panel, moved (make_video.LABEL_MOVE).
mv.HALO_FADES = True
mv.LABEL_MOVE.update({
    "Potential of its stars and gas": {"shift": (0.7, -2.0), "text": "Potential of its\nstars and gas"},
    "Relic neutrinos": {"shift": (-0.2, 1.65)},
    "Source": {"shift": (1.2, -0.2)},                                   # under the source, not left of it
    r"Emits $\nu_e : \nu_\mu : \nu_\tau = 1 : 2 : 0$": {"shift": (1.2, -0.2)},
    r"$\nu_i \to \nu_j$ + mediator": {"shift": (0.3, -1.5), "until": 36.9}})   # gone before it reaches the caption


def panel(fig, T, alpha):
    """The bars of the full video's panel (make_video.panel), laid out for the phone: one mediator a row, the flux at
    500 TeV relative to leaving the sources, split into flavors; the potential's scale under the L_e - L_mu bar."""
    if alpha <= 0.01:
        return
    x, y, w, h = CARD
    fig.patches.append(mv.FancyBboxPatch((x / RW, y / RH), w / RW, h / RH, boxstyle="round,pad=0,rounding_size=0.012",
                                         transform=fig.transFigure, fc=mv.BG, ec="#3a4256", lw=1.2,
                                         alpha=0.9 * alpha, zorder=80))
    ax = fig.add_axes([x / RW, y / RH, w / RW, h / RH])
    ax.set_zorder(85)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.patch.set_alpha(0.0)
    ax.text(w / 2, 2.5, r"Neutrinos detected at 500 TeV", ha="center", va="center", fontsize=20, color=mv.WHITE,
            alpha=alpha)
    ax.text(w / 2, 2.22, "One mediator at a time", ha="center", va="center", fontsize=14, color=mv.GRAY,
            style="italic", alpha=alpha)
    on = mv.highlight(T)
    any_on = max(on.values())
    bx0, bw, bh = 2.5, 5.25, 0.22
    for i, key in enumerate(mv.ROWS):
        yc = 1.84 - 0.38 * i
        name, col = mv.FAM[key]
        a_row = alpha * (1.0 - 0.5 * any_on * (1 - on[key]))
        if on[key] > 0:
            ax.add_patch(mv.FancyBboxPatch((0.15, yc - 0.17), w - 0.3, 0.34, boxstyle="round,pad=0,rounding_size=0.06",
                                           fc="none", ec=col, lw=2.0, alpha=alpha * on[key], zorder=81))
        ax.text(bx0 - 0.15, yc, name, ha="right", va="center", fontsize=16, color=col, alpha=a_row, zorder=82)
        ax.add_patch(mv.Rectangle((bx0, yc - bh / 2), bw, bh, fc="none", ec="#59627a", lw=1.2, alpha=a_row, zorder=82))
        F = mv.flux(key, T) if T >= 17.0 else np.zeros(3)
        left = bx0
        for f in range(3):
            ww = bw * float(np.clip(F[f], 0, 1.2))
            ax.add_patch(mv.Rectangle((left, yc - bh / 2), ww, bh, fc=mv.FLAV[f], ec="none", alpha=a_row, zorder=83))
            left += ww
        if key == "le":
            a_note = alpha * mv.window(T, 33.6, 40.0, 0.4)
            if a_note > 0:
                ax.text(bx0 + bw, yc - 0.3, "Decayed near the source", ha="right", va="center", fontsize=13,
                        color=mv.GRAY, alpha=a_note, style="italic", zorder=84)
            scale(ax, T, alpha * mv.ramp(T, 40.0, 41.0) * (1 - mv.ramp(T, 68.0, 68.8)) * (a_row / alpha), bx0, bw,
                  0.5)
    for f in range(3):                         # the flavors, and what the bar's length means
        xl = 0.35 + 0.9 * f
        ax.add_patch(mv.Rectangle((xl, 0.08), 0.2, 0.14, fc=mv.FLAV[f], ec="none", alpha=alpha, zorder=82))
        ax.text(xl + 0.27, 0.15, mv.FLAV_LABEL[f], ha="left", va="center", fontsize=15, color=mv.WHITE, alpha=alpha,
                zorder=82)
    ax.text(bx0 + bw, 0.15, "Bar length: flux relative to leaving the sources", ha="right", va="center", fontsize=12,
            color=mv.GRAY, alpha=alpha, zorder=82)


def scale(ax, T, a, x0, w, y):
    """The potential's scale (make_video.potential_scale, in inches): log10(potential / (Delta m^2_21 / 2E)), its
    title above, decades below, a marker at the neutrino's value."""
    if a <= 0.01:
        return
    lo, hi = mv.POT_LO, mv.POT_HI
    strip = mv.pot_rgba(np.linspace(lo, hi, 400))[None, :, :]
    strip[..., 3] = np.maximum(strip[..., 3], 0.12) * a
    ax.imshow(strip, extent=(x0, x0 + w, y, y + 0.1), aspect="auto", zorder=83, interpolation="bilinear")
    ax.add_patch(mv.Rectangle((x0, y), w, 0.1, fc="none", ec="#59627a", lw=1.0, alpha=a, zorder=84))
    ax.text(x0, y + 0.3, r"Its potential at the neutrino, over $\Delta m^2_{21}/2E$", ha="left", va="center",
            fontsize=12, color=mv.GRAY, alpha=a, zorder=84)
    for k in range(-4, 17, 4):
        xk = x0 + w * (k - lo) / (hi - lo)
        ax.plot([xk, xk], [y - 0.04, y], color=mv.GRAY, lw=1.0, alpha=a, zorder=84)
        ax.text(xk, y - 0.13, rf"$10^{{{k}}}$", ha="center", va="center", fontsize=11, color=mv.GRAY, alpha=a,
                zorder=84)
    v = float(np.clip(mv.pot_at_head(T), lo, hi))
    xm = x0 + w * (v - lo) / (hi - lo)
    ax.add_patch(mv.Polygon([[xm - 0.07, y + 0.19], [xm + 0.07, y + 0.19], [xm, y + 0.11]], closed=True,
                            fc=mv.WHITE, ec="none", alpha=a, zorder=85))


def stage(fig, T, alpha):
    """Above the panel: the world, and where the neutrino is in it."""
    for t0, t1, title, _ in mv.STAGES:
        a = alpha * mv.window(T, t0, t1, 0.5)
        if a > 0.01:
            fig.text(0.55 / RW, 6.1 / RH, title, ha="left", va="center", fontsize=21, color=mv.WHITE, alpha=a,
                     zorder=90, path_effects=halo(a))
            if T < 58.9:
                fig.text(8.45 / RW, 6.1 / RH, mv.where_now(T), ha="right", va="center", fontsize=18, color=mv.GRAY,
                         alpha=a, zorder=90, path_effects=halo(a))


# ------------------------------------------------------------------------------------------------ the scenes

def scene_hook(fig, top, t):
    universe_9x16(fig, mv.S_U + np.array([1.0, -3.5]), 9.5 - 0.5 * t / 4.5, 1.0)
    caption(top, HOOK, mv.ramp(t, 0.3, 1.0) * (1 - mv.ramp(t, 4.0, 4.5)), size=34, y=7.4, dy=0.72)


def trip_scene(fig, T, a_panel=1.0):
    worlds(fig, T)
    panel(fig, T, a_panel)
    stage(fig, T, a_panel)


def scene_universe(fig, top, t):
    trip_scene(fig, 15.5 + t * (40.0 - 15.5) / 12.0)       # the source, the relics, the absorption, a decay


def scene_matter(fig, top, t):
    trip_scene(fig, 45.8 + t * (62.3 - 45.8) / 9.0)        # the Milky Way's potential, then the Sun's


def scene_icecube(fig, top, t):
    T = 62.3 + t * (75.0 - 62.3) / 9.5                     # into the Earth, along its chord, into IceCube: a track
    trip_scene(fig, T, 1.0 - mv.ramp(T, 68.4, 69.2))       # the panel gives IceCube the screen


def plot_title(fig, s, a):
    fig.text(0.5, 12.2 / RH, s, ha="center", va="center", fontsize=27, color=mv.WHITE, alpha=a, zorder=90)


def scene_earth(fig, top, t):
    x = mv.ramp(t, 3.4, 4.0)                               # the triangle, then the spectrum
    if x < 1:
        T, a = 76.2 + min(t, 4.0) * 5.2 / 3.7, 1 - x
        plot_title(fig, "Flavor composition at Earth", a)
        mv.triangle_in(fig.add_axes([0.0, 0.31, 1.0, 0.45]), T, a)
        a_ic = a * mv.ramp(T, 76.0, 77.0)
        fig.patches.append(mv.Rectangle((2.05 / RW, 4.27 / RH), 0.3 / RW, 0.2 / RH, transform=fig.transFigure,
                                        fc="#5b8fd1", ec="none", alpha=0.85 * a_ic, zorder=90))
        fig.text(2.5 / RW, 4.37 / RH, "IceCube's measurement", fontsize=20, color="#9cc0ec", va="center",
                 alpha=a_ic, zorder=90)
        fig.text(2.5 / RW, 3.97 / RH, r"68\% and 95\% C.L.", fontsize=17, color="#9cc0ec", va="center",
                 alpha=a_ic, zorder=90)
    if x > 0:
        T = 82.4 + max(t - 3.4, 0.0) * 6.0 / 4.1
        plot_title(fig, "Energy spectrum at Earth", x)
        mv.spectrum_in(fig.add_axes([0.21, 0.36, 0.73, 0.38]), T, x)


def scene_limits(fig, top, t):
    # L_e - L_mu: today and the earlier estimate, then the forecast; then the dark portal and secret interactions
    parts = [(0, 0.0, 5.2, lambda s: 90.6 + s if s < 3.8 else 103.6 + (s - 3.8) * 2.0 / 1.4),
             (1, 5.2, 6.9, lambda s: 106.0 + s * 0.6), (2, 6.9, 8.7, lambda s: 106.0 + s * 0.6)]
    last = None
    for k, a, b, tf in parts:
        al = mv.window(t, a, b, 0.3) if k else 1.0 - mv.ramp(t, b - 0.3, b)
        if al > 0.01:
            a0, a_today, a_fut, a_old = (al * x for x in mv.limit_alphas(tf(t - a)))
            mv.limit_panel_in(fig.add_axes([0.22, 0.37, 0.72, 0.355]), ("le", "dp", "si")[k], a0, a_today, a_fut,
                              a_old)
            last = mv.limit_alphas(tf(t - a))
    if last is not None:                       # the legend, one item a line, under the panel
        for i, (fc, ec, s, a) in enumerate(mv.limit_legend(last[0], last[1], last[2])):
            yi = 4.75 - 0.42 * i
            fig.patches.append(mv.Rectangle((1.2 / RW, (yi - 0.1) / RH), 0.34 / RW, 0.2 / RH, transform=fig.transFigure,
                                            fc=fc, ec=ec or fc, lw=2, alpha=a, zorder=90,
                                            hatch="\\\\\\" if fc == "none" else None))
            fig.text(1.7 / RW, yi / RH, s, fontsize=18, color=mv.WHITE, va="center", alpha=a, zorder=90)


def scene_stops(fig, top, t):
    T = 109.0 + 1.2 * t
    a0 = mv.ramp(T, 109.0, 109.8)
    pw, ph = 4.0, 2.25                         # each picture, 16:9, in inches
    for k, (title, world, fams) in enumerate(mv.STOPS):
        xc = 2.3 + 4.4 * (k % 2)
        yt = 11.75 - 4.4 * (k // 2)            # its title; the picture under it, the families under that
        x0, y0 = xc - pw / 2, yt - 0.35 - ph
        a = a0 * mv.ramp(T, 109.3 + 0.5 * k, 109.9 + 0.5 * k)
        ax = fig.add_axes([x0 / RW, y0 / RH, pw / RW, ph / RH])
        ax.axis("off")
        ax.patch.set_alpha(0.0)
        mv.stop_picture(ax, world, a)
        fig.patches.append(mv.FancyBboxPatch((x0 / RW, y0 / RH), pw / RW, ph / RH,
                                             boxstyle="round,pad=0,rounding_size=0.006", transform=fig.transFigure,
                                             fc="none", ec="#59627a", lw=1.2, alpha=a, zorder=90))
        fig.text(xc / RW, yt / RH, title, ha="center", va="center", fontsize=22, color=mv.WHITE, alpha=a, zorder=90)
        for i, (key, s) in enumerate(fams):
            fig.text(xc / RW, (y0 - 0.35 - 0.36 * i) / RH, s, ha="center", va="center", fontsize=18,
                     color=mv.FAM[key][1], alpha=a0 * mv.ramp(T, 110.4 + 0.4 * k, 111.0 + 0.4 * k), zorder=90)
        if not fams:
            fig.text(xc / RW, (y0 - 0.35) / RH, "No change at this energy", ha="center", va="center", fontsize=17,
                     color=mv.GRAY, alpha=a0 * mv.ramp(T, 111.6, 112.2), zorder=90, style="italic")


def scene_end(fig, top, t):
    universe_9x16(fig, (mv.UW / 2, mv.UH / 2), 14.0, 0.35 + 0.65 * (1 - mv.ramp(t, 0.3, 1.3)))
    a = mv.ramp(t, 0.6, 1.6)
    for i, line in enumerate(("New interactions of high-energy", "cosmic neutrinos:", "From the Hubble scale to Earth")):
        text(top, RW / 2, 10.6 - 0.72 * i, line, a, size=33)
    for i, line in enumerate(("Mauricio Bustamante, Maria Petropavlova,", "Sudipta Das, Sanjib Kumar Agarwalla")):
        text(top, RW / 2, 8.1 - 0.5 * i, line, a, size=22, color=mv.GRAY)
    if mv.ARXIV:
        text(top, RW / 2, 6.85, rf"arXiv:{mv.ARXIV}", a, size=26, color=mv.BEAM)
    text(top, RW / 2, 5.9, YOUTUBE_LINE, mv.ramp(t, 1.6, 2.4), size=24, color=mv.GRAY, style="italic")


DRAW = {"hook": scene_hook, "universe": scene_universe, "matter": scene_matter, "icecube": scene_icecube,
        "earth": scene_earth,
        "limits": scene_limits, "stops": scene_stops, "end": scene_end}


def draw(T):
    fig = plt.figure(figsize=(RW, RH), dpi=DPI, facecolor=mv.BG)
    top = fig.add_axes([0, 0, 1, 1], zorder=10)
    top.set_axis_off()
    top.patch.set_alpha(0.0)
    top.set_xlim(0, RW)
    top.set_ylim(0, RH)
    for key, t0, t1 in SCENES:
        if t0 <= T < t1 or (key == SCENES[-1][0] and T >= t0):
            t = T - t0
            DRAW[key](fig, top, t)
            # a short fade through the background between scenes; the end card holds to the last frame (his: the
            # last scene carries the title, the authors and the arXiv number)
            fade_in = mv.ramp(t, 0.0, 0.25) if key != "hook" else 1.0
            fade_out = 1.0 - mv.ramp(t, t1 - t0 - 0.25, t1 - t0) if key != "end" else 1.0
            fade = min(fade_in, fade_out)
            if fade < 1.0:                     # over everything, the panel and the plots included
                fig.patches.append(plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, fc=mv.BG, ec="none",
                                                 alpha=1.0 - fade, zorder=300))
            for a, b, lines in CAPTIONS.get(key, []):
                caption(top, lines, mv.window(t, a, b))
            break
    return fig


# ------------------------------------------------------------------------------------------------ rendering

STILLS = {"hook": [3.0], "universe": [2.0, 6.0, 10.0], "matter": [2.5, 7.8], "icecube": [1.6, 3.5, 7.5],
          "earth": [2.0, 6.0], "limits": [2.5, 4.6, 6.0, 7.8], "stops": [4.2], "end": [3.0]}


def render_frames(path, k0, k1):
    w, h = int(RW * DPI), int(RH * DPI)
    cmd = [mv.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r",
           str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    start = time.time()
    for k in range(k0, k1):
        fig = draw(k / FPS)
        fig.canvas.draw()
        proc.stdin.write(bytes(fig.canvas.buffer_rgba()))
        plt.close(fig)
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit(f"ffmpeg failed on {path}")
    print(f"{path}: {k1 - k0} frames in {time.time() - start:.0f} s", flush=True)


def render_reel(jobs):
    start = time.time()
    for name in mv.ART:                        # every layer drawn (or checked) once here: the chunks only read the cache
        mv.art(name)
    mv._ART_CACHE.clear()
    parts_dir = os.path.join(mv.BUILD, "parts")
    os.makedirs(parts_dir, exist_ok=True)
    n = int(round(DURATION * FPS))
    bounds = np.linspace(0, n, jobs + 1).astype(int)
    parts, procs = [], []
    for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        part = os.path.join(parts_dir, f"reel_{k:02d}.mp4")
        parts.append(part)
        procs.append(subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--frames", f"{a}:{b}",
                                       "--out", part] + (["--arxiv", mv.ARXIV] if mv.ARXIV else [])))
    if any(p.wait() != 0 for p in procs):
        raise SystemExit("a chunk failed; see the log")
    listing = os.path.join(parts_dir, "reel.txt")
    with open(listing, "w") as fh:
        fh.writelines(f"file '{os.path.basename(p)}'\n" for p in parts)
    out = os.path.join(mv.BUILD, "reel.mp4")
    subprocess.run([mv.FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing, "-c", "copy",
                    out], check=True, cwd=parts_dir)
    for p in parts:
        os.remove(p)
    print(f"{out}: {n} frames, {jobs} processes, {time.time() - start:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stills", action="store_true", help="stills of each scene and a contact sheet")
    ap.add_argument("--at", default=None, help="stills at these reel times only, e.g. 3,20.5")
    ap.add_argument("-j", "--jobs", type=int, default=1)
    ap.add_argument("--arxiv", default=None)
    ap.add_argument("--frames", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.arxiv:
        mv.ARXIV = a.arxiv
    reel_verify()
    mv.setup()
    if a.frames:
        k0, k1 = (int(x) for x in a.frames.split(":"))
        render_frames(a.out, k0, k1)
        return
    if not (a.stills or a.at):
        if not mv.ARXIV:                       # his: the last scene carries the title, the authors and the arXiv number
            raise SystemExit("the reel's end card needs the arXiv number: --arxiv <number>, checked on its abstract page")
        render_reel(a.jobs)
        return
    out = os.path.join(mv.BUILD, "reel_stills")
    os.makedirs(out, exist_ok=True)
    starts = {k: t0 for k, t0, _ in SCENES}
    times = [float(x) for x in a.at.split(",")] if a.at else \
        [starts[k] + s for k, _, _ in SCENES for s in STILLS[k]]
    paths = []
    for T in times:
        key = next(k for k, t0, t1 in SCENES if t0 <= T < t1 or k == SCENES[-1][0])
        path = os.path.join(out, f"r{T:05.1f}_{key}.png")
        t0 = time.time()
        fig = draw(T)
        fig.savefig(path, dpi=DPI, facecolor=mv.BG)
        plt.close(fig)
        paths.append(path)
        print(f"{path}  ({time.time() - t0:.1f} s)", flush=True)
    if a.stills:
        from PIL import Image
        ims = [Image.open(p).convert("RGB").resize((270, 480)) for p in paths]
        cols = 8
        rows = (len(ims) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 280 + 10, rows * 490 + 10), (255, 255, 255))
        for k, im in enumerate(ims):
            sheet.paste(im, (10 + (k % cols) * 280, 10 + (k // cols) * 490))
        sheet.save(os.path.join(mv.BUILD, "reel_storyboard.png"))
        print("contact sheet:", os.path.join(mv.BUILD, "reel_storyboard.png"))


if __name__ == "__main__":
    main()
