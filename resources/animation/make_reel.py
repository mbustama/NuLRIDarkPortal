"""A vertical reel of the animation, for Instagram (1080x1920, 30 fps, under a minute, silent).

Modeled on NuFlavorGalacticPlane's reel (its resources/video/make_reel.py). Everything it says is on screen, since
reels play muted. It runs the full video's own drawing (make_video.frame, without its captions): each scene draws a
frame of the full video, sharp (FULL_DPI), and places the parts it needs one above the other in the 9:16 frame, their
edges soft; the hook and the end card are drawn for 9:16 itself. Its captions, sized for a phone, sit between the
app's top bar and the bottom 3 inches, which are left to the app's caption and buttons. It writes build/reel.mp4;
make_video.py and build/video.mp4 are untouched. make_video.verify() checks the full video's text against the paper as
submitted, and reel_verify() the reel's own numbers.

    python make_reel.py --stills            # one or two stills per scene, build/reel_stills/, and a contact sheet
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
FULL_DPI = 200                               # the full video's frames, drawn this sharp before they are cropped
FEATHER = 0.18                               # each cropped part fades out over this many inches at its edges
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


def text(top, x, y, s, alpha, size=CAP_SIZE, color=mv.WHITE, **kw):
    if alpha > 0.01:
        top.text(x, y, s, ha="center", va="center", fontsize=size, color=color, alpha=alpha, zorder=30,
                 path_effects=mv.HALO, **kw)


def caption(top, lines, alpha, size=CAP_SIZE, y=CAP_Y, dy=CAP_DY):
    n = len(lines)
    for i, line in enumerate(lines):
        text(top, RW / 2, y + ((n - 1) / 2.0 - i) * dy, line, alpha, size=size)


# ------------------------------------------------------------------------------------------------ the full video's frames

mv.caption = lambda fig, t: None             # the reel draws its own captions


def full_frame(t):
    """The full video at time t, without its captions: an RGB array at FULL_DPI."""
    fig = mv.frame(t, FULL_DPI)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return img


def place(top, img, crop, xc, ytop, width, alpha=1.0):
    """The part crop = (x0, y0, w, h) (fractions of the full frame, from its lower left) of img, with its top center at
    (xc, ytop) in the reel's inches, `width` wide; its edges fade out over FEATHER inches."""
    if alpha <= 0.01:
        return
    x0, y0, w, h = crop
    ny_full, nx_full = img.shape[:2]
    r0, r1 = int(round((1 - y0 - h) * ny_full)), int(round((1 - y0) * ny_full))
    c0, c1 = int(round(x0 * nx_full)), int(round((x0 + w) * nx_full))
    sub = img[r0:r1, c0:c1]
    height = width * (h * mv.H_IN) / (w * mv.W_IN)
    ny, nx = sub.shape[:2]
    dx = np.minimum(np.arange(nx) + 0.5, nx - np.arange(nx) - 0.5) / nx * width
    dy = np.minimum(np.arange(ny) + 0.5, ny - np.arange(ny) - 0.5) / ny * height
    a = alpha * mv._smooth(dy / FEATHER)[:, None] * mv._smooth(dx / FEATHER)[None, :]
    rgba = np.dstack([sub, np.round(255 * a).astype(np.uint8)])         # uint8: a quarter of float64's memory
    top.imshow(rgba, extent=(xc - width / 2, xc + width / 2, ytop - height, ytop), zorder=2, interpolation="lanczos")
    return ytop - height


class VCam(mv.Cam):
    """A camera for the 9:16 frame: as tall as RH/RW times its width."""
    @property
    def h(self):
        return self.w * RH / RW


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


# ------------------------------------------------------------------------------------------------ the scenes
# Crops in fractions of the full frame (x0, y0, w, h); placements in the reel's inches (9 x 16, from the lower left).
WORLD = (0.0, 0.22, 0.64, 0.74)              # the worlds, left of the panel
WORLD_TALL = (0.0, 0.10, 0.64, 0.86)         # the same, down to IceCube's deepest sensors
PANEL_BARS = (0.655, 0.385, 0.325, 0.475)     # the panel: title and the three bars (down to the L_e - L_mu bar)
PANEL_LE = (0.655, 0.287, 0.325, 0.208)       # the panel: the L_e - L_mu bar and its potential's scale
PANEL_WHERE = (0.655, 0.249, 0.325, 0.036)    # the panel: where the neutrino is
PANEL_LEGEND = (0.655, 0.199, 0.325, 0.046)   # the panel: the flavors' legend
TRIANGLE = (0.262, 0.14, 0.476, 0.83)         # the flavor triangle and its title
TRI_LEGEND = (0.03, 0.752, 0.26, 0.092)       # IceCube's measurement, 68% and 95% C.L.
SPECTRUM = (0.09, 0.13, 0.76, 0.84)          # the spectrum and its title
LEGEND_A = (0.04, 0.905, 0.37, 0.07)          # the limits' legend: existing bounds, today
LEGEND_B = (0.42, 0.905, 0.55, 0.07)          # the limits' legend: the forecast, no claim made


def limit_panel(k):
    """The k-th limit panel (L_e - L_mu, the dark portal, secret interactions) with its title and axis labels."""
    x = 0.07 + 0.322 * k
    return (x - 0.058, 0.155, 0.318, 0.75)


def stop_panel(k):
    """The k-th of the four stops: its title, its picture, the families that act there."""
    w = 0.205
    x = 0.045 + k * (w + 0.026)
    return (x - 0.012, 0.325, w + 0.024, 0.475)


def scene_hook(fig, top, t):
    universe_9x16(fig, mv.S_U + np.array([1.0, -3.5]), 9.5 - 0.5 * t / 4.5, 1.0)
    caption(top, HOOK, mv.ramp(t, 0.3, 1.0) * (1 - mv.ramp(t, 4.0, 4.5)), size=34, y=7.4, dy=0.72)


def scene_universe(fig, top, t):
    img = full_frame(15.5 + t * (40.0 - 15.5) / 12.0)       # the source, the relics, the absorption, a decay
    yb = place(top, img, WORLD, RW / 2, 12.75, 8.4)
    yb = place(top, img, PANEL_BARS, RW / 2, yb - 0.05, 4.8)
    place(top, img, PANEL_LEGEND, RW / 2, yb, 4.8)


def scene_matter(fig, top, t):
    img = full_frame(45.8 + t * (62.3 - 45.8) / 9.0)        # the Milky Way's potential, then the Sun's
    yb = place(top, img, WORLD, RW / 2, 12.75, 8.4)
    yb = place(top, img, PANEL_LE, RW / 2, yb - 0.05, 6.4)
    place(top, img, PANEL_WHERE, RW / 2, yb, 6.4)


def scene_icecube(fig, top, t):
    img = full_frame(62.3 + t * (75.0 - 62.3) / 9.5)        # into the Earth, along its chord, into IceCube: a track
    yb = place(top, img, WORLD_TALL, RW / 2, 12.75, 8.4)
    yb = place(top, img, PANEL_LE, RW / 2, yb - 0.05, 6.0)
    place(top, img, PANEL_WHERE, RW / 2, yb, 6.0)


def scene_earth(fig, top, t):
    x = mv.ramp(t, 3.5, 4.1)                               # the triangle, then the spectrum
    if x < 1:
        img = mv_img(76.0 + min(t, 4.1) * 5.0 / 4.1)
        yb = place(top, img, TRIANGLE, RW / 2, 12.6, 8.4, 1 - x)
        place(top, img, TRI_LEGEND, RW / 2, yb, 4.6, 1 - x)
    if x > 0:
        place(top, mv_img(82.4 + max(t - 3.5, 0.0) * 6.0 / 4.0), SPECTRUM, RW / 2, 12.6, 9.0, x)


def scene_limits(fig, top, t):
    # L_e - L_mu: today and the earlier estimate, then the forecast; then the dark portal and secret interactions
    parts = [(0, 0.0, 5.2, lambda s: 90.6 + s * 3.8 / 3.8 if s < 3.8 else 103.6 + (s - 3.8) * 2.0 / 1.4),
             (1, 5.2, 6.9, lambda s: 106.0 + s * 0.6), (2, 6.9, 8.7, lambda s: 106.0 + s * 0.6)]
    img = None
    for k, a, b, tf in parts:
        al = mv.window(t, a, b, 0.3) if k else 1.0 - mv.ramp(t, b - 0.3, b)
        if al > 0.01:
            img = mv_img(tf(t - a))
            place(top, img, limit_panel(k), RW / 2, 12.55, 6.0, al)
    if img is not None:                        # the legend, once, from the last panel's frame
        ya = place(top, img, LEGEND_A, RW / 2, 4.45, 5.6)
        place(top, img, LEGEND_B, RW / 2, ya, 8.6)


def scene_stops(fig, top, t):
    img = mv_img(109.0 + 1.2 * t)
    for k in range(4):
        place(top, img, stop_panel(k), RW / 4 + (k % 2) * RW / 2, 12.55 - (k // 2) * 4.85, 4.35)


def scene_end(fig, top, t):
    universe_9x16(fig, (mv.UW / 2, mv.UH / 2), 14.0, 0.35 + 0.65 * (1 - mv.ramp(t, 0.3, 1.3)))
    a = mv.ramp(t, 0.6, 1.6)
    for i, line in enumerate(("New interactions of high-energy", "cosmic neutrinos:", "From the Hubble scale to Earth")):
        text(top, RW / 2, 10.6 - 0.72 * i, line, a, size=33)
    for i, line in enumerate(("Mauricio Bustamante, Maria Petropavlova,", "Sudipta Das, Sanjib Kumar Agarwalla")):
        text(top, RW / 2, 8.1 - 0.5 * i, line, a, size=22, color=mv.GRAY)
    if mv.ARXIV:
        text(top, RW / 2, 6.9, rf"arXiv:{mv.ARXIV}", a, size=24)
    text(top, RW / 2, 5.9, YOUTUBE_LINE, mv.ramp(t, 1.6, 2.4), size=24, color=mv.GRAY, style="italic")


_IMG = {}


def mv_img(tf):
    """full_frame, kept for the frame being drawn (a scene may place several parts of one full frame)."""
    key = round(tf, 4)
    if key not in _IMG:
        _IMG.clear()
        _IMG[key] = full_frame(tf)
    return _IMG[key]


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
            # a short fade through the background between scenes
            fade = min(mv.ramp(t, 0.0, 0.25), 1.0 - mv.ramp(t, t1 - t0 - 0.25, t1 - t0)) if key != "hook" else \
                1.0 - mv.ramp(t, t1 - t0 - 0.25, t1 - t0)
            if fade < 1.0:
                top.add_patch(plt.Rectangle((0, 0), RW, RH, fc=mv.BG, ec="none", alpha=1.0 - fade, zorder=40))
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
