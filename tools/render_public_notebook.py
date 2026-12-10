"""Write the public companion repository's notebook (public_repo/notebooks/figures.ipynb).

The cells that draw the limit figures, the existing bounds, the sketch of the limits and the helicity figure are the
paper notebook's (notebooks/paper_figures.ipynb), with their data read from the companion's data/ instead of the
limits export; every other figure is drawn by its module in public_repo/plotting/ (tools/render_public_plotting.py).
Each replacement is checked, so that a change in the paper notebook stops this script instead of slipping through;
the dated notes on who decided what are dropped from the comments (render_public_plotting.scrub), and any private
name left is reported.

    python3 tools/render_public_notebook.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

import nbformat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_public_plotting import leftovers, public_names, scrub, swap  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.environ.get("NULRI_SOURCE", HERE)
OUT = os.path.join(HERE, "public_repo", "notebooks", "figures.ipynb")
TODAY = "icecube_mese_flavor_spectrum"


def paper_cells() -> list:
    nb = json.load(open(os.path.join(SOURCE, "notebooks", "paper_figures.ipynb")))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def cell_with(cells, text: str) -> str:
    hits = [c for c in cells if text in c]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} cells hold {text!r}")
    return hits[0]


def cut(code: str, start: str, end: str, new: str = "") -> str:
    """Replace the text from `start` up to (not including) `end` with `new`; stop if either is missing."""
    i = code.index(start)
    j = code.index(end, i)
    return code[:i] + new + code[j:]


# ------------------------------------------------------------------------------------------------ the data reads

#: The paper notebook's planes, (where, data set, name) -> the companion's data.plane(model, range, data set,
#: composition). Names: <model>_ul, <model>_mev (or <model> alone, the MeV planes of secret interactions); the
#: suffix _fx (or {suffix}) for the fitted source composition.
_PLANE = re.compile(r'plane\((\w+|"\w+"), (ds|"now_icecube"), f"\{model\}(\{w\}|_ul|_mev|)(\{suffix\}|_fx|)"\)')


def _plane(m: re.Match) -> str:
    where, ds, rng, comp = m.groups()
    rng = {"_ul": '"ultralight"', "_mev": '"mev"', "": '"mev"', "{w}": "w"}[rng]
    ds = "ds" if ds == "ds" else f'"{TODAY}"'
    comp = {"{suffix}": "composition", "_fx": '"fitted"', "": '"pion"'}[comp]
    return f"data.plane(model, {rng}, {ds}, {comp})"


def data_access(code: str) -> str:
    """The reads of the limits export, as reads of data/."""
    code, n = _PLANE.subn(_plane, code)
    if "plane(" in re.sub(r"data\.plane\(|\w+_plane\(|ex\.limits_plane\(", "", code):
        raise ValueError("a plane read left: " + re.search(r".*plane\(.*", code).group(0))
    code = re.sub(r"\n[ \t]*suffix = COMPOSITIONS\[composition\]\[0\]\n", "\n", code)
    code = code.replace('suffix = COMPOSITIONS["fitted"][0]', 'composition = "fitted"')
    code = code.replace("COMPOSITIONS[composition][1]", "COMPOSITIONS[composition]")
    code = re.sub(r"(\w+), (\w+), (\w+), _, _ = ex\.field\(", r"\1, \2, \3, _ = ex.field(", code)
    code = re.sub(r'\n[ \t]*w = "si_proj" if ds\.startswith\("proj"\) else "si_now"\n', "\n", code)
    code = re.sub(r'\n([ \t]*)if ds == "now_mese_dr2":\n\1    ul = None[^\n]*\n', "\n", code)
    code = re.sub(r'os\.path\.join\(LIMITS, "nulri_set1_sm", "campaign_final_sm", "cmb_lifetime\.json"\)', '"le"', code)
    code = re.sub(r'os\.path\.join\(LIMITS, "nulri_refit_set", "campaign_si", "cmb_lifetime\.json"\)', '"si"', code)
    if "LIMITS" in code or "now_mese_dr2" in code or "now_icecube" in code:
        raise ValueError("a read of the export left: " + re.search(r".*(LIMITS|now_mese_dr2|now_icecube).*",
                                                                   code).group(0))
    return code


def setup(cells) -> str:
    """The paper notebook's first cell, made the companion's."""
    c = cells[0]
    c = swap(c, "from analysis import exclusion as ex\n", "from plotting import data\nfrom plotting import limits as ex\n")
    c = swap(c, "from analysis import existing_bounds as eb\n", "from plotting import existing_bounds as eb\n")
    c = swap(c, "from analysis.figure_style import", "from plotting.style import")
    c = cut(c, "#: The limits of the final runs", "#: Where the figures go.")
    c = cut(c, "#: Where the figures go.", "#: The source-composition treatments",
            '#: Where the figures go.\nFIGURES = os.path.join(REPO, "figures")\nos.makedirs(FIGURES, exist_ok=True)\n')
    c = swap(c, "#: The source-composition treatments: the planes' suffix, and how the legend names it.\n",
             "#: The source compositions, and how the legends name them.\n")
    c = swap(c, 'COMPOSITIONS = {"pion": ("", r"fixing $f_{e,{\\rm S}} = 1/3$"), "fitted": ("_fx", r"fitting $f_{e,{\\rm S}}$")}',
             'COMPOSITIONS = {"pion": r"fixing $f_{e,{\\rm S}} = 1/3$", "fitted": r"fitting $f_{e,{\\rm S}}$"}')
    c = cut(c, "#: The main-text limit figures show", "#: The regions are drawn largest first",
            "#: The data sets of the limit figures: present data and the forecasts.\nMAIN = DATASETS\n")
    c = cut(c, "def plane(where, ds, name):", "def legend_title(")
    c = swap(c, "COMPOSITIONS[composition][1]", "COMPOSITIONS[composition]")
    c = swap(c, "(analysis/existing_bounds.py)", "(plotting/existing_bounds.py)")
    c = swap(c, """(Table H.1; drawn since 2026-12-07, when the missed-bounds search
    # found them listed but not drawn)""", "(Table H.1; read from a DarkCast download, see\n    # plotting/existing_bounds.py)")
    c = swap(c, 'TODAY_FILL = tint(dict((d[0], d[2]) for d in DATASETS)["now_icecube"])',
             f'TODAY_FILL = tint(dict((d[0], d[2]) for d in DATASETS)["{TODAY}"])')
    c = swap(c, "def cmb_line(ax, path, model,", "def cmb_line(ax, family, model,")
    c = swap(c, "    d = json.load(open(path))\n    pts = [(x, y) for x, y in zip(d[\"log10_m\"], d[model]) if y is not None]",
             '    d = CMB[family]\n    pts = [(x, y) for x, y in zip(d["log10_mass_eV"], d[model]) if y is not None]')
    c = swap(c, "(tools/dp_cmb_bound.py; standard cosmology:", "(standard cosmology:")
    c = swap(c, "\n\ndef cmb_line(", '\n\n#: The CMB bound on the neutrino lifetime, per family (le, dp, si): data/cmb_lifetime.json.\n'
                                     'CMB = data.load("cmb_lifetime")\n\n\ndef cmb_line(')
    c = _save(c)
    c = swap(c, "import json\n", "")
    return c


def _save(c: str) -> str:
    """The companion's save() in place of the paper's, the cell's last function: figures/<name>.pdf, and a PNG copy
    where asked."""
    i = c.index("def save(fig, name, **kw):")
    if re.search(r"^\S", c[i:].split("\n", 1)[1], re.M):
        raise ValueError("save() is no longer the setup cell's last definition")
    new = '''def save(fig, name, png=False, **kw):
    """Writes figures/<name>.pdf (and .png if png); kw go to savefig (e.g. bbox_inches="tight")."""
    fig.savefig(os.path.join(FIGURES, f"{name}.pdf"), **kw)
    if png:
        fig.savefig(os.path.join(FIGURES, f"{name}.png"), dpi=150, **kw)
    print("saved figures/" + name + ".pdf")
'''
    return c[:i] + new


def limit_cells(cells) -> dict:
    out = {}
    le = cell_with(cells, "def limits_lmu_ltau(")
    out["le"] = data_access(le)
    comp = cell_with(cells, "def composition_comparison(")
    out["composition"] = data_access(comp)
    dp = cell_with(cells, "def limits_dark_portal(")
    dp = cut(dp, "#: The CMB bound on the neutrino lifetime as a bound on g_D", "#: The planes' smallest coupling")
    dp = swap(dp, "cmb_line(ax, DP_CMB, model,", 'cmb_line(ax, "dp", model,')
    out["dp"] = data_access(dp)
    si = cell_with(cells, "def limits_secret_interactions_rows(")
    si = cut(si, "#: The CMB bound on the neutrino lifetime for each secret-interaction model", "#: Column titles",
             "#: Where the field that the relics source changes the neutrino masses (data/scalar_field_boundaries.json)."
             '\nSCALAR_FIELD = data.load("scalar_field_boundaries")\n\n\n')
    si = swap(si, 'SCALAR_FIELD["log10_m"]', 'SCALAR_FIELD["log10_mass_eV"]', count=2)
    si = swap(si, "cmb_line(ax, SI_CMB, model)", 'cmb_line(ax, "si", model)', count=2)
    si = swap(si, '    d = json.load(open(SI_CMB))\n    pts = [(x, y) for x, y in zip(d["log10_m"], d.get(model, [])) if y is not None]',
              '    d = CMB["si"]\n    pts = [(x, y) for x, y in zip(d["log10_mass_eV"], d.get(model, [])) if y is not None]')
    # the 4 x 4 figure is no longer in the paper: its function and its loop out
    si = cut(si, "def limits_secret_interactions(composition):", "#: Figs. 14 and 15")
    si = swap(si, """for composition in COMPOSITIONS:
    fig = limits_secret_interactions(composition)
    save(fig, f"limits_secret_interactions_{composition}")
    plt.show()

""", "")
    si = swap(si, "        plt.close(fig)", "        plt.show()")
    si = swap(si, "def si_row_panel(ax, med, nat, fl, suffix, first):", "def si_row_panel(ax, med, nat, fl, composition, first):")
    si = swap(si, "si_row_panel(axes[k], med, nat, fl, suffix, first=(k == 0))",
              "si_row_panel(axes[k], med, nat, fl, composition, first=(k == 0))")
    out["si"] = data_access(si)
    for key, text in (("bounds_le", "save(fig, \"existing_bounds_lelalpha\")"), ("bounds_si", "save(fig, \"existing_bounds_si\")")):
        c = cell_with(cells, text)
        if key == "bounds_si":      # the grids by their names in data/, not by the export's suffixes
            c = swap(c, 'for w in ("_ul", ""):', 'for w in ("ultralight", "mev"):')
        out[key] = data_access(c)
    out["schematic"] = cell_with(cells, "def limits_schematic(")
    hel = cell_with(cells, "def dirac_helicity(")
    hel = cut(hel, "#: The data (tools/dirac_relic_polarization.py).", "#: The panels' points")
    hel = swap(hel, "    z = np.load(POLARIZATION)\n", '    z = data.arrays("dirac_relic_helicity")\n')
    out["helicity"] = hel
    return {k: public_names(scrub(v)).strip("\n") for k, v in out.items()}


# ------------------------------------------------------------------------------------------------ the notebook

def md(text):
    return nbformat.v4.new_markdown_cell(text.strip("\n"))


def code(text):
    return nbformat.v4.new_code_cell(text.strip("\n"))


def module_cell(module, name, call="figure()", tight=False, png=False):
    kw = (", png=True" if png else "") + (', bbox_inches="tight", pad_inches=0.05' if tight else "")
    return code(f"from plotting import {module}\n\nfig = {module}.{call}\nsave(fig, \"{name}\"{kw})\nplt.show()")


def tight(cells, name) -> bool:
    """Whether the paper notebook saves `name` trimmed (bbox_inches="tight")."""
    c = cell_with(cells, f'save(fig, "{name}"')
    return 'bbox_inches="tight"' in c[c.index(f'save(fig, "{name}"'):].split("\n")[0]


def check(cells_code) -> None:
    """pyflakes over the notebook's code, cell after cell, and the private names left in it."""
    text = "\n\n".join(cells_code)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write(text)
    r = subprocess.run([sys.executable, "-m", "pyflakes", fh.name], capture_output=True, text=True)
    os.unlink(fh.name)
    for ln in (r.stdout + r.stderr).splitlines():
        if "redefinition of unused" in ln or "imported but unused" in ln and "Patch" not in ln:
            continue
        print("   pyflakes:", ln.split(":", 1)[-1])
    for ln in leftovers(text):
        print("   private?", ln)


def main() -> int:
    cells = paper_cells()
    S = public_names(scrub(setup(cells))).strip("\n")
    L = limit_cells(cells)
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    C = nb.cells
    C.append(md(r"""
# New interactions of high-energy cosmic neutrinos: From the Hubble scale to Earth

M. Bustamante, M. Petropavlova, S. Das, and S. K. Agarwalla.

This notebook redraws every figure of the paper from the files in `data/`, with the paper's own plotting code, in
`plotting/` and in the cells below. Each section describes one figure, names the files it reads, and draws it; the
figure is saved to `figures/` as a PDF. Run the cells in order, from this folder. The notebook needs neither the
transport code nor the fits that produced the numbers.

The figures set their text with LaTeX in Palatino, as in the paper. Without a LaTeX installation, matplotlib's own
text rendering is used instead, and the figures look slightly different. The laboratory bounds on $L_e - L_\alpha$
above 0.2 MeV come from DarkCast, which this repository does not copy; to draw them, set the environment variable
`DARKCAST` to the folder of a DarkCast download (see the README).
"""))
    C.append(md(r"""
## Setup

The paper's figure style; the folder for the figures; and the helpers that the limit figures share: the data sets'
colors and legend, the existing bounds drawn in gray, the hatched regions and their labels, and the CMB bound on the
neutrino lifetime, drawn as a dotted line.

Two data sets appear in the limit figures, each in its own color:

* **Today: IceCube MESE flavor + spectrum.** IceCube's flavor composition, measured with its medium-energy starting
  events (MESE), and its energy spectrum, from the joint fit of its cascades and tracks.
* **Projected: eight telescopes, 10 yr each.** A forecast with simulated data, without a new interaction, from eight
  future neutrino telescopes.

Two choices of the flavor composition at the sources: fixed to that of pion decay, $f_{e,{\rm S}} = 1/3$ (`pion`),
or fitted (`fitted`). The paper's limit figures show `fitted`.
"""))
    C.append(code(S))
    C.append(md(r"""
## Figure 1: the trip, an artist's rendition

The trip of high-energy astrophysical neutrinos, in four panels that each zoom in on the next: the Universe, the
Milky Way, near the Sun, and inside the Earth, with callouts on what happens along the way. It is a drawing, not to
scale; the continents are Natural Earth's land outlines. The PNG copy is the picture at the top of the README.

Code: `plotting/trip_illustration.py`. Data: `data/trip_illustration.json`.
"""))
    C.append(module_cell("trip_illustration", "trip_illustration", png=True))
    C.append(md(r"""
## Figures 2 and 3: the Feynman diagrams

Figure 2 shows how the mediator of each model couples to neutrinos. Figure 3 shows every process that the
calculation includes, built from those vertices, for a vector mediator and for the scalar. The relic neutrinos are
drawn in gray.

Code: `plotting/diagrams.py`. No data.
"""))
    C.append(code("from plotting import diagrams\n\nfig = diagrams.vertices()\nsave(fig, \"feynman_vertices\")\nplt.show()\n\n"
                  "fig = diagrams.processes()\nsave(fig, \"feynman_processes\")\nplt.show()"))
    C.append(md(r"""
## Figure 4: what each process returns

The energy spectra of the neutrinos that each process returns, for one example of each family, with an incident
$\nu_3$. For $L_e - L_\mu$ and the dark portal: the daughter of a decay of $\nu_3$, split into the one that keeps its
helicity (a neutrino) and the one that flips it (an antineutrino); the scatterings on the relics keep the energy (the
arrow). For secret interactions: the products of one collision on a relic $\nu_3$ at rest, at an incident energy of
10 PeV, channel by channel. The area under each curve is the number of neutrinos per process.

Code: `plotting/secondary_spectra.py`. Data: `data/secondary_spectra.json`.
"""))
    C.append(module_cell("secondary_spectra", "secondary_spectra", tight=tight(cells, "secondary_spectra")))
    C.append(md(r"""
## Figure 5: the mean free paths

The mean free paths and decay lengths of high-energy neutrinos at $z = 0$, for the examples of Fig. 4. For
$L_e - L_\mu$ and the dark portal: the decay lengths of $\nu_2$ and $\nu_3$, and the scatterings of $\nu_3$ on the
relics. For secret interactions: the mean free path of $\nu_3$ on the relics, channel by channel. The dashed line is
the Hubble length.

Code: `plotting/mean_free_paths.py`. Data: `data/mean_free_paths.json`.
"""))
    C.append(module_cell("mean_free_paths", "mean_free_paths", tight=tight(cells, "mean_free_paths")))
    C.append(md(r"""
## Figure 6: the potential along the trip

The potential of $L_e - L_\mu$ over the oscillation term, $2E(1+z)V/\Delta m^2_{21}$, at an observed energy of
500 TeV, along the paths of Fig. 7, for $M = 10^{-20}$ eV and two couplings. Where this ratio exceeds 1 (dashed),
the potential starts to set the flavor. The dotted lines are the potential at the detector, which the earlier
estimate applied along the whole trip.

Code: `plotting/potential_along_trip.py`. Data: `data/potential_along_trip.json`.
"""))
    C.append(module_cell("potential_along_trip", "potential_along_trip", tight=tight(cells, "potential_along_trip")))
    C.append(md(r"""
## Figure 7: the six species along the trip

Where along the trip each family of mediators acts: the flux of each species, neutrinos and antineutrinos of each
flavor, at an observed energy of 500 TeV, from sources at $z = 1.8$-$2.2$ to the detector, divided by the total once
the sources stop emitting. The columns follow the panels of Fig. 1: the Universe, one line of sight across the Milky
Way, one path past the Sun, and one chord through the Earth. The last row is $L_e - L_\mu$ with a weaker coupling,
$g' = 10^{-24}$, where the potential of the Sun sets the flavor.

Code: `plotting/species_along_trip.py`. Data: `data/species_along_trip.json`.
"""))
    C.append(module_cell("species_along_trip", "species_along_trip", tight=tight(cells, "species_along_trip")))
    C.append(md(r"""
## Figure 8: the spectrum of each flavor at the end of each stage

For the cases of Fig. 7, with sources at every redshift: the energy spectrum of each flavor, neutrinos (solid) and
antineutrinos (dashed), at the end of each stage of the trip, over the all-flavor flux without a new interaction;
dotted, each flavor's share without a new interaction.

Code: `plotting/spectra_at_stops.py`. Data: `data/spectra_at_stops.json`.
"""))
    C.append(module_cell("spectra_at_stops", "spectra_at_stops", tight=tight(cells, "spectra_at_stops")))
    C.append(md(r"""
## Figure 9: what each ingredient of the calculation does

One example per family of mediators, each disfavored at 95% C.L. by IceCube's flavor composition and spectrum. Each
numbered point, and the line of its color below, adds one ingredient to those before it. Top: the flavor composition,
averaged over 5 TeV-10 PeV with each flavor weighted by its expected number of MESE events, against IceCube's
measurement with these events (68% and 95% C.L.). Bottom: the all-flavor flux at the detector relative to no new
interaction.

Code: `plotting/three_classes.py`. Data: `data/three_classes.json`.
"""))
    C.append(module_cell("three_classes", "three_classes", tight=tight(cells, "three_classes")))
    C.append(md(r"""
## Figure 10: IceCube's event rates

IceCube's event rates with and without a new interaction, for the examples of Fig. 9: the starting cascades and the
through-going tracks against reconstructed energy, and the tracks above 10 TeV against declination. Sources and
backgrounds are held at their best fit without a new interaction.

Code: `plotting/event_rates.py`. Data: `data/event_rates.json`.
"""))
    C.append(module_cell("event_rates", "event_rates", tight=tight(cells, "event_rates")))
    C.append(md(r"""
## Figure 11: which process sets the limits, a sketch

A cartoon, not a computed limit: the mass axis is not to scale. At low masses, decays of the heavier neutrinos set
the limits, at fixed $g/M$; above $m_3 - m_1 \approx 0.05$ eV, hard collisions with the relics; from about 1 MeV to
tens of MeV, resonant absorption on the relics, one dip per relic mass state.

No data.
"""))
    C.append(code(L["schematic"]))
    C.append(md(r"""
## How a limit is read (Figs. 12-15 and F.1)

Each plane is a grid of fits: at each mediator mass and coupling, the $\chi^2$ is minimized over every other
parameter (`data/chi2/`). At each mass, a coupling is disfavored at 95% C.L. where $\Delta\chi^2 \geq 3.84$, counted
from the lowest $\chi^2$ at that mass, or from the fit without a new interaction where that is lower. Only upper
limits are read: where the data prefer a new interaction at a mass, no coupling below the best-fit one is counted as
excluded. Isolated specks, of at most three grid points and none above $\Delta\chi^2 = 5$, are dropped. Between the
grid's couplings, $\Delta\chi^2$ is interpolated with a monotone cubic.

Each model has two grids, one of ultralight masses and one of MeV masses; the figures join them. The thin excluded
bands of the ultralight grids are left out of the figures; `data/limits.json` lists them under
`thin_bands_not_shown`. `plotting/limits.py` does all of this, and `data/limits.json` holds the result, mass by mass.

Each limit figure is drawn twice: with the source composition fitted (`_fitted`, the paper's figure) and with
pion-decay sources (`_pion`).
"""))
    C.append(md(r"""
## Figure 12: limits on $L_e - L_\mu$ and $L_e - L_\tau$

Limits on the coupling $g'$ of the $L_e - L_\mu$ (top) and $L_e - L_\tau$ (bottom) gauge bosons, against their mass
$M$. Each shaded region is disfavored at 95% C.L. by one data set. The insets enlarge the MeV masses. Existing bounds
are in gray; the dashed line is the earlier estimate, which evaluated the potential only at the detector. The dotted
line is the CMB bound on the neutrino lifetime, which excludes the couplings above it if the relic neutrinos are
present at recombination. The region beyond perturbative unitarity is hatched.

Data: `data/chi2/le_lmu__*.json`, `data/chi2/le_ltau__*.json`, `data/existing_bounds.json`, `data/cmb_lifetime.json`.
"""))
    C.append(code(L["le"]))
    C.append(md(r"""
## Figure 13: limits on the dark portal

Limits on the coupling of the dark-portal mediator, $g_D |U_{\alpha 4}|^2$, against its mass, for the mediator coupled
to $\nu_e$, $\nu_\mu$, and $\nu_\tau$ (top to bottom). The hatched region, above $g_D |U_{\alpha 4}|^2/M =
10^{-2}$ eV$^{-1}$, is where the scatterings of the mediator's longitudinal mode are left out and, higher up, where
perturbative unitarity fails; the paper makes no claim there. In gray, big-bang nucleosynthesis and Planck on a
mediator in equilibrium with the neutrinos. The dotted line is the CMB bound on the neutrino lifetime.

Data: `data/chi2/dp_*.json`, `data/existing_bounds.json`, `data/cmb_lifetime.json`.
"""))
    C.append(code(L["dp"]))
    C.append(md(r"""
## Figures 14 and 15: limits on secret interactions

Limits on secret neutrino interactions, against the mass of the mediator: a scalar (Fig. 14) or a vector (Fig. 15),
with Majorana (top four panels) or Dirac neutrinos (bottom four), coupled to $\nu_e$, $\nu_\mu$, $\nu_\tau$, or all
flavors. For the scalar, the hatched region is where the field that the relic neutrinos source changes the neutrino
masses and mixing, which the paper does not model; for the vector, it is where the scatterings of its longitudinal
mode are left out, above $g/M = 10^{-2}$ eV$^{-1}$, and where perturbative unitarity fails. Existing bounds are in
gray; the dotted line is the CMB bound on the neutrino lifetime, where it falls inside the panel.

Data: `data/chi2/si_*.json`, `data/existing_bounds.json`, `data/scalar_field_boundaries.json`,
`data/cmb_lifetime.json`.
"""))
    C.append(code(L["si"]))
    C.append(md(r"""
## Figure C.1: the helicity of the relic neutrinos

The flux of high-energy neutrinos with secret interactions coupled to $\nu_e$, relative to that without a new
interaction, for two mediators at two points each. Dirac relics at rest, in motion with their helicity ignored, and in
motion with their helicity kept; and Majorana relics in motion. The lightest neutrino has a mass of $10^{-6}$ eV, so
the lightest relic is relativistic.

Data: `data/dirac_relic_helicity.json`.
"""))
    C.append(code(L["helicity"]))
    C.append(md(r"""
## Figure E.1: the mean free path of $\nu_3$ on each relic, secret interactions

The mean free path of a high-energy $\nu_3$ on each relic neutrino, and on all three, for the four models of secret
interactions, channel by channel, with the motion of the relics included in every channel.

Code: `plotting/mean_free_paths_by_relic.py`. Data: `data/mean_free_paths_by_relic.json`.
"""))
    C.append(module_cell("mean_free_paths_by_relic", "mean_free_paths_by_relic",
                         tight=tight(cells, "mean_free_paths_by_relic")))
    C.append(md(r"""
## Figure F.1: $L_e - L_\mu$ with the source composition fitted or fixed

The limits on $L_e - L_\mu$ with the flavor composition at the sources fitted (filled regions, as in Fig. 12) or
fixed to that of pion decay (dashed edges), for present data and for the forecasts.

Data: `data/chi2/le_lmu__*.json`, `data/existing_bounds.json`, `data/cmb_lifetime.json`.
"""))
    C.append(code(L["composition"]))
    C.append(md(r"""
## Figures H.1 and H.2: the existing bounds, one by one

The existing bounds of Figs. 12, 14, and 15, each drawn on its own and colored by kind (laboratory, astrophysical,
cosmological), with our limit from present data, with the source composition fitted, for reference. Figure H.1:
$L_e - L_\alpha$, with masses above $10^{-5}$ eV enlarged on the right. Figure H.2: the secret-interaction panels
whose gray region merges more than one bound. Each bound's source is in `data/existing_bounds.json` and in Table H.1
of the paper.

Data: `data/existing_bounds.json`, `data/chi2/`, `data/cmb_lifetime.json`.
"""))
    C.append(code(L["bounds_le"]))
    C.append(code(L["bounds_si"]))
    C.append(md(r"""
## Figure I.1: IceCube's preference for a new mediator

How much present IceCube data prefer a new mediator to no new interaction, against its mass: at each mass, the
$\chi^2$ without a new interaction minus the lowest $\chi^2$ over the coupling, with the source composition fitted.

Code: `plotting/preference.py`. Data: `data/preference.json`.
"""))
    C.append(module_cell("preference", "preference", tight=tight(cells, "preference")))
    C.append(md(r"""
## Figure J.1: where the earlier estimate and our limits on $L_e - L_\mu$ part

Limits at 95% C.L. for pion-decay sources and IceCube's flavor composition and spectrum, from the earlier estimate to
ours, one ingredient at a time: the earlier estimate as published; its method (the potential at the detector only)
with our data and fit; our transport without decays or collisions on the relics; and our full calculation.

Code: `plotting/provenance.py`. Data: `data/provenance.json`.
"""))
    C.append(module_cell("provenance", "provenance", tight=tight(cells, "provenance")))
    check([c.source for c in C if c.cell_type == "code"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    nbformat.write(nb, OUT)
    print("wrote", OUT, len(C), "cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
