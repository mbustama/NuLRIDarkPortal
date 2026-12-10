"""
existing_bounds.py -- the bounds of other works drawn in gray on the paper's limit figures (Appendix G; started
2026-11-07). Each curve is (mediator mass M [eV], coupling) in the coordinates of our planes, with the excluded side
above it, and a provenance record: the source, its figure, how the numbers were obtained, and what is still to be
verified before the paper uses it.

The curves on disk come from Mauricio's earlier projects (src/data/existing_bounds/README.md says from where);
coupling conventions: g' for L_e - L_alpha, the coupling of Eq. (lag_le), which is the "effective coupling G' = g_Z'"
of Singh, Bustamante & Agarwalla, JHEP 09 (2024) 055, Eq. (2.6), whose Fig. 1 drew these same files.
"""
import os

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "data", "existing_bounds")
CM_TO_INV_EV = 5.067730716e4          # 1 cm in eV^-1
G_GRAV = 1.7518e-45                   # the gravitational coupling G_N m_u^2 (as in the source script)

# key: label, the models whose figures show it, its file (log10 M/eV, log10 coupling) or None, kind, notes
BOUNDS = {
    "coloma_osc": dict(label="Oscillation data (global fit)", texkey="Coloma:2020gfv", models=["le_lmu"],
                       file="coloma_2009.14220_emu.txt", kind="curve",
                       verify="L_e - L_mu only on disk (L_e - L_tau to digitize from the same figure); C.L. "
                              "as labeled in JHEP 09 (2024) 055 (2 sigma)"),
    "dror_early_universe": dict(label="Early Universe (longitudinal mode)", texkey="Dror:2020fbh",
                                models=["le_lmu", "le_ltau"],
                                file={"le_lmu": "dror_2004.04750_fig4_dirac_emu.txt",
                                      "le_ltau": "dror_2004.04750_fig4_dirac_etau.txt"}, kind="curve",
                                verify="Dirac neutrinos (Fig. 4); our neutrinos are Majorana: take Dror's "
                                       "Majorana case if it differs"),
    "precession": dict(label="Planetary precession", texkey="KumarPoddar:2020kdz", models=["le_lmu", "le_ltau"],
                       file="poddar_2002.02935_precession.txt", kind="curve",
                       verify="C.L. to check in the source; one curve used for both models"),
    "binaries": dict(label="Compact binaries", texkey=None, models=[],
                     file="poddar_1908.09732_binaries.txt", kind="curve",
                     verify="NOT DRAWN: arXiv:1908.09732 bounds a gauged L_mu - L_tau (its title, checked "
                            "2026-11-08); in a neutron star the L_e - L_mu charge is n_e - n_mu, not n_mu, so the "
                            "curve does not carry over (JHEP 09 (2024) 055, Fig. 1, labeled it L_e - L_mu)"),
    "astro_flavor_2023": dict(label="High-energy flavor (earlier estimate)", texkey="Agarwalla:2023sng",
                              models=["le_lmu", "le_ltau"],
                              file={"le_lmu": "agarwalla_2305.03675_emu.txt",
                                    "le_ltau": "agarwalla_2305.03675_etau.txt"}, kind="curve",
                              verify="95% C.L., estimated IceCube 2020 flavor data, normal ordering",
                              # his choice 2026-11-21: a dashed line, not part of the gray union -- it evaluates the
                              # potential at the detector only, which overstates its effect (paper, Sec. results)
                              line="dashed", line_label="Earlier estimate"),   # his "Write 'Earlier estimate' only" (2026-12-03)
    "torsion": dict(label="Torsion balance", texkey=None, models=["le_lmu", "le_ltau"],
                    file="adelberger_0712.0607_torsion_raw.txt", kind="torsion",
                    verify="no charge-per-mass (Z/A) factor applied, as in the source script; INSPIRE texkey to fetch"),
    "superradiance": dict(label="Black-hole superradiance", texkey="Baryakhtar:2017ngi", models=["le_lmu", "le_ltau"],
                          file=None, kind="mass_bands",
                          bands=[(3.924e-14, 1.715e-11), (1.657e-19, 2.103e-17), (5.110e-20, 1.083e-19)],
                          verify="mass ranges excluded at weak coupling (1704.05081 Fig. 5); where they stop "
                                 "applying at strong coupling is not drawn"),
}


BOUNDS["cmb_lifetime"] = dict(label="CMB (neutrino lifetime)", texkey="Chen:2022idm",
                              models=["dp_e", "dp_mu", "dp_tau", "le_lmu", "le_ltau"], file=None, kind="computed",
                              verify="computed with our decay rates (cmb_lifetime below, Chen et al. 2022 Eq. 36; until "
                                     "2026-12-07 Escudero & Fairbairn 2019); Planck 2018, 95% credible")


def _path(name):
    return os.path.join(HERE, name)


def load(key, model=None):
    """(M [eV], coupling) arrays of a curve, or the list of (M_lo, M_hi) [eV] of a mass-band bound."""
    b = BOUNDS[key]
    if b["kind"] == "mass_bands":
        return b["bands"]
    f = b["file"][model] if isinstance(b["file"], dict) else b["file"]
    d = np.loadtxt(_path(f))
    if b["kind"] == "torsion":
        lam_m, alpha = d[:, 0], d[:, 1]
        M = 1.0 / (lam_m * 1e2 * CM_TO_INV_EV)
        g = np.sqrt(alpha * G_GRAV * 4.0 * np.pi)
        o = np.argsort(M)
        return M[o], g[o]
    return 10.0 ** d[:, 0], 10.0 ** d[:, 1]


def for_model(model):
    """The keys of the bounds drawn on `model`'s figure ('le_lmu', 'le_ltau', ...)."""
    return [k for k, b in BOUNDS.items() if model in b["models"]]


# ---------------------------------------------------------------- DarkCast (MeV-GeV laboratory bounds, L_e - L_alpha)
# DarkCast's recast limits (gitlab.com/darkcast/releases; GPL-2+, so not copied into this repository): one file per
# experiment, columns mass [GeV], lower[, upper] coupling, for a boson with charges +1 (e, nu_e) and -1 (alpha, nu_alpha)
# plus the loop-induced kinetic mixing -- the coupling g' of Eq. (lag_le) (checked in DarkCast's models/Le-L*_boson.py,
# 2026-11-07). The folder is read from NULRI_DARKCAST, default ~/Research/nulri_data/darkcast/darkcast.
DARKCAST = os.environ.get("NULRI_DARKCAST", os.path.expanduser("~/Research/nulri_data/darkcast/darkcast"))
DARKCAST_MODEL = {"le_lmu": "Le-Lmu_boson", "le_ltau": "Le-Ltau_boson"}


def darkcast(model):
    """[(experiment, M [eV], g_lower, g_upper or None)] of DarkCast's recast limits for `model`; [] if not available.
    The excluded region of each lies between its lower and upper curves (above the lower one where there is no
    upper)."""
    import glob as _glob
    d = os.path.join(DARKCAST, "recast", "limits", DARKCAST_MODEL.get(model, ""))
    out = []
    for f in sorted(_glob.glob(os.path.join(d, "*.lmt"))):
        cols = open(f).readline().lstrip("#").split()
        a = np.loadtxt(f, ndmin=2)
        if a.size == 0:
            continue
        up = a[:, cols.index("upper")] if "upper" in cols else None
        out.append((os.path.basename(f)[:-4], a[:, 0] * 1e9, a[:, cols.index("lower")], up))
    return out


# ---------------------------------------------------------------- computed: the CMB bound on invisible neutrino decay
# Escudero & Fairbairn, arXiv:1907.05425, Eq. (13) (Planck 2018 TTTEEE+lowE+lensing, 95% C.L.):
# tau(nu_i -> nu_j + boson) > 1.3e9 s (m_i / 0.05 eV)^3. Our rate is dp_decay.rest_rates (with the longitudinal mode's
# (m_i^2 - m_j^2)^2 / M^2 term), so for L_e - L_alpha this is the kind of bound Dror (arXiv:2004.04750, Fig. 4, red)
# draws. The lightest mass is profiled in our planes, so the curve takes, at each M, the weakest bound over the
# lightest masses given (the most conservative). Caveat: the bound assumes the boson is not converted back into
# neutrinos before recombination (decision B's decay back acts on the high-energy beam, not on this).
CMB_TAU_S = 1.3e9
S_TO_INV_EV = 1.0 / 6.582119569e-16
# SUPERSEDED (2026-12-07, his choice): Barenboim et al., arXiv:2011.01502, showed that the anisotropic stress damps at
# a rate ~ (m/E)^5 / tau_0, not ~ (m/E)^3 / tau_0, so the limit above is far too strong; Chen, Oldengott, Pierobon &
# Wong, arXiv:2203.09075 (Chen:2022idm), Eq. (36), add the daughter neutrino's mass (scenario A, one decay channel;
# Planck 2018, 95% credible): tau_0(nu_i -> nu_j + boson) > 1.2e6 s F[0.12 m_i / 0.05 eV] Phi(m_j / m_i)
# (m_i / 0.05 eV)^5, with F their Eq. (15) and Phi their Eq. (17). Valid for a massless boson with any matrix element
# (they name gauged L_i - L_j vectors), a parent below 0.1 eV, decays after neutrino decoupling while the parent is
# ultra-relativistic. Applied channel by channel: any one channel over its limit excludes the coupling (more channels
# only add damping, their scenario B). Lightest masses up to 0.03 eV, the Planck bound Sum m < 0.12 eV that our fits use
# as a prior (his choice 2026-12-07); our massive mediators: valid well below the mass gap, extrapolated near it.
CHEN_TAU_S = 1.2e6
CHEN_M_LIGHTEST = (1e-6, 1e-4, 1e-3, 3e-3, 1e-2, 2e-2, 3e-2)


def chen_F(x):
    """Chen et al. (arXiv:2203.09075) Eq. (15): F(x) = exp(-x) [-1 + x - exp(x) (x^2 - 2) Gamma(0, x)] / 2."""
    from scipy.special import exp1
    x = np.asarray(x, dtype=float)
    return 0.5 * np.exp(-x) * (-1.0 + x - np.exp(x) * (x * x - 2.0) * exp1(x))


def chen_Phi(y):
    """Chen et al. Eq. (17): the daughter mass's phase-space factor, (1 - y^4 + 4 y^2 ln y) / (1 - y^2), y = m_j / m_i;
    1 at y = 0, 0 at y = 1."""
    y = float(y)
    if y <= 0.0:
        return 1.0
    if y >= 1.0:
        return 0.0
    return (1.0 - y ** 4 + 4.0 * y * y * np.log(y)) / (1.0 - y * y)


def chen_tau_min_s(m_parent, m_daughter):
    """Chen et al. Eq. (36), scenario A: the smallest allowed rest-frame lifetime (s) of nu_parent -> nu_daughter +
    boson (masses in eV)."""
    r = m_parent / 0.05
    return CHEN_TAU_S * float(chen_F(0.12 * r)) * chen_Phi(m_daughter / m_parent) * r ** 5


def cmb_lifetime(cfg_path, masses_eV, m_lightest=None, g_ref=1e-8, bound="chen2022"):
    """(M [eV], coupling bound) of the CMB lifetime bound on the coupling of the plane in `cfg_path` (its y axis):
    every rate scales as g^2; the bound excludes couplings above the curve. bound 'chen2022' (default, see above):
    each channel nu_i -> nu_j against chen_tau_min_s, lightest masses CHEN_M_LIGHTEST; 'escudero2019' (superseded,
    kept for cross-checks): each heavier state's total rate against CMB_TAU_S (m_i / 0.05 eV)^3, lightest masses
    1e-6..0.1 eV as drawn until 2026-12-07. np.nan where no decay is open at any lightest mass."""
    if m_lightest is None:
        m_lightest = CHEN_M_LIGHTEST if bound == "chen2022" else (1e-6, 1e-4, 1e-3, 1e-2, 3e-2, 0.1)
    import json as _json
    import sys as _sys
    _sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")]
    import dark_portal_solver as dps
    import dp_absorption
    import dp_decay
    from dp_core import construct_PMNS
    from analysis.config import from_dict
    raw = _json.load(open(cfg_path))
    model = from_dict(raw, cfg_path).model()
    xn, yn = raw["planes"][0]["x"], raw["planes"][0]["y"]
    out = np.full(len(masses_eV), np.nan)
    for k, M in enumerate(masses_eV):
        best = np.nan
        for ml in m_lightest:
            v = {xn: float(M), yn: g_ref, "m_lightest_eV": ml}
            E, p = dps.build_solver_params(model._run_cfg(model._overrides(v)))
            m = np.asarray(p["m_nu_bg_arr"], dtype=np.float64)
            U = construct_PMNS(p["th12"], p["th13"], p["th23"], p["d_cp"])
            if p.get("si"):      # secret interactions: scalar or vector, Majorana or Dirac (2026-12-07)
                import dp_si_light
                si = p["si"]
                Gam = dp_si_light.rest_rates(np.asarray(si["g_flavor"], dtype=np.complex128), U, m,
                                             float(si["m_phi_eV"]), si["mediator"], si["majorana"])
            else:
                if p.get("G_coupling") is not None:
                    G = np.asarray(p["G_coupling"], dtype=np.complex128)
                else:
                    u = np.array([p["u_e"], p["u_mu"], p["u_tau"]], dtype=np.complex128)
                    G = dp_absorption.dark_portal_coupling(p["g_D"], u, 0.0)
                Gam, _ = dp_decay.rest_rates(G, U, m, float(M))
            gs = []
            for i in range(3):
                if bound == "escudero2019":
                    tot = Gam[i].sum()
                    if tot > 0.0:
                        tau_min = CMB_TAU_S * S_TO_INV_EV * (m[i] / 0.05) ** 3
                        gs.append(g_ref * np.sqrt(1.0 / (tot * tau_min)))     # rate = tot (g / g_ref)^2
                    continue
                for j in range(3):
                    if Gam[i, j] > 0.0:
                        tau_min = chen_tau_min_s(m[i], m[j]) * S_TO_INV_EV
                        if tau_min > 0.0:
                            gs.append(g_ref * np.sqrt(1.0 / (Gam[i, j] * tau_min)))
            if gs:
                g_ml = min(gs)                                   # the most constraining state at this lightest mass
                best = g_ml if not np.isfinite(best) else max(best, g_ml)   # the weakest over lightest masses
        out[k] = best
    return np.asarray(masses_eV, dtype=float), out


# ---------------------------------------------------------------- digitized 2026-11-08 (the PDFs' vector paths)
# Each file's header records the source, figure, curve, C.L., the coupling convention as written, the excluded side and
# the method; src/data/existing_bounds/README.md lists them. Factors to our couplings (checked against each source's
# Lagrangian): Dror's g_X, Coloma's g', Bauer's g_x = our g' (L_e - L_alpha); Blinov's g_phi and Brdar's y = our G
# (scalar, Majorana: (1/2)(g phi nu nu + h.c.) = -kappa phi G nubar nu with kappa = 1/2); the white paper's figures
# follow Blinov's normalization (inferred from their coinciding lab lines). `draw` False: kept for cross-checks only.
_LE = ("le_lmu", "le_ltau")
_F = {"le_lmu": "emu", "le_ltau": "etau"}


def _reg(key, label, texkey, models, file, draw=True, verify="", kind="curve", region="above"):
    BOUNDS[key] = dict(label=label, texkey=texkey, models=list(models), file=file, kind=kind, draw=draw,
                       verify=verify, region=region)


# L_e - L_alpha, ultralight: Coloma et al. v5 (2 sigma) replaces the older file; their own fifth-force and equivalence-
# principle recasts per model replace the torsion-balance curve (which had no charge-per-mass factor)
BOUNDS["coloma_osc"]["draw"] = False
BOUNDS["coloma_osc"]["verify"] = "SUPERSEDED by coloma_osc_v5 (0.24-0.43 dex below it; an older digitization)"
BOUNDS["torsion"]["draw"] = False
BOUNDS["torsion"]["verify"] = "SUPERSEDED by Coloma et al.'s model-specific fifth-force/EP recasts"
for k in BOUNDS:
    BOUNDS[k].setdefault("draw", True)
    BOUNDS[k].setdefault("region", "above")
_reg("coloma_osc_v5", "Oscillations (global fit)", "Coloma:2020gfv", _LE,
     {m: f"coloma_2009.14220v5_fig2_{_F[m]}_osc.txt" for m in _LE}, verify="2 sigma (Delta chi^2 > 4)")
_reg("coloma_fifthforce", "Fifth-force searches", "Coloma:2020gfv", _LE,
     {m: f"coloma_2009.14220v5_fig2_{_F[m]}_fifthforce.txt" for m in _LE})
_reg("coloma_eqprinc", "Equivalence-principle tests", "Coloma:2020gfv", _LE,
     {m: f"coloma_2009.14220v5_fig2_{_F[m]}_eqprinc.txt" for m in _LE})
for curve, label, draw in (("mesons", "Meson decays (longitudinal mode)", True),
                           ("0vbb", r"$0\nu\beta\beta$ with emission", True),
                           ("bbn_sn", "BBN and supernovae (longitudinal mode)", True),
                           ("nudecay_lab", "Neutrino decay (solar neutrinos)", True),
                           ("nudecay_cmb", "Neutrino decay (CMB, Dror)", False),
                           ("unitarity", "Unitarity (Dror's estimate)", False),
                           ("prev_nuosc", "Oscillations (as in Dror)", False),
                           ("prev_fifthforce_ep", "Fifth force + EP (as in Dror)", False)):
    _reg(f"dror_{curve}", label, "Dror:2020fbh", _LE,
         {m: f"dror_2004.04750_fig4_majorana_{_F[m]}_{curve}.txt" for m in _LE}, draw=draw,
         verify={"nudecay_cmb": "replaced by cmb_lifetime (Planck 2018, our rates)",
                 "unitarity": "our own unitarity line is 0.66 dex stronger; cross-check only",
                 "prev_nuosc": "replaced by coloma_osc_v5", "prev_fifthforce_ep": "replaced by Coloma's recasts"
                 }.get(curve, "Majorana panel; C.L. not stated in the paper"))
BOUNDS["dror_early_universe"]["draw"] = False
BOUNDS["dror_early_universe"]["verify"] = "DIRAC panel: replaced by the Majorana curves dror_*"
# L_e - L_alpha, ultralight: IceCube DeepCore atmospheric neutrinos (his go 2026-12-01; tools/deepcore_bounds.py)
_reg("garg_deepcore", "DeepCore (potential at the detector)", "Garg:2026gwx", _LE,
     "garg_2601.01220_fig1.txt", verify="90% C.L.; one trace of both curves of Fig. 1 (they coincide within the line width)")
BOUNDS["garg_deepcore"]["draw"] = False     # his decision 2026-12-07: removed from every figure and table (it takes the
                                            # potential at the detector; Cardenas:2026vop follows it along each path)
_reg("cardenas_deepcore", "DeepCore (potential along each path)", "Cardenas:2026vop", _LE,
     {m: f"cardenas_2611.14642_{_F[m]}.txt" for m in _LE}, verify="90% C.L., observed; from its data release")
# L_e - L_alpha, eV to sub-MeV: stellar cooling, Li & Xu arXiv:2304.12907 Fig. 4 (2026-12-07, his "Yes, download it";
# found by the missed-bounds search: nothing was drawn from 0.1 eV to 0.23 MeV). Energy-loss criteria (Sun < 10% L_sun;
# RG and HB cores < 10 erg/g/s), the weaker edge of each band; coupling = our g' (their Eq. 4.5, no hadron coupling)
for curve, label in (("solar", "Solar cooling"), ("hb", "Horizontal-branch cooling"), ("rg", "Red-giant cooling")):
    _reg(f"lixu_{curve}", label, "Li:2023vpv", _LE, f"lixu_2304.12907_fig4_le_{curve}.txt",
         verify="energy-loss criterion, no statistical C.L.; the paper treats L_e - L_mu and L_e - L_tau as one model")
# L_e - L_alpha, 10 keV - 80 MeV: Borexino Phase-II nu-e scattering, Coloma et al. arXiv:2204.03011 Fig. 5 (2026-12-07,
# his "Download Borexino paper": fills 200-228 keV between the stellar bands and DarkCast's Borexino); 90% C.L.
_reg("coloma_borexino", "Borexino (nu-e scattering)", "Coloma:2022umy", _LE,
     {"le_lmu": "coloma_2204.03011_fig5_emu_borexino.txt", "le_ltau": "coloma_2204.03011_fig5_etau_borexino.txt"},
     verify="90% C.L. two-sided; flat part 10^-6.2 vs Eq. (5.1)'s one-sided 5.8e-7 (consistent, chi^2 ~ g^4)")
# The dark portal: big-bang nucleosynthesis + Planck on a Z_D in thermal equilibrium with the neutrinos before they
# decouple (2026-12-07, his "All four, assuming they really do apply"). Sabti et al., arXiv:1910.01649, Table 2
# (95.4% C.L.): a neutrinophilic vector (g = 3) in equilibrium must be heavier than 8.3 MeV (BBN + Planck). The bound
# holds only where Z_D reaches equilibrium before T ~ 2 MeV; our estimate of that coupling, zd_equilibrium_coupling,
# drawn with a factor-10 margin in the coupling (1e4 in the 2->2 rate, 1e2 in the inverse-decay rate).
SABTI_VECTOR_MEV = 8.3
H_2MEV_EV = 1.8e-15        # H at T = 2 MeV (g* = 10.75), eV


def zd_equilibrium_coupling(M_eV, margin=10.0):
    """Our estimate of the smallest coupling g (to one flavor, our G) that brings Z_D into equilibrium with the
    neutrinos by T = 2 MeV, times `margin`: the smaller of (i) inverse decays nu nubar -> Z_D, rate ~ Gamma_D M / (3T)
    with Gamma_D = g^2 M / (24 pi), so g^2 > 72 pi T H / M^2; (ii) pair processes nu nubar -> Z_D Z_D, rate
    ~ 0.09 T^3 g^4 ln(s/M^2) / (8 pi s) with s ~ 20 T^2 and ln ~ 20, so g^4 > H / (0.0036 T). Order-of-magnitude
    (Huang:2017egl's BBN thresholds, 6e-10 at 1 MeV and 8e-6 below 100 eV, agree within a factor ~2)."""
    T = 2e6
    M = np.asarray(M_eV, dtype=float)
    g_id = np.sqrt(72.0 * np.pi * T * H_2MEV_EV) / M
    g_pp = (H_2MEV_EV / (0.0036 * T)) ** 0.25
    return margin * np.minimum(g_id, g_pp)


BOUNDS["sabti_bbn_planck_zd"] = dict(label="BBN + Planck (Z_D in equilibrium)", texkey="Sabti:2019mhn",
                                     models=["dp_e", "dp_mu", "dp_tau"], file=None, kind="computed_region",
                                     verify="m_Z_D > 8.3 MeV at 95.4% if Z_D thermalizes before neutrino decoupling; "
                                            "drawn above 10 x our equilibrium estimate (zd_equilibrium_coupling)")
# The dark portal and secret-interaction vectors: Z -> nu nubar V, Laha, Dasgupta & Beacom, arXiv:1304.3460 Sec. II.1:
# g_nu < 0.03 (one-sided 90%), nearly independent of m_V; longitudinal terms cancel (Ward identity), so only the
# coupling to Standard-Model neutrinos enters; above the couplings of our figures (not drawn), listed in Table H.1.
BOUNDS["laha_zinv"] = dict(label="Z invisible width", texkey="Laha:2013xua", models=["dp_e", "dp_mu", "dp_tau"],
                           file=None, kind="value", value=0.03, verify="one-sided 90%; off the plotted couplings")
# L_e - L_alpha, MeV: Bauer et al. (above 2 MeV; SN and BBN not shown there), besides DarkCast
for curve, label in (("whitedwarfs", "White-dwarf cooling"), ("superk", "Super-K (matter effects)")):
    _reg(f"bauer_{curve}", label, "Bauer:2018onh", _LE,
         {"le_lmu": f"bauer_1803.05466_fig14_emu_{curve}.txt", "le_ltau": f"bauer_1803.05466_fig15_etau_{curve}.txt"},
         verify="drawn by the source above 2 MeV only" + ("; trapping edge g' = 0.082 M/GeV not drawn"
                                                          if curve == "whitedwarfs" else ""))
# secret interactions, scalar, Majorana
_SI = {"e": "ee", "mu": "mumu", "tau": "tautau", "universal": "universal"}
for fl, ff in _SI.items():
    mod = [f"si_scalar_majorana_{fl}"]
    _reg(f"blinov_lab_{fl}", "Laboratory", "Blinov:2019gcj", mod, f"blinov_1905.02727_fig1_{fl}_lab.txt")
    _reg(f"brdar_zinv_{fl}", r"$Z$ invisible width", "Brdar:2020nbj", mod, f"brdar_2003.05339_fig4_{ff}_zinv.txt",
         verify="3 sigma")
    _reg(f"brdar_taudecay_{fl}", r"$\tau$ decays", "Brdar:2020nbj", mod, f"brdar_2003.05339_fig4_{ff}_taudecay.txt",
         verify="3 sigma; Brdar's meson curves dropped (swapped ee/mumu vs Blinov and the white paper)")
    _reg(f"blinov_bbn_{fl}", "BBN", "Blinov:2019gcj", mod, "blinov_1905.02727_table2_bbn_lcdm_real.txt",
         kind="vertical", region="left",
         verify="m_phi > 2.3 MeV (real scalar, Lambda-CDM + N_eff + sum m_nu baryon density; Table II); 1.3 MeV for "
                "the SInu fit's baryon density (fig1_bbn_sinu_real); his choice 2026-11-22: 2.3 MeV, standard cosmology")
_reg("wp_phibb_ee", r"$0\nu\beta\beta\phi$", "Berryman:2022hds", ["si_scalar_majorana_e"],
     "wp_2203.01955_fig9_phibb_ee.txt", verify="original: arXiv:1808.08158")
_reg("wp_hese7p5_tautau", "IceCube HESE 7.5 yr", "Esteban:2021tub", ["si_scalar_majorana_tau"],
     "wp_2203.01955_fig10_tautau_icecube_hese7p5yr.txt")
for curve, label, tk, region in (("sn1987a_prop_shalgar", "SN 1987A (propagation)", "Shalgar:2019rqe", "above"),
                                 ("sn1987a_core_shalgar", "SN 1987A (core)", "Shalgar:2019rqe", "above"),
                                 ("sn1987a_core_kolbturner", "SN 1987A (core, Kolb & Turner)", "Kolb:1987qy", "inside"),
                                 ("cmb", "CMB", "Archidiacono:2013dua", "above"), ("txs0506", "TXS 0506+056", "Kelly:2018tyg", "above"),
                                 ("icecube_hese6yr_dip1", "IceCube HESE 6 yr", "Bustamante:2020mep", "above"),
                                 ("icecube_hese6yr_dip2", "IceCube HESE 6 yr", "Bustamante:2020mep", "above")):
    _reg(f"wp_{curve}", label, tk, ["si_scalar_majorana_universal"], f"wp_2203.01955_fig9_{curve}.txt",
         region=region, verify="flavor-universal; original source in the file header" + ("" if tk else
                                                                                          "; texkey to add"))

# Secret interactions, bounds checked paper by paper on 2026-12-07 (docs/dev/MISSED_BOUNDS_2026-12-07.md, section 5).
# Each file is in our coupling G (the conversion is in its header); "inside" = a closed region, excluded inside.
_SI_ALL = [f"si_{m}_{n}_{f}" for m in ("scalar", "vector") for n in ("majorana", "dirac") for f in _SI]
_reg("he_uhe_estes", "UHE + IceCube starting events", "He:2025bex", ["si_scalar_majorana_tau"],
     "he_2504.20163_fig2_tautau_uhe_estes.txt", verify="95% Bayesian, Sum m_nu = 0.1 eV")
_reg("franklin_point_sources", "IceCube point sources", "Franklin:2024amy", ["si_scalar_majorana_tau"],
     "franklin_2404.02202_tautau_pointsources_combined.txt", verify="2 sigma")
_reg("fiorillo_sn1987a", "SN 1987A (no high-energy events)", "Fiorillo:2022cdq", ["si_scalar_majorana_universal"],
     "fiorillo_2209.11773_fig1_universal_highE.txt", region="inside", verify="weaker of their two SN models")
_reg("akita_sn1987a", "SN 1987A (no high-energy events)", "Akita:2023iwq",
     ["si_scalar_majorana_e", "si_scalar_majorana_mu", "si_scalar_majorana_tau"],
     {"si_scalar_majorana_e": "akita_2312.13627_fig5_ee.txt", "si_scalar_majorana_mu": "akita_2312.13627_fig5_xx.txt",
      "si_scalar_majorana_tau": "akita_2312.13627_fig5_xx.txt"}, region="inside",
     verify="95%; upper edge below 2 MeV hidden in the source, drawn along g m = const (file header)")
_reg("lixu_planck_neff", "Planck ($N_{\\rm eff}$)", "Li:2023puz", ["si_scalar_majorana_universal"],
     "lixu_2307.13967_fig4_scalar_planck.txt", region="inside", verify="2 sigma; their scalar coupling is G/2")
_reg("lixu_planck_neff_v", "Planck ($N_{\\rm eff}$)", "Li:2023puz", ["si_vector_majorana_universal", "si_vector_dirac_universal"],
     "lixu_2307.13967_fig4_vector_planck.txt", region="inside", verify="2 sigma")
_reg("sandner_planck", "Planck (eV-scale bosons)", "Sandner:2023ptm",
     [f"si_{m}_{n}_universal" for m in ("scalar", "vector") for n in ("majorana", "dirac")],
     {f"si_{m}_{n}_universal": f"sandner_2305.01692_fig1_{m}_{n}_planck.txt" for m in ("scalar", "vector")
      for n in ("majorana", "dirac")}, region="inside", verify="3 sigma; coupling factors per model in the file headers")
_reg("venzor_planck", "Planck (light scalar)", "Venzor:2022hql", ["si_scalar_majorana_universal"],
     "venzor_2202.09310_majorana_universal.txt", region="inside",
     verify="95%; g_eff = 0.30 G for Majorana neutrinos (Forastieri:2019cuf)")
_reg("luo_planck_dirac", "Planck (right-handed neutrinos)", "Luo:2020fdt",
     [f"si_scalar_dirac_{f}" for f in _SI], "luo_2011.13059_fig6_dirac_planck_annihilation.txt",
     verify="from 100 MeV (their axis) up; below, text only (his choice 2026-12-07)")
# Z -> nu nubar V (Laha:2013xua, Sec. II.1): g < 0.03 (one-sided 90%) for V coupled to the neutrinos, "almost independent
# of the mass of the V-boson" (only a weak logarithmic dependence on m_V); they show 0.05-5 MeV. We draw it at every mass
# up to 100 MeV (his request 2026-12-08): below 0.05 MeV the logarithm grows, so 0.03 is conservative there; at 100 MeV
# log(m_Z/m_V) is 0.7 of its value at 5 MeV. For V coupled to one flavor the rate comes from one of the three flavors,
# so we draw g < 0.03 sqrt(3) (our rescaling, conservative if their 0.03 already refers to one flavor).
SI_ZINV_BAND_EV = (1e-31, 1e8)
BOUNDS["laha_zinv_si"] = dict(label="$Z$ invisible width", texkey="Laha:2013xua", models=["si_vector_majorana_universal",
                              "si_vector_dirac_universal"], file=None, kind="value_band", value=0.03, band=SI_ZINV_BAND_EV,
                              draw=True, region="above", verify="one-sided 90%; drawn up to 100 MeV (weak log m_V dependence)")
BOUNDS["laha_zinv_si_one"] = dict(label="$Z$ invisible width", texkey="Laha:2013xua",
                                  models=[f"si_vector_{n}_{f}" for n in ("majorana", "dirac") for f in ("e", "mu", "tau")],
                                  file=None, kind="value_band", value=0.03 * 3 ** 0.5, band=SI_ZINV_BAND_EV, draw=True,
                                  region="above", verify="one-sided 90%; one flavor: our sqrt(3) rescaling of their value")
# BBN (+ Planck) mass bounds on a mediator in equilibrium with the neutrinos before T ~ 2 MeV, drawn above 10x our
# equilibrium coupling (zd_equilibrium_coupling): vectors (Sabti:2019mhn, 8.3 MeV); scalars with Majorana neutrinos are
# the blinov_bbn_* entries (2.3 MeV, his choice 2026-11-22; drawn this way since 2026-12-07); Dirac scalars: text only.
BOUNDS["sabti_bbn_planck_v"] = dict(label="BBN + Planck", texkey="Sabti:2019mhn",
                                    models=[m for m in _SI_ALL if m.startswith("si_vector")], file=None,
                                    kind="equilibrium_block", m_max_eV=SABTI_VECTOR_MEV * 1e6, draw=True, region="above",
                                    verify="95.4%; standard cosmology")


def equilibrium_block(m_max_eV, log10_M):
    """Lower edge log10(G) of a BBN block at the masses log10_M (NaN above m_max_eV): 10x our equilibrium coupling."""
    log10_M = np.asarray(log10_M, dtype=float)
    edge = np.log10(zd_equilibrium_coupling(10.0 ** log10_M))
    return np.where(log10_M <= np.log10(m_max_eV), edge, np.nan)
