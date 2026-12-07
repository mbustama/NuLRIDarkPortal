# Previous limits we may have missed, 2026-12-07

His request: "look deeply for previous limits that we might have missed for secret interactions, Le-Lalpha, and dark
portal". Three web agents (INSPIRE API, arXiv abstracts and HTML text; his OK), one per family, then my checks.
Verification marks: [ME] checked by me today (our own files/figures, or the abstract on INSPIRE); [AG-txt] the agent
read it in the paper's text; [AG-abs] abstract only; [fig] number only in a figure, not read. Nothing in main.tex,
the figures or Table H.1 changed.

## 1. Gaps in our figures (our limits unchanged; existing bounds missing)

### L_e - L_alpha (Fig. 12): no existing bound drawn from ~0.1 eV to ~2 MeV [ME]
Our drawn curves stop at 0.087-0.099 eV (coloma_osc_v5, coloma_fifthforce) and restart at ~2 MeV (Bauer, DarkCast)
(analysis/existing_bounds.py ranges). Our limits there are g' ~ 1e-3-1e-2. Missing, all far stronger:
- Li & Xu 2023, Li:2023vpv (2304.12907): stellar cooling for L_e - L_mu(tau) explicitly [ME abs]; Sun g' < 3.9e-11,
  flat below ~10 keV [AG-txt]; red giants / horizontal branch stronger [fig].
- Coloma et al. 2022, Coloma:2022umy (2204.03011): Borexino Phase II nu-e scattering, explicit L_e - L_mu, L_e - L_tau
  panels, 90% [fig].
- Demirci & Mustamin 2026, Demirci:2026nju (2603.19467): LZ solar-nu electron recoils, g' < 1.66e-7 (L_e - L_mu),
  1.61e-7 (L_e - L_tau) for M < 1 keV, 90% [AG-txt].
- Ghosh et al. 2024, Ghosh:2024cxi (2404.10077): Planck N_eff, M < 5-20 MeV for 1e-9 < g' < 1e-3, 95% [AG-txt].
- Coffey et al. 2020, Coffey:2020oir (2003.02273): BBN/CMB/FIRAS energy injection, explicit L_e - L_mu,tau, MeV-GeV,
  tiny couplings (g' < ~3e-13) [AG-txt; fig].

### Dark portal (Fig. 14): only the CMB lifetime line drawn
- Thermalized vector in standard cosmology: Sabti et al. 2020, Sabti:2019mhn (1910.01649): neutrinophilic species
  m > 3.7 MeV BBN+CMB 2 sigma [ME abs]; vector 3.1 / 10.1 / 8.3 MeV (BBN / Planck / both) [AG-txt, Table 2].
  Huang, Ohlsson, Zhou 2018, Huang:2017egl (1712.04792): BBN, vector g_V < 6e-10 at 1 MeV, < 8e-6 below 100 eV,
  95% [ME abs]. Li & Xu 2023, Li:2023puz (2307.13967): Planck N_eff, scalar and vector, eV-100 MeV [ME abs].
  These exclude g_D|U|^2 ~ 1e-3 for ~0.1 eV-8 MeV if Z_D thermalizes (agent's reading; thermalization not checked).
- Light-mediator CMB: Sandner, Escudero, Witte 2023, Sandner:2023ptm (2305.01692), vector and scalar, lambda ~ 1e-13 at
  ~1 eV, 3 sigma [AG-abs; fig].
- Laboratory: Bakhti & Farzan 2017, Bakhti:2017jhm (1702.04187), a mixing model: g_D|U_e4|^2 < 0.0067 (M/30 MeV),
  NA62, 90%, 5-30 MeV, heavy nu_4 [AG-txt]. Kelly et al. 2020, Kelly:2020pcy (2005.03681): h -> invisible leading for
  M > 5 MeV [AG-txt; fig]. Laha, Dasgupta, Beacom 2014, Laha:2013xua: Z -> nu nu V, g < 0.03 for a purely
  neutrinophilic vector, 0.05-5 MeV, 90% [AG-txt].
- SN1987A propagation: Kolb & Turner 1987, Kolb:1987qy: massless vector g < 1e-3, g/M < 12 MeV^-1 [AG-abs];
  Berbig, Jana, Trautner 2020, Berbig:2020wve: mixing model g_eff < 5e-4 for M < 60 eV [AG-txt].
- Ceiling for heavy nu_4: Blennow et al. 2023, Blennow:2023mqx: |U|^2 bounds -> g_D|U|^2 < ~1e-2 (e), 1e-3 (mu),
  6e-3 (tau) with g_D < sqrt(4 pi) (agent's arithmetic).

### Secret interactions (Fig. 15): vectors have no existing bound drawn; scalars miss cosmology
- Same cosmology as above (Sabti: real scalar 1.2 / 5.6 / 3.7 MeV, vector 8.3 MeV; Huang: vector; Li:2023puz;
  Luo, Rodejohann, Xu 2020-21, Luo:2020fdt, Dirac scalar N_eff; Sandner 2023, Venzor 2022 g_eff < 1.94e-7 for
  m < 1e-3 eV, Noriega 2025 g < 1.08e-13 at 1 eV) [AG-txt/abs].
- Laboratory: Laha 2014 (vector, g < 0.03); EXO-200 2021, Kharusi:2021jez: Majoron |g_ee| < (0.4-0.9)e-5, 90%
  [AG-abs], supersedes the 0nubb input for ee; Foroughi-Abari et al. 2025-26: leading nu_tau bound 20 MeV-1 GeV [fig].
- High-energy neutrinos: He et al. 2025, He:2025bex (KM3-230213A + IceCube EHE + Auger): g_tautau ~ 1e-2 at 100 MeV
  [AG-txt]; Franklin et al. 2024, Franklin:2024amy (IceCube point sources): g ~ 1e-2 near MeV, 2 sigma, beats the
  diffuse analysis below 1 MeV [AG-abs/txt; fig]; Hyde 2023, Hyde:2023eph (NGC 1068), 99%, "comparable" to Esteban
  [fig]. Our nu_tau scalar limit at 1 keV-0.7 MeV is ~10^-1.75 = 0.018 [ME] -- Franklin and Hyde NOT YET COMPARED.
- SN1987A: Fiorillo, Raffelt, Vitagliano 2023, Fiorillo:2022cdq: g < 1e-9 MeV/m (low-coupling band), 95% [AG-abs];
  Akita et al. 2024, Akita:2023iwq: per flavor [fig].

## 2. The CMB neutrino-lifetime bound we draw is superseded [ME abs]
We use Escudero & Fairbairn 2019 (tau > 1.3e9 s (m_i/0.05 eV)^3, App. H). Barenboim et al. 2021, Barenboim:2020vrr
(2011.01502): tau_0 > (4e5 -> 4e6) s (m/50 meV)^5 (exponential damping at rate (m/E)^5, not ^3). Chen et al. 2022,
Chen:2022idm (2203.09075): with the daughter mass, tau_0 > (6-10)e5 s (one channel, atmospheric gap), > 400-500 s
(solar gap), > (2-6)e7 s (two channels). Our dotted line is therefore too strong by a factor ~20-3000 in lifetime,
~0.6-1.7 decades in coupling (my estimate, not computed). It is the bound that the abstract (l. 96), Sec. I (l. 158),
V.3 (l. 929), the Summary (l. 1044, 1049), V.4 (l. 963) and the captions of Figs. 12 and 14 say beats or exceeds ours.

## 3. The nu_tau scalar window (abstract l. 97, Sec. I l. 159-160, V.5 l. 989, Summary l. 1045-1047)
- Still above every LABORATORY bound found (new lab bounds on nu_tau are weaker or above 20 MeV).
- BBN + Planck (Sabti 2020) exclude a thermalized real scalar below 3.7 MeV (Planck alone 5.6 MeV), not 2.3 MeV
  (Blinov's BBN, the one we cite); N_eff (Li:2023puz) and light-mediator CMB bounds cover lighter masses at our
  couplings, in a standard cosmology. Caveat: Barenboim, Drewes, Oldengott 2026 (2609.13821): single-flavor cosmology
  bounds weaker by sqrt(6) [AG-abs].
- Two IceCube point-source analyses (Franklin 2024, Hyde 2023) reach g ~ 1e-2 near MeV: compare with ours (~0.018).

## 4. Smaller items
- MICROSCOPE 2022 (MICROSCOPE:2022doy) + Fayet 2025 recast: g' < 1.3e-25, 95%, M < 1e-14 eV; supersedes the
  equivalence-principle line we take from Coloma:2020gfv; still weaker than the oscillation bounds there [AG-txt].
- M87* and quasar superradiance windows (Davoudiasl:2019nlo, Unal:2020jiy) add to Baryakhtar 2017 [AG-abs].
- Bandyopadhyay et al. 2007, Galactic electrons: weaker than Dror 2020 at M < 1e-27 eV [ME vs our curves].
- Table H.1 row "SN 1987A, propagation and core [Shalgar:2019rqe, Kolb:1987qy]": Kolb & Turner is a propagation bound
  [AG-abs]; our "core" curve is keyed to Shalgar:2019rqe in analysis/existing_bounds.py -- source of the core curve to
  check.
- Caveats worth citing: relic-neutrino screening of long-range forces (Chauhan & Xu 2024, Chauhan:2024qew; Dolgov &
  Raffelt 1995); Fiorillo et al. 2023 on SN-core self-interactions.

## 5. Secret interactions: verdicts after reading each paper (2026-12-07, late afternoon) [ME, papers in biblio/]
Our scalar: -kappa phi G nubar nu (kappa = 1/2 Majorana, 1 Dirac); vector: -V G nubar gamma P_L nu. "Same" = their coupling equals our G.
- He et al. 2025 (2504.20163), UHE + ESTES, G_tautau Majorana, same, 95% Bayesian, Sum m = 0.1 eV: APPLIES. Their copy of
  Esteban:2021tub matches ours to 0.01-0.04 dex. Stronger than our nu_tau scalar from 1 to ~8 MeV except at our dips ->
  Sec. I l.159 / V.5 l.989 "stronger ... from 1 keV to 4 MeV" holds vs all non-cosmological bounds only 1 keV-1 MeV.
- Franklin et al. 2024 (2404.02202), point sources, G_tautau, same, 2 sigma: APPLIES; weaker than ours.
- Hyde 2023 (2307.02361), NGC 1068, g_Hyde = G/2, 99%: APPLIES; weaker than ours; raster figure, not drawn.
- Laha et al. 2014 (1304.3460), Z -> nu nubar V, same vector coupling, 90%, 0.05-5 MeV: APPLIES to vectors (Majorana and Dirac).
  Its g < 0.03 reproduces the Z-width margin (1.28 x 2.3 MeV) only with all three flavors coupled (our rate check:
  Gamma/Gamma_0 ~ (g^2/8pi^2)[ln^2(M_Z^2/m^2) - 3 ln], which also reproduces their m_V dependence); one flavor ~0.05.
  Drawn on the all-flavor vector panels only. (Dark-portal entry laha_zinv value 0.03 -> one flavor ~0.05; off-plot anyway.)
- BBN blocks (his choice): scalar Majorana M < 2.3 MeV (Blinov), vectors M < 8.3 MeV (Sabti 1910.01649 BBN+Planck), above 10x our
  equilibrium coupling. Huang 2018 (1712.04792): Delta N_eff < 1 (obsolete); its thresholds (2.2e-10 (MeV/m), 4.6e-6) lie
  4-5x below our estimate -> our edge is conservative. Not drawn.
- Fiorillo et al. 2023 (2209.11773), SN 1987A no high-E events, all flavors, same, 100 eV-100 MeV: APPLIES (scalar Majorana,
  all flavors). Band from g m = 8.7e-10 MeV (cold model, weaker) to the decay-in-core line 1.3e-7 MeV; raster (shadings), read
  from a 400-dpi render, frame 1e-2..500 MeV.
- Akita et al. 2024 (2312.13627), SN 1987A per flavor (g_ee, g_xx), same (Gamma = g^2 m/(16 pi) total), 95%: APPLIES (scalar
  Majorana, one flavor). Raster with overlapping lines; lower edges readable, upper edges not yet -> careful pass pending.
- Li & Xu 2023 (2307.13967), Planck 2018 N_eff 2 sigma, all flavors (sum over alpha), vector same, scalar g_phi = G/2:
  APPLIES (vectors; scalar Majorana). Region clipped at their frame top 1e-7.
- Sandner et al. 2023 (2305.01692), Planck 3 sigma, eV-scale bosons, mass basis, universal (N_int = 3): APPLIES to all-flavor
  panels. Scalar (pseudoscalar, a = 1 Majorana: G = lambda; a = sqrt2 Dirac: G = lambda/sqrt2); vector G = (sqrt3/2) a lambda.
  Frame 1e-3..1e7 eV x 1e-15..1e-3. All-flavor scalar = solid boundary down to the dashed N_int = 3 line.
- Venzor et al. 2022 (2202.09310), Planck 2018 95%, light scalar (m < 1e-3 eV): g_eff < 1.94e-7. Forastieri et al. 2019
  (1904.07810): for Majorana, L = (1/2) g phi nubar i gamma5 nu (our convention), g_eff = xi^(1/4) g = 0.30 g, universal
  diagonal coupling -> G < 6.4e-7: APPLIES to the all-flavor Majorana scalar panel (one flavor: "order of magnitude" only).
- Luo et al. 2020 Part II (2011.13059): g nu_L-bar ... nu_R phi = our Dirac G; Planck 2018, nu_L nubar_L -> nu_R nubar_R,
  g < 1.0e-4 (100 MeV) to 3.4e-4 (1 GeV): APPLIES (Dirac scalar), only from 100 MeV up. Part I (2005.01629): heavy mediators
  (~300 TeV) only: does NOT apply.
- EXO-200 2021 (2109.01327): massless Majoron |<g_ee>| < (0.4-0.9)e-5, 90%; ~2x below the stored phi-beta-beta line; nu_e
  scalar panel already covered at every mass -> table only.
- Noriega et al. 2025 (2506.07994): resonant, g < 1.08e-13 (1 eV), 7.3e-12 (10 eV), prior g < 1e-6: below our scalar axis -> table only.
- Foroughi-Abari et al. 2025 (2510.15023): nu_tau NSI bound depends on the mass of a heavy scalar triplet (UV completion,
  100 GeV / 1 TeV): does NOT apply to our simplified model.
