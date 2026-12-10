# Existing bounds (gray curves on the limit figures)

Read by `analysis/existing_bounds.py`, which also records what is still to be verified for each. Columns:
log10(M / eV), log10(coupling), excluded above, unless noted. Copied on 2026-11-07 from Mauricio's earlier projects:

| File | Source | Copied from |
|---|---|---|
| `coloma_2009.14220_emu.txt` | Coloma, Gonzalez-Garcia & Maltoni, arXiv:2009.14220, global oscillation fit, L_e - L_mu | `LRF-LBL2/plots/Script/fig-1-9/created-data-set.txt` (drawn in JHEP 09 (2024) 055, Fig. 1) |
| `dror_2004.04750_fig4_dirac_{emu,etau}.txt` | Dror, arXiv:2004.04750, Fig. 4, Dirac neutrinos | `LRF-LBL2/.../other-data/arXiv-2004-04750-fig4-dirac-*.txt` |
| `poddar_2002.02935_precession.txt` | Kumar Poddar, Mohanty & Jana, arXiv:2002.02935, planetary precession | `LRF-LBL2/.../other-data/arXiv-2002-02935.txt` |
| `poddar_1908.09732_binaries.txt` | arXiv:1908.09732, compact binaries | `LRF-LBL2/.../other-data/arXiv-1908-09732.txt` |
| `agarwalla_2305.03675_{emu,etau}.txt` | Agarwalla, Bustamante, Das & Narang, arXiv:2305.03675, 95% C.L. | `LRF-LBL2/.../Fig_1_published_data_LRI_Astro/contour_95per2020_*_NMO.txt` |
| `adelberger_0712.0607_torsion_raw.txt` | Torsion balance, arXiv:0712.0607 Fig. 3: range [m], alpha [units of G_N m_u^2] | typed into `LRF-LBL2/.../money-plot.py` |
| `dror_2004.04750_fig4_majorana_{emu,etau}_{unitarity,mesons,0vbb,bbn_sn,nudecay_lab,nudecay_cmb}.txt` | Dror, arXiv:2004.04750v2, Fig. 4 left (Majorana): unitarity, meson decays, 0nu2beta X, BBN/SN, nu decays (solar; CMB dashed); g_X = our g'; C.L. not stated | digitized 2026-11-08 |
| `dror_2004.04750_fig4_majorana_{emu,etau}_prev_{nuosc,fifthforce_ep}.txt` | Dror Fig. 4, gray: "nu osc" (arXiv:1808.02042) and "fifth force+EP" (arXiv:1803.00591); same path in both panels | digitized 2026-11-08 |
| `coloma_2009.14220v5_fig2_{emu,etau}_{osc,fifthforce,eqprinc}.txt` | Coloma et al., arXiv:2009.14220v5, Fig. 2: oscillations at 2 sigma (Delta chi^2 > 4); 5th force and EP as recast by the authors | digitized 2026-11-08 |
| `garg_2601.01220_fig1.txt` | Garg, Krishnamoorthi, Kumar & Agarwalla, arXiv:2601.01220, Fig. 1: IceCube DeepCore, 90% C.L.; its L_e - L_mu and L_e - L_tau curves coincide within the line width, one trace serves both; their g' = our g' (their Eq. (1): V = g'^2 N_e / (4 pi r)) | traced 2026-12-01 from the figure's raster image by `tools/deepcore_bounds.py` |
| `cardenas_2611.14642_{emu,etau}.txt` | Cardenas & Bustamante, arXiv:2611.14642: IceCube DeepCore, potential along each path through the Earth, observed 90% C.L., 1e-15 to 1e-9 eV | copied 2026-12-01 from `NuLRIEarth/public_repo/data/limits.json` by `tools/deepcore_bounds.py` |
| `bauer_1803.05466_fig{14,15}_{emu,etau}_{whitedwarfs,superk}.txt` | Bauer, Foldenauer & Jaeckel, arXiv:1803.05466v3, Figs. 14-15: white-dwarf cooling (lower edge), Super-K matter effects; plotted only above 2 MeV | digitized 2026-11-08 |
| `blinov_1905.02727_fig1_{universal,e,mu,tau}_lab.txt` | Blinov, Kelly, Krnjaic & McDermott, arXiv:1905.02727v2, Fig. 1: lab bounds on a scalar, Majorana | digitized 2026-11-08 |
| `blinov_1905.02727_fig1_bbn_{sinu,minu}_{real,complex}.txt`, `..._bbn_dirac_rhn.txt` | Blinov Fig. 1: BBN lower mass limits (95%, vertical lines, excluded left); Dirac right-handed-neutrino line | digitized 2026-11-08 |
| `brdar_2003.05339_fig4_{ee,mumu,tautau,universal}_{zinv,taudecay}.txt` | Brdar, Lindner, Vogl & Xu, arXiv:2003.05339v2, Fig. 4: Z invisible width and tau decays, 3 sigma, scalar | digitized 2026-11-08 |
| `wp_2203.01955_fig9_*.txt` | Neutrino self-interaction white paper, arXiv:2203.01955v1, Fig. 9: SN 1987A, CMB, BBN, phi-beta-beta, lab, stellar cooling, TXS, HESE; original source in each header | digitized 2026-11-08 |
| `wp_2203.01955_fig10_tautau_icecube_hese7p5yr.txt` | White paper Fig. 10 = Esteban et al., arXiv:2107.13568: IceCube HESE 7.5 yr, nu_tau-only scalar | digitized 2026-11-08 |
| `lixu_2304.12907_fig4_le_{solar,hb,rg}.txt` | Li & Xu, arXiv:2304.12907 (JCAP 09 (2023) 009), Fig. 4, Le - Lmu(tau) panel: solar (< 10% L_sun), horizontal-branch and red-giant (core < 10 erg/g/s) cooling; the weaker edge of each band; one curve for both models | digitized 2026-12-07 (biblio/li_xu_2023/2304.12907.pdf) |
| `coloma_2204.03011_fig5_{emu,etau}_borexino.txt` | Coloma et al., arXiv:2204.03011 (JHEP 07 (2022) 138), Fig. 5: Borexino Phase-II spectral bound on Le - Lmu and Le - Ltau, 90% C.L. (Delta chi^2 = 2.71), 10 keV - 80 MeV | digitized 2026-12-07 (biblio/coloma_2022/2204.03011.pdf) |

Paths are under `/home/mbustamante/Research/`. Black-hole superradiance (arXiv:1704.05081, Fig. 5) is three mass
ranges, kept in `analysis/existing_bounds.py`.

Rows marked "digitized 2026-11-08" come from the vector paths of the arXiv PDFs (PyMuPDF), with the axes calibrated on
the drawn ticks. Each file's header gives the curve, the C.L., the coupling convention as the source writes it, the
excluded side (exceptions: vertical BBN lines, closed or open contours), and the method.

Secret-interaction bounds added 2026-12-07 (checked paper by paper: docs/dev/MISSED_BOUNDS_2026-12-07.md, section 5).
These files are already in our coupling G (log10(M/eV), log10 G); each header gives the conversion. "Region" files are
closed polygons, excluded inside.

| File | Source | Panels | C.L. |
|---|---|---|---|
| `he_2504.20163_fig2_tautau_uhe_estes.txt` | He et al., UHE + IceCube starting events | scalar, Majorana, nu_tau | 95% |
| `franklin_2404.02202_tautau_pointsources_combined.txt` | Franklin et al., IceCube point sources | scalar, Majorana, nu_tau | 2 sigma |
| `fiorillo_2209.11773_fig1_universal_highE.txt` | Fiorillo et al., SN 1987A, region (from a render) | scalar, Majorana, all flavors | -- |
| `akita_2312.13627_fig5_{ee,xx}.txt` | Akita et al., SN 1987A, region (raster) | scalar, Majorana, one flavor | 95% |
| `lixu_2307.13967_fig4_{scalar,vector}_planck.txt` | Li & Xu, Planck N_eff, region | all flavors (scalar: Majorana) | 2 sigma |
| `sandner_2305.01692_fig1_{scalar,vector}_{majorana,dirac}_planck.txt` | Sandner et al., Planck, region | all flavors | 3 sigma |
| `venzor_2202.09310_majorana_universal.txt` | Venzor et al. (with Forastieri et al.'s g_eff), region | scalar, Majorana, all flavors | 95% |
| `luo_2011.13059_fig6_dirac_planck_annihilation.txt` | Luo et al. (Part II), Planck, 100 MeV-1 GeV | scalar, Dirac | -- |

Not files (in `analysis/existing_bounds.py`): Laha et al.'s Z invisible width (`laha_zinv_si`, 0.03 over 0.05-5 MeV,
all-flavor vectors) and the BBN blocks (`blinov_bbn_*` for Majorana scalars, 2.3 MeV; `sabti_bbn_planck_v` for vectors,
8.3 MeV), drawn above 10 times our equilibrium coupling (`equilibrium_block`).
