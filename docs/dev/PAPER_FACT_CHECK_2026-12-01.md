# Fact check of paper/main.tex, 2026-12-01

His request (2026-12-01): "Yes, full check" -- every fact, number, table and figure of the current text, before his
manual edits. Text: paper/main.tex at ae553d3 (31 pages).

Method. Each claim is checked against its source: our output files (limits_20261127 export, with the dark-portal
extension campaign_final_ext of 2026-12-01), the code that the claim describes, the figures, or the cited paper.
Where the decision log (paper/paper_planning.md) records a verification, the entry is cited, and the claim is
re-checked here if its source data changed after that date (changes after 2026-11-28: the dark-portal extension below
g_D = 1e-8, the thin-band filter fix, the DeepCore bounds, all 2026-12-01).

Fixes applied 2026-12-01 late evening (his "Yes, apply them"): the three FIX rows below. Verdicts: OK (verified, source given); FIX (wrong or stale; proposed fix); NOTE (true, but imprecise or worth his
look); UNVERIFIED (source not read today; reason).

## Abstract and Sec. I

| Line | Claim | Source | Verdict |
|---|---|---|---|
| 94, 150, 887 | earlier estimate misplaces limits by up to 11.5 orders, both directions | log 2026-11-28 (l. 1675): 11.53 on limits_20261127; L_e - L_alpha planes unchanged since | OK |
| 95, 154, 761-763, 844, 889 | limits beat every bound but the CMB one below 1e-24 eV (L_e - L_mu), 1e-22 eV (L_e - L_tau); DeepCore strongest 1e-23 to 1e-18 eV | recomputed 2026-12-01 with the DeepCore curves (log, "DEEPCORE BOUNDS IN FIG. 11") | OK |
| 96, 155, 890 | scalar on nu_tau beats lab bounds from 1 keV to 4 MeV | recomputed today (figure's field, si_scalar_majorana_tau_fx): ours below the gray from 10^3.0 to 10^6.625 eV (4.2 MeV); 0.02-0.04 decade above it at 5.6-7.5 MeV | OK. NOTE: the lab curve (blinov_lab_tau) starts at 1 keV, so "from 1 keV" is the curve's edge, not ours; and only the Majorana scalar has bounds drawn (the abstract says "a scalar coupled to nu_tau") |
| 155 | ...and than Esteban:2021tub below about 10 MeV | limits.json columns today: ours lower up to 7.5 MeV, higher by 0.05 at 10 MeV, 0.12-0.21 above (lower by 0.05 at 24 MeV); figure's field: ours 0.02-0.04 above from 5.6 MeV (grid step 0.125) | OK (borderline: "about 5 to 10 MeV" by the figure's reading) |
| 97, 157, 812, 900 | future telescopes: factors of about 2 to 60; median gain 0.4 to 1.75 orders | forecast_gains.py on limits_20261127 + campaign_final_ext (scratchpad gains/): dark portal nu_tau median 1.83 decades (was 0.85 before the extension), dp_e 1.02, dp_mu 0.56; all others unchanged; range 0.38-1.83, factor 2.4-67 | FIX: "2 to 70", "0.4 to 1.8" |

## Sec. II

| Line | Claim | Source | Verdict |
|---|---|---|---|
| 222 | Z mixing: from 1e-9 eV to 10 keV the largest allowed lies >= ~4 orders below the smallest disfavored | log 2026-11-29 11:30 (potential planes, campaign_ml): gap 4.5 (1e4 eV) to 17 orders (1e-9 eV); those planes are not touched by the 12-01 extension | OK |
| 223 | at the MeV resonances, up to a factor ~1.5 either way; at one mass, new exclusion | log 2026-11-29 11:05 (job 963588) | OK |
| 238 | 16 models | 2 mediators x 2 neutrino kinds x 4 textures | OK |
| 247-248 | resonance inside IceCube's range from ~keV to tens of MeV; at 10 MeV: 1.0 and 5.8 PeV | E = M^2/(2 m_r): m_3 = 0.050 eV -> 1.0 PeV, m_2 = 0.0086 eV -> 5.8 PeV | OK |
| 256 | CMB bound: g/M above ~1e-9 eV^-1 (1e-8.5 for dp nu_e), open below a few hundredths of an eV | cmb_lifetime.json: le_lmu -9.06, le_ltau -9.08, dp_e -8.51, dp_mu -9.03, dp_tau -9.04 (medians); open up to 10^-1.5 eV | OK |
| 272 | unitarity: g' > 10^1.76 M/eV for L_e - L_mu, lightest mass ~0 | log l. 104 (exclusion.not_allowed_boundary, m_lightest 1e-6 eV) | OK |
| 147, 173 | only L_e - L_alpha couples to ordinary matter | true with the Z mixing set to zero (l. 224 says so) | NOTE: Sec. I states it without the condition |

## Sec. III

| Line | Claim | Source | Verdict |
|---|---|---|---|
| 307 | L_e - L_mu, NO: nu_1,2,3 -> nu_mu, nu_tau, nu_e; nubar_1,3 -> nubar_e, nubar_mu | eigenvalues of S_mu = diag(1,-1,0) with V > 0, ordered by continuity from m_1 < m_2 < m_3 (antineutrinos: -V) | OK |
| 317 | sources to z = 4; SFR (1+z)^3.4 to z = 1, (1+z)^-0.3 beyond | Yuksel:2008cu; "z to 6 REMOVED" (memory, 2026-11-20) | OK (code not re-read today) |
| 406 | n_hel ~ 56 cm^-3; T_nu,0 = 1.68e-4 eV | standard (112/2 per state and helicity; 1.945 K) | OK |
| 427 | the three examples lie inside today's disfavored region | limits.json today, fitted: L_e - L_mu 1e-20 eV excluded from 10^-21.81 (example -21); dp nu_tau 1e-3 eV from 10^-6.80 (example -6.25); SI scalar nu_tau 10 MeV from 10^-0.78 (example -0.74) | OK (SI by 0.04 decade) |
| 450 | Fig. 5 caption: decays within c/H0 except dp nu_2 above ~1.5 PeV; SI collisions within it above ~60 TeV | log 2026-11-28 20:00 (mean_free_paths.npz, si_mean_free_path_fig7.npz) | OK |
| 461 | relic column across the Milky Way ~1e-5 of the cosmic one | ~30 kpc / (c/H0 = 4.4 Gpc) = 7e-6 | OK |
| 473 | SM CC potential changes a mass state's flavor share by <= 3.3e-3 at 1 TeV | SIMPLIFICATIONS item (l. 34) | OK |
| 475 | Glashow and nu_tau regeneration: <= 3e-4 and 10% of astrophysical starting events | log l. 971 (SIMPLIFICATIONS item 1, HESE MC) | NOTE: traced to HESE simulation; the flavor data are MESE |
| 487-489, 505 | ratio > 1 about 10 kpc from the Sun (g' = 1e-21), within ~2000 AU (1e-24); detector potential 11-19 orders above the Universe's and Milky Way's; Galaxy model from 30 kpc, 160-240x cosmic density | log 2026-11-28 23:00 and 23:30 (potential_figure.npz: crossings 1374 / 1812 AU) | OK |
| 498 | nu_tau share doubles near the Sun (g' = 1e-24, 500 TeV) | log 2026-11-28 23:00: 0.241 -> 0.504 | OK |
| 502-504, 515 | Fig. 8: nearly all nu_mu removed at 10 TeV, > half below ~200 TeV, < a fifth above 1 PeV; Sun raises nu_tau above ~70 TeV; later stages <= ~0.1% | log 2026-11-28 22:15 (stops_spectra_figure.npz) | OK |
| 387-396 | Table I, cell by cell | written from the solver 2026-11-08, amended 11-23 and 11-28; spot checks today: sub-keV regime switch (SI_COSMOLOGY_MIN_M_EV = 1e3), hard scatterings below 1 keV at the largest |eigenvalue| of G >= 1e-4 (SI_HARD_MIN_G), potential kept above 1 keV only where not negligible (_cosmology_mode) | OK for those cells; the rest UNVERIFIED today |
| 446 | Fig. 4: SI incident energy 10 PeV | analysis/secondary_spectra.py: s = 10 M^2 on relic nu_3 = 10 PeV | OK (the notebook's Sec. text says "E = 100 TeV": notebook only, wrong) |
| 514 | Fig. 7: chord at cos(zenith) = -0.64 | trajectory_figure.npz: chord 8109 km -> -0.636 | OK |

## Sec. IV and Tables II-III

| Line | Claim | Source | Verdict |
|---|---|---|---|
| 537, 556 | MESE flavor, 11.4 yr, 5 TeV-10 PeV | log l. 398 (IceCube:2025ole read); configs: flavor_band_eV [5e12, 1e16] (tools/make_set_configs.py) | OK |
| 540, 557 | 13 segments, the ten between 4.6 TeV and 10 PeV | src/data/icecube_cf_2025_table10.json (3 per decade from 1 TeV, then 10-100 PeV) | OK |
| 542 | refit of segments computed our way: normalization 0.9 sigma lower, upper index 1.2 sigma higher | docs/dev/AUDIT_2026-11-08_resolution.md A6 | OK |
| 543 | 51% of cascades and 37% of tracks shared | log l. 971 (AUDIT resolution A7) | OK |
| 557 | cascades 10.5 yr; Northern tracks without IC59 | IceCube:2025ewu source: "IC59 has been excluded from the track sample", "10.5 years" | OK |
| 568 | 20 declination bands of equal solid angle | src/dp_sky.default_dec_band_edges: uniform in sin(dec) | OK |
| 575 | sites away from the Pole: reversed bands, dchi2 < 1e-3, L_e - L_tau 1e-18 to 1e-11 eV | commit c911181 (2026-11-21, review item 2) | OK, but measured on the forecasts of 2026-11-21, before Plan A's refit; NOTE |
| 586 | IceTracks-DR2 "with 11.6 yr of data" | analysis/events.py uses IC79 + IC86 = 0.86 + 10.73 = 11.6 yr; the release holds 13.6 yr (IC40 and IC59 too) | NOTE: "of which we use the 11.6 yr of IC79 and IC86" |
| 593-596 | gamma 2-3, gamma_low 0.5-2.5, break 24.5 TeV, N_G 0.91 +- 0.18 (0-3), Phi_astro 0.01-1000, lightest mass 1e-6-0.1 eV, sum < 0.12 (forecasts 0.09) | configs (campaign_final_sm/proj_future/le_lmu_ul_fx__b0.json: bounds and priors); log 2026-11-26 16:00 | OK |
| 626 | xi 1/2-1 in the forecasts, 1 today | tools/make_set_configs.py (proj_future_planA: nubar_to_nu_ratio [0.5, 1]) | OK |
| 600-602 | mixing varied: chi2 lower by <= 0.18 at edges, 3% shift at one mass | log l. 992 (2026-11-25) | OK |
| 633-640 | forecast nuisances: Barr yields 0.12-0.40 (four); CR index 0 +- 0.055; H4a-GST4 0 +- 1; conventional 1 +- 0.25, prompt free; efficiency 0.10-0.35; energy scale 0.05-0.10; muons 1 +- 0.52; misidentified 1 +- 0.5; energy model 1 +- 0.1, deposits 1 +- 0.05 | NuFlavorSingleSource resources/paper/table_priors.tex (Plan A) | OK, with two NOTES: (1) IceCube's shower energy scale is uniform 0.9-1.1 and GVD's is 0.05 in log10 E (about 12%), so "widths 0.05-0.10" is approximate; (2) the pointing nuisances (10% per telescope; IceCube's shower pointing 0 +- 1) act in the forecasts (analysis/future_events.py) but have no row |
| 680-690 | coverage: 4 of 97, 15 of 99, threshold 6.7, coupling 25% larger | log ll. 1495, 1568 | OK |

## Sec. V

| Line | Claim | Source | Verdict |
|---|---|---|---|
| 709 | nu_1 content (0.68, 0.11, 0.21) | NuFIT 6.1 angles of the configs (33.76, 8.62, 43.28 deg, delta 212): (0.676, 0.112, 0.212) | OK |
| 713 | 93% of MESE events below ~100 TeV | log l. 931 (2026-11-22) | OK |
| 712, 717 | SI absorption mostly above ~100 TeV; relics at rest barely change it; without secondaries 2.4-3.3x lower, 100 TeV-10 PeV | three_classes_figure.npz: full/none 0.73 at 100 TeV, 0.30 at 300 TeV; full/absorption-only 2.36-3.27 | OK |
| 726 | Fig. 9 caption: gamma 2.74, gamma_low 1.31, m_lightest 1e-6 eV | configs: p_index 2.735, p_index_low 1.31, m_lightest 1e-6 | OK |
| 735-738 | tracks -80%, cascades about half; declination binning +30% | log l. 947 (2026-11-22): -81%, -59% / -46%, 27-30% | OK |
| 755-756 | without decays, edges not disfavored from 1e-27 eV up; below, scatterings deplete by up to 3 orders | log ll. 937-938: flux >= 0.997, TS <= 0.59; depleted to 6e-4 - 1e-2 | OK |
| 757-759 | allowed bands (g'/M ~ 1e-2, 1e-13 to 1e-5 eV; 1e-26 to 1e-24 eV) | log 2026-11-29 12:20 and 12:41 (dent check) | OK (planes unchanged since) |
| 767-768 | dark portal: edges at fixed g_D|U|^2/M below ~1e-3 eV | campaign_final_ext, fitted: today log10(g/M) = -4.10 (e), -3.63 (mu), -3.74 (tau) from 1e-9 to 1e-4 eV, -4.15/-3.70/-3.79 at 1e-3; forecasts constant to 1e-2 eV | OK |
| 769 | above ~0.1 eV, limits nearly equal for the three flavors, flat in mass up to MeV | same: g ~ 10^-2.2 for all three from 0.1 eV to 10 keV | OK |
| 770 | CMB far stronger wherever decays are open | CMB g/M ~ 1e-8.5..-9 against ours 1e-3.6..-4.1 | OK |
| 780 | existing bounds stronger at most masses for the scalar on nu_e and on all flavors | si_cross.py today: nu_e 36 of 36 masses, all flavors 38 of 40, nu_mu 34 of 37 (not named) | OK; NOTE: nu_mu also, and for nu_e it is every mass |
| 781 | BBN: 2.3 MeV (1.3 MeV with strong self-interactions) | log 2026-11-22 (his decision), Blinov:2019gcj | OK (paper not re-read today) |
| 784-787 | gamma <= 3 test: factor ~7 (56 keV-0.4 MeV), 3 at 1.8 MeV; dips 1.0, 4.2 MeV and >= 3 MeV unchanged; L_e - L_tau: 8 masses, only the dips keep it | log ll. 1451, 1500 (2026-11-28) | OK |
| 792-797 | process test at 1 and 100 eV: dchi2 < 0.7 without hard scatterings and pairs; s channel alone < 0.2 | log 2026-11-29 evening (l. 1801) | OK |
| 803-804 | 21 MeV models: preferred 2.4-3.2 MeV, dchi2 2.0-6.6 | gains_ext.json (preference_20261127): 2.37-3.16 MeV, 1.97-6.58; no preference at the extended ultralight dark-portal masses (max 0.00) | OK |
| 806 | at the preferred masses the nu_2 resonance is at ~300 TeV | E = M^2/(2 m_2): 170-600 TeV over the preferred masses and fitted lightest masses | OK (approximate) |
| 808 | projected limits 0.9-2.6 orders below the preferred couplings | log 2026-11-28 11:30: 0.885-2.57 (limits.json); figure field 0.88-2.50; unchanged by the extension (MeV) | OK |
| 812-815 | gains: 0.4-1.75 orders, factor 2-60; below 1 keV whole range; above 1 keV 2-4; resonances 3.4 | gains_ext.json: medians 0.38-1.83 (dp nu_tau 1.83); above 1 keV 0.33-0.62 (2.1-4.2); max 3.38 | FIX the first: 0.4-1.8, factor 2-70 |
| 830 | Ioka comparison: 0.028 (Majorana), 0.036 (Dirac), none for the scalar below 1 neV | log 2026-11-27 15:10 (ii) | OK |
| 834 | Esteban: below about 10 MeV, not above | see Sec. I row | OK (borderline) |

## Sec. VI (Summary)

| Line | Claim | Source | Verdict |
|---|---|---|---|
| 887, 889 | 10^11.5; crossovers | as in Sec. I | OK |
| 890-891 | nu_tau scalar 1 keV-4 MeV; BBN 2.3 MeV | as in Sec. I / V | OK |
| 892 | "Wherever else we can compare, existing bounds remain stronger." | si_cross.py today (figure's field; limits.json agrees): Majorana scalar on nu_mu below the gray in the dips at 1.0, 1.8 and 4.2 MeV by 1.3-1.6 decades (ours 10^-3.1..-3.4, gray 10^-1.85); on all flavors at 1.0 and 4.2 MeV by 0.5-0.6 decades; 4.2 MeV lies above BBN's 2.3 MeV. L_e - L_alpha: ours below the gray only below the crossovers (checked mass by mass) | FIX |
| 893 | dark portal: CMB stronger wherever decays are open | cmb_lifetime.json vs campaign_final_ext | OK |
| 900 | factors of about 2 to 60 | as in Sec. I | FIX: 2 to 70 |

## Figure captions changed by the 2026-12-01 work

| Line | Claim | Source | Verdict |
|---|---|---|---|
| 854 | Fig. 12: "The CMB bound ... lies below the couplings shown wherever decays are open" | written when the y axis ended at 1e-8; since 2026-12-01 it reaches 1e-16 and the dotted CMB line is drawn inside each panel (labeled "CMB") | FIX |
| 864 | Fig. 13: nu_tau scalar beats the bounds from about 1 keV to 4 MeV | as in Sec. I | OK (does not mention the nu_mu and all-flavor dips; not wrong) |

## Appendices

| Line | Claim | Source | Verdict |
|---|---|---|---|
| 932 | delta_CP = 212 deg: universal coupling has off-diagonal entries 1.1-13% of g | |U^T U| with the configs' angles: 0.011, 0.087, 0.131 | OK |
| 1023-1024 | relic population: eta_1 = 3; varying it 1-3x and <1/E> x2 changes the limits only at 1e-2 eV | log 2026-11-08 (decisions B, C) | OK, NOTE: checked on the likelihood before the 2026-11-09 data switch |
| 1059-1064 | grid 4.6 TeV (1.0 TeV events, 99 GeV forecasts) to 30 PeV, extended x10 to 300 PeV; 768 directions (N_side 8) | configs (E_min 4.57 TeV / 0.995 TeV / 99 GeV, E_max 30 PeV, nside 8); src/dp_config.py E_extension 10 | OK |
| 1146 | zeta 0.1-0.5 at g/M 10-100 eV^-1 | log l. 971 (CONVERGENCE_AUDIT_2026-10-25) | OK |
| 1154 | mediators decay ~1e-5 as much across the Milky Way | path ratio ~30 kpc / 4.4 Gpc | OK |
| 1156 | in-flight emission and decay together near our limits only at 9e-3 to 5e-2 eV | log 2026-11-07 (decision B map) | OK, NOTE: the map predates the dark-portal extension; at 1e-3 eV the region now starts ~1 decade above today's dark-portal edge (2-4 before) |
| 1158 | at 1e-2 eV, g = 1e-5, mediator decays nearly double the flux | SIMPLIFICATIONS l. 441: 1.99 | OK |
| 1161 | 840 (Sun), 3.4e5 (Earth) | log l. 971 (DECAY_IN_MEDIUM_2026-10-25) | OK |
| 1195 | pair production 1.8-2.6x Esteban's printed (A10), (A11) | not in the log; entered 2026-11-23 | UNVERIFIED |
| 1205 | s channel > 99.99% of the rate where the mean free path < c/H0 | si_mean_free_path.npz: s share >= 0.99992 in all four models | OK |
| 1209 | dip moves from 5e8 GeV to below 1e6 GeV | M^2/(2 m_1) = 1 MeV^2 / 2e-6 eV = 5e8 GeV | OK (the "below 1e6 GeV" part read off Fig. E.1, not recomputed) |
| 1213 | interferences change the rate by up to a factor of 2 away from the dips | si_mean_free_path.npz: ratio with/without 0.51-2.00 | OK |
| 1272 | Berryman's lab bounds on G_ee, G_mumu match Blinov's within 0.05 | entered 2026-11-11, not in the log; a quick re-check today was inconclusive (the two files' mass columns barely overlap as read: units to check) | UNVERIFIED |
| 1276 | tau > 1.3e9 s (m/0.05 eV)^3 | analysis/existing_bounds.py CMB_TAU_S = 1.3e9 (Escudero:2019gfk) | OK |
| 1295, 1299 | App. G: 1.1-1.6 orders; 3 to 10.5 orders from 1e-22 to 1e-10 eV | tools/provenance_lelmu.py rerun today: 1.09-1.58; 3.24-10.49 | OK |
| 1226-1250 | Table F.1 rows vs the drawn bounds (analysis/existing_bounds.py) | every drawn curve has a row | OK; NOTE: Sec. V l. 760 also cites Sabti:2019mhn and Wise:2018rnb as "existing bounds", which are neither drawn nor in Table F.1 |

## Not covered today

- Literature claims were not re-read today. The citing-sentence audit of 2026-11-22 (log l. 965) covers the sentences
  present then; later ones rest on the checks logged when they were written (Sec. III.2 sources, 2026-11-29, from
  NuFlavorGalacticPlane; Jana:2026pwx and the Z mixing, 2026-11-29; DeepCore, 2026-12-01, read).
- Table I beyond the cells spot-checked above; the method descriptions of Apps. A-E against the code.
- BBN's 2.3 / 1.3 MeV (his choice, 2026-11-22; Blinov:2019gcj Table II), not re-read.

## Notebook (not the paper)

- notebooks/paper_figures.ipynb, Sec. of Fig. 4: "s = 10 M^2 (E = 100 TeV)"; the code (analysis/secondary_spectra.py)
  and the caption use 10 PeV, which is right for s = 10 M^2 on relic nu_3 at M = 10 MeV.
