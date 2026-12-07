# Audit of Sec. V (Results), 2026-12-07

His request: "Go through all of Sec. V and identify outdated, incorrect, unclear statements", then "Also, the text
should not contain implementation details or be overly numerical in content". Text: paper/main.tex at 0302a93
(lines 859-1031, with the captions of Figs. 11-15). Nothing in main.tex changed by this audit.

Sources read today: the stored limits export output/analysis/limits_20261127 (analysis/exclusion.field), the
present-data Sun/Earth-decays rerun merged into a SCRATCH copy of the export (tools/merge_sun_decays.py, the 36
now_icecube configs, all finished; scratchpad sdprev/compare.py), analysis/existing_bounds.py curves, the rendered
Figs. 7, 10, 11, 15 and Appendix J (earlier estimate), output/analysis/trajectory_figure_fig7.npz, docs/dev/PAPER_FACT_CHECK_2026-12-01.md
(claims verified then, data unchanged since except the rerun), decision log 2026-11-29 (dent check 965799) and
2026-12-03 (band check 1079782/3).

## Outdated

1. V.8 "Above about 1e-24 eV, they lie up to 11.5 orders of magnitude below ours": with the decays from the Sun on,
   the largest gap between our present limits and the earlier estimate is 9.85 decades (L_e - L_mu fitted, at
   1e-10 eV; was 11.53 at 1e-14 eV; pion 9.70). L_e - L_tau 9.53. The same 11.5 stands in the abstract, Sec. I and
   the Summary (bold). Source: scratch merge, present data only (final: all now_icecube configs done).
2. V.3 says nothing about the decays near the Sun and inside the Earth, which now set the present L_e - L_mu limits
   0.4-2.3 decades lower from 1e-22 to 1e-14 eV (edge shifts -0.41 at 1e-22 ... -2.31 at 1e-14; L_e - L_tau <= 0.18).
   Appendix J's "3 to 10.5 orders of magnitude weaker" and Fig. J.1 compare with the old limits.
3. Checked unchanged by the rerun (present data): both allowed bands of L_e - L_mu (1e-26..1e-24, 1e-13..1e-5 eV), the
   crossovers with the existing bounds (1e-24 eV L_e - L_mu; 1e-23..1e-22 eV L_e - L_tau), the crossover with the
   earlier estimate (~1e-25..1e-24 eV), fitted vs pion at present (both shift alike). Still pending job 1174877
   (forecasts): V.3 "5.5 orders ... 1e-22 to 1e-12 eV", "f_e,S ~ 0.7-0.9"; V.7 gains.
4. "today" in V.3 (twice: "remains allowed today") and "Today:" in the legends of Figs. 12-15, after "today's" ->
   "present" in the rest of the text (2026-12-06).

## Incorrect or inconsistent

STATUS 2026-12-07 (~13:25): items 5, 6 (Fig. 11), 7, 9 FIXED and installed at his "Yes, install" (main.tex V.1, V.5,
V.7; notebook Sec. 2c; figures/limits_schematic.pdf); 8 withdrawn.

5. V.7 "Below 1 keV, where decays set most limits": V.2 and Fig. 11 say decays set the limits only below ~0.05 eV
   (m_3 - m_1); collisions from there up.
6. (REVISED after recheck) V.2 "At MeV masses, resonant absorption carves the dips" is right: the limits are smooth from
   1 keV to 0.7 MeV (SI scalar nu_tau fitted: 10^-1.76 -> 10^-1.6) with dips at 1.0, 1.8, 4.2 MeV. The error is Fig. 11:
   its band "Resonant absorption on the relics" starts at ~1 keV (taken from Sec. II.4's range of resonance energies,
   which is about where a resonance can fall, not where it sets the limits).
7. V.5 "The regions at light masses then shrink to the largest couplings" (couplings equal for every flavor): below
   ~1e-3 eV there is no region at all for the two vectors and the Dirac scalar (limits files: no excluded point up to
   g = 1 from 1e-12 to 1e-4 eV; Fig. 15 bottom row: hatch only).
8. WITHDRAWN after recheck: Fig. J.1's line "Without decays or collisions" runs on the edge of the unitarity region,
   so V.8's "to near the bound of perturbative unitarity" is right (its wording stays under item 19).
9. (REVISED: imprecise pointer, not wrong) V.1 "the flux arrives depleted and mostly as nubar_e (Fig. 7)": Fig. 7 at
   500 TeV has 59% nubar_e, 41% nu_mu (trajectory_figure_fig7.npz); the composition IceCube tests is the MESE-weighted
   point 3 of Fig. 10, (0.92, 0.08, 0) (three_classes_figure.npz via mese.event_weighted_fractions).

## Unclear

STATUS 2026-12-07 (~14:15): items 10, 11, 12, 13, 18, 21 ("carves"; caption takeaways and the CMB condition kept on
purpose), 17 (Table H.1 caption only) and 23 (V.2 test details) FIXED and installed at his "Yes, install". Open: 17 (other
dark-portal bounds) and 20 (literature check); 14, 15, 16, 19, 22 with the post-merge rewrite of V.3 and V.8.

10. V.2: the models whose light-mass limits come from decays leave out the scalar of secret interactions; its limit
    there (g ~ 1e-5.9 for nu_tau, flat in M from 1e-9 to 1e-3 eV; limits files) is set by decays, whose rate does not
    depend on M. V.5 says only "its limit depends on g alone"; V.2's "the scalar ... included" suggests otherwise.
11. V.1 heading "Effect of each stage of propagation": "stage" means a part of the trip in Sec. III and Fig. 8; V.1 and
    Fig. 10 are about ingredients.
12. V.1 "the potential acts only after the oscillations have averaged out": no reason given (Sec. III: it exceeds the
    oscillation term only within ~10 kpc of the Sun for this example).
13. V.1 last paragraph: its first sentence repeats Fig. 10's caption; "Thus" does not follow from the paragraph
    before (relics at rest); "Leaving out an ingredient changes what IceCube would see" says nothing specific;
    "Without decays, the L_e - L_mu example would be allowed" repeats V.1's second paragraph (and V.3).
14. V.3 bands: the composition ~(0.5, 0.3, 0.2) is called "compatible" in the thin band and "nu_e-rich" in the second
    band, while "nu_e-rich, about 60%" is disfavored. Both checks (1e-9 eV, 2026-12-03; 1e-26 eV, 2026-11-29) found the
    same pattern (nu_e-rich ~0.6 below, ~(0.5, 0.3, 0.2) allowed, nu_tau lost above); the text presents two
    mechanisms. The thin band was checked at one mass.
15. V.3 first paragraph: 9 sentences, ~190 words, two topics (edges from decays; allowed bands).
16. V.3 "where the potential changes the oscillations of atmospheric neutrinos": "where" reads as a place.
17. V.4: no statement on bounds on the dark portal besides the CMB; Table H.1's caption says bounds are "shown in gray"
    in Fig. 14, which has none (the CMB line is dotted).
18. V.6 heading "or the discovery case": the subsection has no discovery forecast; its last sentence is about limits.
19. V.8: "ours" does not say present or projected (the earlier estimate is a projection; the 11.5 compares with our
    present limits); "fitting our data instead", "lifts the limits above ours", "The decays then set our limits"
    need referents.
20. V.8, secret interactions: the Ioka comparison gives our numbers with no conclusion; Bustamante:2020mep is
    described but not compared.
21. Repeats: "carves (the) dips" three times (V.2, V.4, V.5); the CMB clause "if the relic neutrinos are present at
    recombination" in V.3 and the captions of Figs. 12 and 14; Fig. 12's caption repeats V.3's crossover sentence,
    Fig. 15's repeats V.5's "1 keV to 4 MeV".
22. V.3's citation list for the existing bounds leaves out planetary precession (KumarPoddar:2020kdz, drawn) and
    DarkCast (Ilten:2018crw, Baruch:2022esd), both in Table H.1.

## Implementation details or too numerical

23. V.2: the test at 1 and 100 eV (three models, Delta chi^2 < 0.7 "at every coupling that we computed, up to 1e-2",
    s channel alone < 0.2). The result (which collisions set the limits) belongs; the test does not.
24. V.5 last paragraph: the gamma test (gamma to 4, gamma_low to 0.1, factors 7 and 3, "of the eight masses ... at
    which we set a limit", "We have not tested lighter mediators").
25. V.7: four sets of numbers in five sentences (0.4-1.8 orders, factor 2-70, 2-4, 3.4 orders).
26. Smaller: V.1 "93%", "2.4-3.3 times"; V.3 (Fig. 13 paragraph) "5.5 orders", "f_e,S ~ 0.7-0.9"; V.8 "1.1 to 1.6 of
    these orders", "0.028 ... 0.036", "six years", "7.5 years", "0.1 eV".
