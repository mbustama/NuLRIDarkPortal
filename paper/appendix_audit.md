# Appendix audit: what to cut or condense (2026-12-09)

This audit reads `paper/main.tex` as installed after the main-text audit (commit 4c918f3), Apps. A–J, text and captions. The rules are the same as for the main text: no figure or legend read-back, no numbers that a float shows, no implementation details or internal checks beyond what a reader needs to trust or reproduce a result, no repeats, every sentence earns its place. Appendices may keep more detail than the main text, since the main text now sends its details here. Line numbers are those of `main.tex`. Nothing has been changed yet.

Kinds:
- **NUM**: overly numerical.
- **FIG**: reads back a figure, caption or legend.
- **IMPL**: an implementation detail or internal check.
- **REP**: repeats text that sits elsewhere.
- **DET**: an insignificant detail.

**Whole appendices:** I propose deleting none.
- **A, B, D, E:** they hold the method that Secs. II and III point to.
- **C:** holds the relics' thermal motion and helicity, which the paper claims as new.
- **F:** holds the parameter tables, which the fits need.
- **G:** holds the coverage test that the statistics require.
- **H:** holds the existing bounds that every conclusion is compared with.
- **I:** holds the MeV preference you moved there.
- **J:** holds the evidence for the 10-orders result.

| # | App. | Line | Kind | Text now | Proposal | Lost |
|---|---|---|---|---|---|---|
| 1 | A | 1084–1085 | NUM | "This matrix is real only without CP violation. For the value that we use, $\delta_{\rm CP} = 212^\circ$, even a flavor-universal coupling has off-diagonal entries of 1.1–13% of $g$." | Condense: "This matrix is real only without CP violation, so even a flavor-universal coupling has off-diagonal entries." | The 1.1–13% and the restated $\delta_{\rm CP}$ (Table F.1 has it). |
| 2 | B | 1178 | REP | "Since each decay of a neutrino leaves one neutrino or antineutrino, only the decays of the mediators, which add two, change the number of neutrinos and antineutrinos." | Cut | Nothing: App. D (l.1287) says that decays conserve the number. |
| 3 | B | 1181–1182 | IMPL, NUM | Decayed relics taken as $\nu_1$, three times, hotter by $3^{1/3}$; varying the number and $\langle 1/E_r\rangle$ "changes our limits only at $M = 10^{-2}$ eV … weaker limit" | Condense the check: "…an approximation that changes our limits only near $10^{-2}$ eV, where it gives the weaker one." | The variation ranges. |
| 4 | B | 1205–1206 | DET | The normalization $N_{\rm G}$ and $w_{\rm gas}$; $q_{\rm gas}$ and $q_{\rm src}$ normalized to one (2 sentences) | Condense to 1 | Wording only. |
| 5 | B | 1223–1228 | IMPL, NUM | Numerical solution: grid 4.6 TeV (1.0 TeV, 99 GeV) to 30 PeV, extended to 300 PeV; errors <1% and $<10^{-3}$; interpolation over indices; populations; HEALPix 768 pixels, $N_{\rm side} = 8$, 7° (6 sentences) | Condense to 3: the energy range and extension, the numerical accuracy, and the HEALPix sky grid | The interpolation detail and the per-sample grid starts. |
| 6 | C | 1246 | DET | The widths $\Gamma_{\rm med}$ of the mediators into neutrinos sit in the thermal appendix | Move to App. D, where the mediators decay | Nothing; better placed. |
| 7 | C | 1270, 1273–1274 | FIG | Which lines Fig. C.1 compares; "For the vector, the Majorana flux nearly coincides with the Dirac one with helicity; for the scalar, it keeps the resonance…"; "For $m_1 = 0.03$ eV … barely changes the flux" | Cut l.1270 and l.1273; condense l.1274 to "For heavier relics, all slow, the helicity barely matters." | Read-back of Fig. C.1 and its legend. |
| 8 | D | 1287 | REP | "Each decay leaves one neutrino or antineutrino, so decays conserve their total number while they lower their energy." | Keep: it is the source; item 2 cuts the repeat in App. B | — (recommend No-go) |
| 9 | D | 1316–1321 | IMPL | Mediators followed by helicity; daughters near threshold flip; "Our helicity amplitudes, which keep the daughters' masses, include this." (6 sentences) | Condense to 3 | Implementation wording. |
| 10 | D | 1324–1326 | NUM | "…only for $M$ between about $9\times10^{-3}$ and $5\times10^{-2}$ eV …"; "at least ten times above our limits"; "At $M = 10^{-2}$ eV and a coupling of $10^{-5}$, the decays of the mediators nearly double the flux at Earth" | Condense to 1–2 sentences: they matter only just below $m_3 - m_1$, where only $\nu_3$ emits; there they can nearly double the flux | The masses and the example coupling. |
| 11 | E | 1373 | FIG | "Each panel shows the total, the total without the interferences, and each channel as if it acted alone, against the Hubble length today" | Cut (the legend shows it) | Nothing. |
| 12 | E | 1375–1376 | NUM | "…the $s$ channel gives more than 99.99% of the rate. At this coupling, only the resonance absorbs neutrinos within a Hubble length." | Condense: "…nearly all of the rate comes from the $s$ channel." | The 99.99%. |
| 13 | E | 1379–1381 | FIG, NUM, REP | "moves its dip from $5\times10^8$ GeV down to below $10^6$ GeV and spreads it over about two decades"; "The arrows in the first panel follow the dip…" (the caption says it) | Condense: keep the scaling ($M^2$, $M^2/g^2$) and "moves its dip down by more than two decades"; cut the arrows sentence | Two numbers; a repeat of the caption. |
| 14 | E | 1384–1386 | FIG | "At energies more than ten times those of the dips … pair production dominates …; the $t$ and $u$ channels dominate from about twice …; cross section approaches a constant…" | Condense to 1–2 sentences | Read-back of where each channel dominates. |
| 15 | E | 1388 | REP | "The helicity of $\nu_1$ also nearly removes the scalar's dip on it, as in Fig. C.1." | Cut | Nothing (App. C). |
| 16 | F | 1499 | REP | "That result depends on fixing the source composition, which the flavor composition measured at Earth cannot establish when a new interaction acts (Sec. IV)." | Cut, or shorten to "(Sec. IV explains why that is a strong assumption)" | A repeat of Sec. IV, l.839–840. |
| 17 | G | 1507–1508 | IMPL | "Each pseudo-experiment requires our full fit at about ten couplings, each with a scan of the lightest neutrino mass, so we check two cases rather than every mass and model." | Condense: "The fits are costly, so we check two cases, where we expect the threshold to be least accurate: …" | The cost detail. |
| 18 | G | 1516–1517 | DET | Dark portal not tested; expected to behave like $L_e - L_\tau$ | Condense to 1 sentence | Wording only. |
| 19 | H | 1576–1577 | IMPL | How the bounds were digitized: curves in the PDF files, tick-mark calibration, images for two papers, a data release | Condense to 1 sentence: "We digitize each bound from its source." | The method of digitization. |
| 20 | H | 1600 | DET | "Above 1 GeV, the largest mass in our figures, these bounds continue up to 200 GeV." | Cut | Information outside the figures. |
| 21 | H | 1639 | FIG | "The other panels hold a single bound besides the CMB bound …, except those of the vector coupled to one flavor, which hold the nucleosynthesis bound, below 8.3 MeV, and the invisible width of the $Z$ boson." | Cut | Read-back of Figs. 14–15. |
| 22 | H | 1642 | DET | EXO-200's later limit, two times lower, "changes nothing for $\nu_e$" | Cut | A non-effect. |
| 23 | H | 1661–1665 | IMPL | Coupling normalizations: which papers equal $G_{\alpha\beta}$, which are half, the conversions for Sandner and Venzor ($0.30\,G$), and Berryman's compilation "to within 0.05 in $\log_{10} G$" (5 sentences) | Condense to 2: "We convert every bound to our coupling $G_{\alpha\beta}$; Refs. […] use half of ours, and Refs. […] other normalizations that we convert." | The per-paper factors and the 0.05 check. |
| 24 | H | 1668–1670 | DET | The $W \to \ell\nu V$ bound left out (3 sentences) | Condense to 1: "The bound from $W \to \ell\nu V$ decays~\cite{Dror:2017nsg} assumes the coupling up to the $W$ mass, beyond perturbative unitarity at our limits." | Wording. |
| 25 | H | 1674 | DET | "Above 1 GeV, the $Z$-width bounds on the scalar continue up to 5 to 50 GeV, depending on the flavor." | Cut | Information outside the figures. |
| 26 | H | 1623–1625 | DET | The three dark-portal bounds that do not apply, with a reason each (3 sentences) | Keep: they justify leaving the bounds out | — (listed for completeness; recommend No-go) |
| 27 | I | 1683 | NUM | "Across our 21 models with MeV masses, the preferred mass is 2.4–3.2 MeV, with $\Delta\chi^2$ from 2.0 to 6.6." | Keep: the figure shows only three models, so the range is not readable from it | — (recommend No-go) |
| 28 | J | 1721–1726 | REP | Fig. J.1's paragraph repeats the steps that Sec. V.5 also states (1.1–1.6 orders, the potential along the trip, the decays) | Keep here as the source; Sec. V.5 already points here | — (recommend No-go) |
| 29 | J caption | 1716 | DET | "at $10^{-12}$ and $10^{-10}$ eV, none is disfavored up to $10^{-12}$, the largest coupling that we computed" | Keep: it explains where the teal line stops | — (recommend No-go) |
| 30 | F caption | 1397 | NUM | The forecasts' true values ($\Phi_{\rm astro} = 1.77$, $\gamma = 2.735$, …) | Keep: needed to reproduce the forecasts | — (recommend No-go) |

## His decisions (2026-12-09, from the page's database)

All 30 marked Go, with no notes. Items 8 and 26–30 proposed keeping the text, so Go leaves them unchanged. The 24 edits to make are items 1–7, 9–25.
