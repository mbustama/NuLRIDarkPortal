# Co-author feedback, round 2 (Maria and Sanjib, e-mails of 2026-12-10): list and assessment

Checked on 2026-12-10 against `paper/main.tex` at v0.60, the figures in `paper/figures/`, the figure scripts and the limit files.
Their line and page numbers refer to an older draft. Nothing here has been changed in the paper.

Verdicts:
- **Done**: already in the paper.
- **Adopt**: accurate and cheap, and it improves the paper.
- **Adapt**: the point is right, but the wording needs changing.
- **Your call**: a matter of taste, emphasis or time.
- **Decline**: outdated, already covered, or it would harm the paper.

"Redraw" means the figure must be regenerated from `notebooks/paper_figures.ipynb` (time not measured).

## A. Administrative (Maria)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| 1 | arXiv: "perpetual, non-exclusive" license, hep-ph as the primary category | Her question to you | **Your call** | Not a paper edit. |

## B. Text (Maria)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| 2 | Summary still says "a new light mediator" | No "light mediator" anywhere (grep) | **Done** | The Summary was rewritten today; it says "a new mediator". |
| 3 | Hubble tension as a motivation for secret interactions (Sec. II, l.265) | "They could reduce the Hubble tension [...], although BBN and laboratory measurements constrain them." | **Decline** | She says it needs no change; the sentence already says that other bounds constrain them. |
| 4 | Cite Petropavlova, Universe 12, 320 (2026), arXiv:2505.14332, in Sec. V or App. C | Not cited | **Adopt, in App. C** | Her abstract (INSPIRE, Petropavlova:2025baq): on the standard relic background, the resonance of a scalar with Dirac neutrinos is helicity-suppressed, by an amount set by the relic mass. That matches App. C ("The helicity of a Dirac relic nearly removes the scalar's resonance on it ..."; "For a heavier lightest neutrino ... the helicity barely changes the flux"). Not in Sec. V.8: that sentence is about relativistic relics widening the resonance, which her abstract does not state. Checked from the abstract only; I would read the paper before the citation goes in. |

## C. Fig. 8, spectra at each stage (Sanjib)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| 5 | The caption says "Neutrinos plus antineutrinos", but the figure draws them separately | Figure: ν solid, ν̄ dashed (in its legend) | **Adopt** | The caption is wrong. Delete "Neutrinos plus antineutrinos"; the legend already shows the line styles. |
| 6 | State the normalization (each species / total without a new interaction, at each energy) | The y-axis label says exactly that | **Decline** | It would repeat the axis label. |
| 7 | Say "Majorana" in the secret-interaction heading | Figs. 4, 5, 10 say "Majorana ν"; Figs. 7, 8, 9 do not | **Adopt** (redraw Figs. 7-9) | The same example is described in different ways across the figures. |
| 8 | Say that standard absorption in the Earth enters through the detector responses | In Sec. III (l.581), not in the captions | **Adopt** | One clause in the captions of Figs. 7 and 8, whose "Inside the Earth" column shows no absorption. |
| 9 | His full caption | — | **Decline as a whole** | Items 5, 7 and 8 carry its new content; the rest restyles approved text. |

## D. Fig. 9, what each ingredient does (Sanjib)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| 10 | Disfavored by the joint fit of the flavor composition and the spectrum, not by each separately | "each disfavored at 95% C.L. by IceCube's flavor composition and spectrum"; the last sentence says "Each family is disfavored by a different measurement" | **Adapt** | "by our joint fit to IceCube's flavor composition and spectrum"; the last sentence becomes "In that fit, the flavor composition dominates for ... and the spectrum for ...". |
| 11 | Overlapping points are moved only for visibility | "Points that would overlap are drawn side by side." | **Done** | — |
| 12 | The top panels show the composition of Eq. (20) | "the flavor composition of \equ{f_bar}" | **Done** | — |
| 13 | Explain the dotted curve; state normal ordering; Majorana in the heading | The dotted curve is labeled in the plot ("Dotted: relics at rest"); ordering is not in the caption; heading as in item 7 | **Adopt** normal ordering; dotted curve **Done**; heading = item 7 | The main results use normal ordering (Sec. III, l.390). |
| 14 | His full caption | — | **Decline as a whole** | Items 10 and 13 carry its new content. |

## E. Fig. 10, IceCube events (Sanjib)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| 15 | "event rates" -> "event distributions", since the figure shows events per bin | Title "IceCube's event rates ..."; y-axis "Events per bin" | **Adapt** | Title "IceCube's events with and without a new interaction, ...". |
| 16 | Sources and backgrounds fixed at the best fit without a new interaction, not refit | "Sources and backgrounds are at the best fit without one."; Sec. IV says a fit would readjust them | **Done** | — |
| 17 | "summed above 10 TeV": is that reconstructed energy? | Yes (`analysis/event_rates_figure.py`: tracks of reconstructed energy above 10 TeV) | **Adopt** (redraw Fig. 10) | Label "reconstructed energy above 10 TeV". |
| 18 | His full caption | — | **Decline as a whole** | Items 15 and 17 carry its new content. |

## F. Fig. 11, which process sets the limits (Sanjib)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| 19 | Label m3 - m1 ≈ 0.05 eV as the "vacuum decay threshold"; for L_e - L_α, decays in matter reach eV masses | Sec. V.1 says it; the sketch does not | **Your call** | True (Sec. V.1; the 2026-12-09 merge check: up to 1 eV for L_e - L_μ, 10 eV for L_e - L_τ). It fits better in the caption than on the axis: "Decays in vacuum need M < m3 - m1; for L_e - L_α, the potential inside the Earth opens decays up to eV masses." |
| 20 | "Fixed g/M" -> "Fixed g/M (decay-inducing vectors)" | The caption already says the scalar lacks this slope | **Decline** | Already covered; the label would crowd the sketch. |
| 21 | "One dip per relic mass state" -> "Dips from the relic mass states" | The sketch draws two dips for three mass states | **Adopt** (redraw Fig. 11) | The current label does not match its own sketch; thermal motion can merge dips (App. C). |
| 22 | Say in the caption that hard collisions set the limits between the dips | Sec. V.1 says it; the caption does not | **Adopt** | One sentence. |
| 23 | His full caption | — | **Decline as a whole** | Items 19, 21 and 22 carry its new content. |

## G. Figs. 12-15, common points (Sanjib)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| 24 | Legend "Projected: ..." -> "Projected median: ..." (Asimov data) | Legends say "Projected" in Figs. 12-15 and F.1; the text now says "forecast limits", which are "the median ones" (Sec. IV) | **Adapt** (redraw 5 figures) | "Forecast median: eight telescopes, 10 yr each", matching the text. |
| 25 | Distinguish the hatched regions from the disfavored ones | Only Fig. 13 says "we make no claim there"; in Figs. 12 and 15 the shading runs under the hatching | **Adopt** | The same sentence in the captions of Figs. 12, 14 and 15. |
| 26 | Shading must be faithful where the likelihood is not monotonic in the coupling | The figures draw the allowed band (Fig. 12, L_e - L_μ; Sec. V.2). Thin excluded bands are left out (Sec. IV, l.868-870), so the shading never claims more than the fits | **Done** | No change. |

## H. Fig. 12, L_e - L_α (Sanjib)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| 27 | Confirm 10^-19 eV for L_e - L_τ (an older draft had 10^-22 eV) | Checked today on the limit files: present L_e - L_τ limits lie below the gray bounds up to 10^-19.25 eV (fitted and pion); L_e - L_μ up to 10^-24.1 eV. Near 10^-20 eV, present L_e - L_μ dips below gray by less than 0.1-0.25 decade, within one grid step | **Done** | The numbers stand. The abstract, Sec. I and the Summary no longer quote them; 10^-22 eV appears only as the start of the decay-set range, a different quantity. |
| 28 | Give the assumptions of the earlier estimate in the caption | "The dashed line is the earlier estimate of Ref. [19] (Sec. V.8)." | **Adopt** | "(a projected IceCube flavor measurement, pion-decay sources, and the potential at the detector along the whole trip; Sec. V.8)". Checked against Sec. V.8. |
| 29 | His full caption | — | **Decline as a whole** | Items 25, 27 and 28 carry its new content. The CMB assumption is already in the caption ("if the relic neutrinos are present at recombination"). |

## I. Fig. 13, dark portal (Sanjib)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| 30 | Say that the Z_D - Z mixing is zero | In Secs. II and V.8, not in the caption | **Adopt** | One clause. |
| 31 | Distinguish the longitudinal-mode limitation from unitarity | "... is where we leave out the scatterings of the mediator's longitudinal mode and, higher up, where perturbative unitarity fails; we make no claim there" | **Done** | — |
| 32 | His full caption | — | **Decline as a whole** | Item 30 carries its new content. |

## J. Fig. 14, secret interactions, scalar (Sanjib)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| 33 | Give the hatch criterion quantitatively | Sec. IV (l.866): mass shift above 10^-3 Δm²_21; the caption says only "changes the neutrino masses and mixing" | **Adopt** | "... shifts the squared neutrino masses by more than 10^-3 Δm²_21". |
| 34 | Explain the CMB lifetime bound in the fourth panel | The caption covers only the one-flavor case | **Adopt** | "For a coupling to all flavors with Majorana neutrinos, it is the dotted line." |
| 35 | Sec. V.4: the decay limits of the flavor-universal Majorana scalar depend on δ_CP | V.4: "U^T G U = g U^T U, which is not diagonal for a complex U"; App. A: real only without CP violation, no rate depends on the Majorana phases; Table II: δ_CP fixed at 212° | **Adapt** | One sentence: "These decays, and the limits they set, depend on the CP-violating phase, which we fix at its best fit (Table II)." |
| 36 | His full caption | — | **Decline as a whole** | Items 33 and 34 carry its new content. |
| 37 | An enlarged view of the MeV region for the Majorana scalar (ν_μ, ν_τ, all flavors) | None; Fig. 12 has MeV insets | **Your call** | The one result that beats every bound sits in a narrow dip at 4.2 MeV, hard to see now. Cost: insets in three panels or a new three-panel figure, with checks, roughly an hour (not measured). Could wait for v2. |

## K. Fig. 15, secret interactions, vector (Sanjib)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| 38 | Explain the dotted CMB lifetime lines | Drawn in the figure; the caption does not mention them | **Adopt** | The same sentence as in Figs. 12 and 13. |
| 39 | Say why the flavor-universal vector has no decay limits | Sec. V.4 explains it (U†GU = g·1) | **Adopt** | One clause, also for the Dirac scalar coupled to all flavors in Fig. 14: "Coupled to all flavors, it causes no decays, so it has no limit at light masses (Sec. V.4)." |
| 40 | Describe the hatching as in Fig. 13 | Same wording, without "we make no claim there" | **Adopt** | = item 25. |
| 41 | His full caption | — | **Decline as a whole** | Items 38-40 carry its new content. |

## His decisions (2026-12-10, from the page's database and two follow-up questions)

- **Go:** 4, 5, 7, 8, 10, 13 (both clauses: normal ordering; the dotted line keeps the relics at rest, as the earlier works did), 15, 17, 19 (caption sentence, not a label), 21, 22, 24, 25, 28, 30, 33, 34, 35 (note: "CP-violation, not CP-violating"), 38, 39, 40.
- **No-go:** 3, 6, 9, 14, 18, 20, 23, 29, 32, 36, 37 (note: "These are visible in Fig. 14"), 41.
- **Not marked:** 1 (arXiv licence and category: his answer to Maria).
- **Done already:** 2, 11, 12, 16, 26, 27, 31.
- **Item 24, his correction:** the legend reads "Forecast: eight telescopes, 10 yr each" (his "Just 'forecast' is fine"), not my "Forecast median".
- **Installed 2026-12-10**, after a reader pass that reworded three caption sentences (Figs. 9, 14, 15).
