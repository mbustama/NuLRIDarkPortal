# Co-author feedback (Sanjib, e-mails of 2026-12-07 and 12-08): list and assessment

Checked on 2026-12-09 against the current `paper/main.tex`, the figures in `paper/figures/` and the figure scripts.
His line numbers refer to an older Overleaf draft. Nothing here has been changed in the paper.

Verdicts:
- **Done**: already in the paper.
- **Adopt**: accurate and cheap, and it improves the paper.
- **Adapt**: the point is right, but the wording needs changing.
- **Your call**: a matter of taste or emphasis.
- **Decline**: outdated, already covered, or it would harm the paper.

## A. Administrative

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| A1 | Add preprint number IOP/BBSR/2026-14 | Not in main.tex | **Adopt** | `\preprint{IOP/BBSR/2026-14}` (revtex4-2 supports it). |
| A2 | Acknowledgement "S.K.A. acknowledges ... RIO 4004" | In (l.1126) | **Done** | Installed 2026-12-07. |
| A3 | Mariia as second author | In | **Done** | Author order: Bustamante, Petropavlova, Das, Agarwalla. |
| A4 | His affiliations are fine | In | **Done** | Nothing to change. |

## B. Title and abstract (first e-mail, 2026-12-07 15:55)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| B1 | Title with a colon: "...cosmic neutrinos: From the Hubble scale to Earth" | Comma version | **Your call** | Style only. The meaning is the same. |
| B2 | Replace the abstract with his version | You told him you would revisit it; the abstract has changed since | **Decline as a whole** | Several of its claims are now wrong or outdated (B2a–B2c). |
| B2a | "misestimate ... by up to 11.5 orders of magnitude" | Now 10 orders | Outdated | Changed after the merged limits (2026-12-09). |
| B2b | "constraints on ultralight gauge bosons complement cosmological bounds" | Now: existing bounds are stronger at every mass | Wrong now | Summary, bold sentence; Sec. V.2. |
| B2c | "scalar coupled to ν_τ surpasses laboratory bounds between 1 keV and 4 MeV" | Now 1 keV to about 1 MeV, laboratory and astrophysical; BBN excludes below 2.3 MeV | Wrong now | Abstract l.99-101; Sec. V.4. |
| B2d | Mention that the decays and the scatterings together deplete the flux more | Not in the abstract; in Sec. III (l.574-578) | **Your call** | True (Sec. III). It is a mechanism, not a headline result. |
| B2e | "Future telescopes ... factors of 2–70" | In Sec. V.1 and the Summary; the abstract mentions forecasts only qualitatively | **Your call** | The number is verified (gains, 2026-12-09). The abstract is already 11 sentences long. |
| B2f | "comprehensive framework", "demonstrate the importance" | — | **Decline** | Promotional. The abstract already says "Limits on them need the full transport". |

## C. Fig. 1, trip illustration (e-mail of 2026-12-07 16:34)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| C1 | "6371 km" is Earth's radius, not the path length | Label now "Up to Earth's diameter" | **Done** | Changed 2026-12-07. |
| C2 | "each panel zooms in on the next" is backwards | Still in the caption | **Adopt** | Each panel enlarges the boxed region of the one before it (checked on the figure). |
| C3 | Say the potentials act only for L_e − L_α | Only the first panel's label says "(L_e − L_α)"; the caption says "depends on the model" | **Adopt** (one clause) | True: the dark portal's Z–Z_D mixing is set to zero, and secret interactions have no matter coupling (Sec. II). |
| C4 | Relevance depends on model, mass and coupling | The caption says model and mass | **Decline** | Which processes act depends on the model and the mass; the coupling sets only their strength. |

## D. Fig. 2, vertices (e-mail of 2026-12-07 23:52)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| D1 | Dirac scalar: "ν_L → ν_R" → "ν_L ↔ ν_R" | "G_αβ, ν_L → ν_R" | **Adopt** | Eq. (lag_phi) contains $\bar\nu\nu$, which includes both chirality-changing terms. This is a figure edit. |
| D2 | Majorana scalar: "starts from a relic neutrino, not an antineutrino" may mislead, since a Majorana relic has both helicities | Clause in the caption; App. A (l.1154-1157) says it follows Denner's fermion-flow rules and that "a relic at rest presents both helicities ... in equal shares" | **Adapt** | His point is right: for Majorana neutrinos, the clause reads as if one helicity were excluded. Note that the clause came from Maria's and Sudipta's comments (2026-11-23). Fix: say the clause refers to the fermion-flow convention and that both helicities of the relic contribute (Appendix A). |
| D3 | Say the vectors couple to left-chiral currents; α = μ, τ | P_L is in Eq. (lag_v); α = μ or τ is stated at l.222 | **Decline** | The equations already show both. |

## E. Fig. 3, processes (e-mail of 2026-12-08 11:25)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| E1 | Panel (a): "Potential of matter" → "Matter potential (coherent forward scattering)" | The panel also reads "L_e − L_α only"; the caption separates (a) (ordinary matter) from the collisions (relics) | **Decline** | The caption already makes the distinction, and the longer label crowds the panel. |
| E2 | Panel (h) is an effective coupling, not a process: relabel it and say so in the caption | The caption says "Every process that our calculation includes" and never mentions (h); Sec. II (l.336-345) defines Y_ij and points to (h) | **Adopt** | His point is right: the caption calls (h) a process. Fix: add one caption sentence, and relabel (h) "Longitudinal-mode coupling" (figure edit). |
| E3 | Say that interference terms are included | App. F (l.1409): "sums the s, t, and u channels, their interferences, and pair production" | **Adopt** (optional) | True, verified. One clause. |
| E4 | Dirac versions of the scalar processes follow from the chirality-changing vertex | The caption says "drawn for Majorana neutrinos"; App. A (l.1155) explains Dirac | **Your call** | True. One clause, pointing to Fig. 2. |

## F. Fig. 4, secondaries (e-mail of 2026-12-08)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| F1 | Right panel: say the scalar couples to ν_τ, as Fig. 5 does | Fig. 4's panel title lacks it; Fig. 5's says "(coupled to ν_τ)" | **Adopt** | A consistency fix (figure edit). |
| F2 | "The area under each curve is the number of neutrinos per process" is ambiguous: are the channels normalized on their own or weighted by their share of the rate? | Each curve is normalized on its own, to the neutrinos that one interaction of that channel returns; not weighted by rate (analysis/secondary_spectra.py l.5-7, 37, 70) | **Adapt** | Clarify: "...the number of neutrinos that one such interaction returns". |
| F3 | Say the arrows at x = 1 are schematic and conserve the energy only approximately | The in-figure label says "...keeping its energy"; the caption says they return one neutrino at x = 1 | **Decline** | Already explained in the figure. In the transport, these scatterings do keep the energy. |
| F4 | "decays also produce antineutrinos": say for Majorana neutrinos | All three examples are Majorana (Sec. II: L_e − L_α and the dark portal are Majorana; the right panel says Majorana) | **Adopt** | True and precise: with Dirac neutrinos the flipped daughter is sterile (l.185). |
| F5 | His full caption | — | **Decline as a whole** | It drops "Decays and absorption shift the flux to lower energies". Its points are covered by F1–F4. |

## G. Fig. 5, mean free paths (e-mail of 2026-12-08)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| G1 | y axis "Mean free path" → "Interaction and decay lengths", since decays are included | y axis "Mean free path at z = 0, c/Γ [Mpc]" | **Your call** (low priority) | "Decay length" is the standard term for c/Γ of a decay. But "mean free path" runs through the paper (title of Fig. 5, App. F subsection, text), so the change would ripple. |
| G2 | Say c/H_0 is only a reference, not a substitute for the full transport | The line is labeled "Hubble length, c/H_0"; the title says "at z = 0" | **Decline** | It would be an apologetic disclaimer; the paper does compute the full transport. |
| G3 | Tie the 1.5 PeV and 60 TeV thresholds to the examples and to z = 0 | The caption title: "...at z = 0, for the examples of Fig. 4" | **Decline** | Already done. |

## H. Sec. VI, Summary (e-mail of 2026-12-07 23:28)

| # | Suggestion | Status now | Verdict | Why |
|---|---|---|---|---|
| H1 | Explain why the earlier estimate differs, in both directions, and that IceCube's data contribute | The bold sentence gives only "up to 10^10"; the reasons are in Sec. I (l.158) and Sec. V.5 | **Adapt** (your call) | A fresh reader of the Summary gets no reason. One sentence would fix that: too strong above ~10^-24 eV, mostly because the potential acts after the oscillations average out; too weak below, because the decays and the scatterings on the relics are left out; the data account for 1.1–1.6 of the orders of magnitude. His "11.5" is outdated. |
| H2 | Add the interplay of decays and scatterings, which deepens the depletion | In Sec. III (l.574-578), not in the Summary | **Adopt** (adapted) | A physics result of the full transport that supports the bold message. One sentence. |
| H3 | "nominal local significance below 3σ" | Summary: "strongest preference ... is below 3σ"; Sec. IV defines Z ≃ √q0 at fixed M | **Adopt** (one word) | Z at the best mass is a local significance; saying so pre-empts a referee. Put "local" in Sec. IV's definition, and optionally in the Summary. |
| H4a | Limitation: normal ordering assumed; inverted ordering changes the limits | Sec. III (l.412-437): inverted ordering tightens the limits set by decays by about an order of magnitude and merges two resonances | **Your call** | Your rule (2026-11-28) keeps method caveats out of the Summary. But the Summary already has an assumptions paragraph (mixing, relic density, source composition), and this one changes limits by ~10×. If kept, add one clause there. |
| H4b | Limitation: matter at the sources may change the initial states | Not in the paper, not estimated | **Decline** | An unquantified caveat reads as a weakness; we have no estimate of its size. |
| H4c | Limitation: overlap of the flavor and spectrum data; no correlations between bins | Already in Sec. IV (l.766-770), with the overlap fractions | **Decline** | Already in the method section, where your rule puts it. |
| H5 | Stronger closing: the framework extends to other scenarios; this matters more with future telescopes | The current closing already says the calculation applies to any new physics that changes propagation | **Decline** | It would repeat the closing and the bold sentence. |

## His decisions (2026-12-09, from the artifact's database and two follow-up questions)

- **Go:** 1 preprint; 5 title with a colon; 8 future-telescope factor in the abstract; 9 abstract wording ("but don't oversell"); 11 Fig. 1: REMOVE the zoom text; 12 Fig. 1: potentials only for L_e − L_α; 13 Fig. 1: add that the coupling sets how strongly the processes act; 14 Fig. 2: "ν_L ↔ ν_R" (both directions are in the transport: dirac_sterile "track" in every config); 15 Fig. 2: Majorana clause adapted; 16 Fig. 2: left-chiral currents and α = μ, τ; 18 Fig. 3: one caption sentence saying (h) is a vertex, not a process (label unchanged); 19 Fig. 3: interferences; 20 Fig. 3: Dirac processes; 21 Fig. 4: "coupled to ν_τ"; 22 Fig. 4: normalization per interaction; 24 Fig. 4: antineutrinos for Majorana; 26 "decay length", carefully and consistently everywhere in the paper; 29 Summary: why the earlier estimate differs; 30 Summary: the decay–scattering cycle; 31 "local" significance; 32 Summary: normal ordering; 34 Summary: data overlap ("don't make a fuss"); 35 Summary: stronger closing.
- **No-go:** 6 his abstract as a whole ("we'll revisit the abstract later; parts may be ok"); 17; 23; 25; 27; 28; 33.
- **No change needed:** 7 (the abstract already says "with all three acting together").
