# Main-text audit: what to cut or condense (2026-12-09)

This audit reads `paper/main.tex` (his version of 2026-12-09, ~18:00), Secs. I–VI. It applies the /paper-writing rules: no figure read-back, no numbers that a float shows, no implementation details or internal checks, no repeats of other sections, every sentence must earn its place. Each item says what the change would lose. Line numbers are those of `main.tex`. Nothing has been changed yet.

Kinds:
- **NUM**: overly numerical.
- **FIG**: reads back a figure or caption.
- **IMPL**: an implementation detail or internal check.
- **REP**: repeats text that sits elsewhere.
- **DET**: an insignificant detail.

Proposals:
- **Cut**: delete the text.
- **Condense**: say the same in fewer words.
- **Move**: send it to an appendix.

## Sec. I, Introduction

| # | Line | Kind | Text now | Proposal | Lost |
|---|---|---|---|---|---|
| 1 | 165 | NUM | "Below $10^{-24}$ eV for $L_e-L_\mu$ and $10^{-19}$ eV for $L_e-L_\tau$, our limits are stronger than every existing bound except the cosmological one on the neutrino lifetime." | Condense: "At the lightest masses, only the CMB bound on the neutrino lifetime is stronger." | The two masses, which are in Sec. V and the Summary. |
| 2 | 171–172 | NUM | The forecast exceptions with their ranges (2.4 to 10–40 MeV; $10^{-20}$ to $10^{-18}$ eV) | Condense: "The forecasts would go beyond them only in narrow ranges: for the scalar with Majorana neutrinos at MeV masses, and for $L_e - L_\alpha$ if the sources were known to emit pion-decay neutrinos." | The ranges (the Summary and Sec. V keep them). The rules say no estimates in the introduction. |

## Sec. II, New light mediators

| # | Line | Kind | Text now | Proposal | Lost |
|---|---|---|---|---|---|
| 3 | 197–198 | REP | "For Majorana neutrinos, the vertex of a scalar joins two neutrinos. For Dirac neutrinos, it turns a left-handed neutrino into a right-handed one." | Cut | Nothing: the caption and the $\nu_L \leftrightarrow \nu_R$ label say it. |
| 4 | 250 | REP, DET | "Earlier works … computed this potential where the neutrinos are detected, at IceCube (with the cosmological part averaged over the redshifts of the sources), and used that value along the whole trip." | Condense: "Earlier works used its value at the detector along the whole trip~\cite{…}." | The parenthesis on redshift averaging. The method is already in Sec. I (l.140). |
| 5 | 273–279 | NUM, DET | $Z$–$Z_D$ mixing: the mixing-angle formula, $v_H$, $v_\varphi$, top Yukawa $\leq\sqrt{4\pi}$, 246 GeV, $v_\varphi/v_H \le 3.4$, "$10^4$–$10^{16}$ times" (7 sentences) | Condense to 2–3 sentences: "In the model of Ref. […], $Z_D$ also mixes with the $Z$, which lets matter source a potential. Keeping the top Yukawa coupling perturbative bounds this mixing far below what present data could detect, so we set it to zero." Move the derivation to App. H. | The derivation, from the main text only. |
| 6 | 303–305 | DET | Dirac relics keep their helicity; at rest an equal mix, relativistic almost purely left-handed; rates depend on the mix (3 sentences) | Condense to 1: "Dirac relics keep the helicity they had at decoupling, which changes the collision rates (Appendix C)." | The rest-versus-relativistic contrast (in App. C). |
| 7 | 307–312 | DET | Classical scalar field from the relics, clumping, structure formation (6 sentences) | Condense to 2: "The relics also source a classical scalar field, which shifts the neutrino masses in proportion to $(g/M)^2$ and, where it matters, makes them clump. Our transport assumes a uniform relic gas, so we leave out those masses and couplings (Sec. IV)." | Why both neutrinos and antineutrinos source it, and the remark on structure formation. |
| 8 | 314–318 | DET | Electroweak invariance, $(LH)(LH)\phi$, which bounds apply (5 sentences) | Condense to 3 | Some wording; the logic stays. |
| 9 | 325 | NUM | "For $M = 10$ MeV and a nearly massless $\nu_1$, it falls at 1.0 and 5.8 PeV, on the two heavier relics." | Cut, or keep without the second number | A concrete example; the formula above gives it. |
| 10 | 334–336 | NUM, FIG | CMB bound "excludes values of this ratio above about $10^{-9}$ eV$^{-1}$"; dark portal $10^{-8.5}$ | Cut the two numbers; keep "the decay rates grow with $g/M$" | The numbers, which the dotted lines in Figs. 12–15 show. |
| 11 | 352 | NUM, FIG | "this happens above $g' = 10^{1.76}\,M/{\rm eV}$" | Cut | The number, which the hatched region shows. |

## Sec. III, Neutrino propagation

| # | Line | Kind | Text now | Proposal | Lost |
|---|---|---|---|---|---|
| 12 | 374 | DET | The explicit map of $\nu_{1,2,3}$ and $\bar\nu_{1,2,3}$ to flavors for $L_e - L_\mu$ | Cut; l.373 says "nearly flavor states" | The explicit map. Sec. III.9 needs only "each mass state turns into one flavor state". |
| 13 | 380–381 | DET | Pion decay chains written out | Condense: "Both make charged pions, whose decay chains give…" | Textbook content. |
| 14 | 386–387 | NUM | Star-formation exponents 3.4, −0.3, −3.5, and the "<2%" for $z > 4$ | Condense: "…a comoving density that tracks the star-formation rate~\cite{Yuksel}; sources beyond $z = 4$ would add less than 2% to the flux." Move the exponents to Table params. | The exponents, from the main text only. |
| 15 | 416–418 | NUM | NuFIT $\Delta\chi^2 = 5.9$ and 1.5; DESI 0.1 and 0.064 eV | Condense: "Global fits to oscillation data and cosmology both prefer normal ordering~\cite{…}." | The numbers. |
| 16 | 426 | NUM | "Eg, for pion-decay sources, (0.33, 0.34, 0.33) → (0.32, 0.34, 0.34)" | Cut | The example; l.425 says "barely changes it". |
| 17 | 429 | NUM, REP | "(0.68, 0.11, 0.21) … (0.02, 0.54, 0.44)" | Condense: "…that of $\nu_1$, rich in $\nu_e$, in normal ordering, and that of $\nu_3$, poor in $\nu_e$, in inverted ordering." | The numbers; (0.68, 0.11, 0.21) appears again at l.676. |
| 18 | 433–436 | DET | Why inverted ordering tightens the decay limits (4 sentences) | Condense to 2 | Some steps of the reasoning. |
| 19 | 452–453 | NUM | $H(z)$, with $H_0 = 67.4$, $\Omega_{\rm m} = 0.315$, $\Omega_\Lambda = 0.685$ | Condense: "…with the Planck $\Lambda$CDM cosmology~\cite{Planck}". Move the values to Table params. | The values, from the main text only. |
| 20 | 558–559 | DET | "The coupling combines … coherently. Eg, in vacuum, $W = U$, so a vector with $G = g\,\mathbf{1}$ absorbs mass state $j$ only on relic $j$." | Cut, or move to App. A | An illustration. |
| 21 | 564 | NUM | "widens by a fraction of order the relic's speed, about $3T_{\nu,0}(1+z)/m_r$" | Condense: "…widens each resonance by about the relic's speed" | The formula (in App. C). |
| 22 | 568–570 | DET | Secondary spectra $3E^2/E'^3$, $3(E'-E)^2/E'^3$, $1/E'$ | Move to App. B | The formulas, from the main text only. |
| 23 | 577–581 | REP | The decay–scattering cycle (5 sentences) | Condense to 2 | Nothing; the Summary also states it. |
| 24 | 585 | FIG | "A decay returns one neutrino, with half of the energy on average; more than half of the daughters flip their helicity…" | Cut the numbers; keep that daughters can be antineutrinos | The numbers, which Fig. 4 shows. |
| 25 | 591–592 | FIG, REP | "For $L_e - L_\mu$, the heavier states decay within a small fraction of the trip… For the dark portal, $\nu_3$ also decays within the trip, but $\nu_2$ survives…" | Cut; keep l.593, which explains why $\nu_2$ survives | A read-back of Fig. 5 and its caption. |
| 26 | 599 | NUM, IMPL | "for the masses and couplings that we checked, the oscillations are faster than the change of the eigenstates by at least $10^5$" | Condense: "This potential also changes slowly, so each neutrino stays in its eigenstate as it crosses the Galaxy." | The check's number. |
| 27 | 617–620 | NUM, IMPL | Neglect of the Standard-Model potential ($3.3\times10^{-3}$ at 1 TeV); Glashow resonance $3\times10^{-4}$; $\nu_\tau$ regeneration 10% | Move the justification and its numbers to App. B; keep one clause | Main-text numbers only. |
| 28 | 624–627 | IMPL | Relic collisions and vacuum decays over 1 AU left out ($10^{-15}$) (4 sentences) | Condense to 1: "Over the last AU, collisions with the relics and decays in vacuum are negligible." | The $10^{-15}$. |
| 29 | 642–643 | NUM, FIG | "about 10 kpc from the Sun; … within about 2000 AU"; "11–19 orders of magnitude" | Condense: keep where the ratio crosses 1 in words; "by many orders of magnitude" | The numbers, which Fig. 6 shows. |
| 30 | 647–649 | FIG | Read-back of Fig. 7 (which model acts where; "the share of $\nu_\tau$ doubles") | Condense to the $L_e - L_\mu$ mechanism (l.648) | The read-back. |
| 31 | 653–655 | FIG, NUM | "They remove nearly all of the $\nu_\mu$ at 10 TeV, more than half below about 200 TeV, and less than a fifth above 1 PeV"; "above about 70 TeV" | Cut the numbers; keep the reason (time dilation) | A read-back of Fig. 8. |
| 32 | 676 | NUM, REP | $\nu_1$ content (0.68, 0.11, 0.21) | Cut the vector; keep "rich in $\nu_e$" | A repeat of l.429. |
| 33 | 679–683 | FIG, NUM | Secret interactions: "above about 100 TeV", "two to three times lower", "relics at rest barely changes this flux (dotted line)" | Condense to 2 sentences | Some read-back of Fig. 9. |

## Sec. IV, Data and statistical methods

| # | Line | Kind | Text now | Proposal | Lost |
|---|---|---|---|---|---|
| 34 | 765–767 | IMPL, NUM | "To test it, we fit … In this fit, $\Phi_{\rm astro}$ is $0.9\sigma$ lower and $\gamma$ is $1.2\sigma$ higher…" | Condense: "Refitting Eq. (bpl) this way reproduces IceCube's fit within about $1\sigma$." | The two σ values. |
| 35 | 769–776 | DET | Correlations, the shared events (51%, 37%), why no joint fit (8 sentences) | Condense to 3 | The detailed reason a joint fit is impossible. |
| 36 | 798–803 | IMPL, NUM | South Pole flux for every site; the declination-reversal check ($\Delta\chi^2 < 10^{-3}$) | Condense to 1 sentence, or move to App. B | The check's detail. |
| 37 | 806–810 | IMPL | IceCube's event samples for Fig. 10: release names, 11.6 yr, 79/86 strings, smearing | Condense to 2 sentences | Data-release detail (cited). |
| 38 | 828–831 | FIG, NUM, IMPL | "remove about 80% of the astrophysical tracks … about half of the … cascades"; "above 10–40 TeV"; "raises the change in their $\chi^2$ by about 30%" | Cut the numbers and the binning check | A read-back of Fig. 10 and an internal check. |
| 39 | 836 | REP | "We let $\gamma$ vary from 2 to 3 and $\gamma_{\rm low}$ from 0.5 to 2.5" | Cut (Table params lists the ranges); keep "no steeper than $E^{-3}$" if wanted | Nothing. |
| 40 | 848–851 | IMPL, NUM | Mixing check "on an earlier version of our fits", 0.18 in $\chi^2$, 3% in coupling | Condense: "Letting the mixing parameters vary within their uncertainties shifts our limits by a few percent in coupling." | The internal-check details and "earlier version". |
| 41 | 859–861 | REP | The detector parameters per telescope | Cut (Table nuisances lists them) | Nothing. |
| 42 | 910–914 | DET | The thin band in the fitted-composition fits (5 sentences) | Condense to 2–3 | Some explanation. |

## Sec. V, Results

| # | Line | Kind | Text now | Proposal | Lost |
|---|---|---|---|---|---|
| 43 | 951 | NUM, FIG | "up to about 1 eV for $L_e-L_\mu$ and 10 eV for $L_e-L_\tau$, and the projected ones up to about 100 eV" | Condense: "…strengthen the limits up to eV masses" | The three numbers (Fig. 12 shows them). |
| 44 | 960–964 | REP | Forecast paragraph (30 times; factor 2–70; 2–4; $g^4$ and 1.8; three orders) | Condense to 3 sentences: keep the $g^4$ insight and the resonance gain | The numbers repeated in the Summary. |
| 45 | 975–976 | NUM | "from $10^{-27}$ eV up"; "Below $10^{-27}$ eV" | Condense | Two masses. |
| 46 | 982–985 | REP | The earlier estimate beat the bounds from $10^{-21}$ to $10^{-10}$ eV; "Hence, contrary to …" restates the bold sentence l.981 | Merge with l.981; cut l.984 | A repeat within the subsection. |
| 47 | 1057 | NUM | "from 1 keV to 0.6 MeV for $\nu_\tau$ and to 1.2 MeV for all flavors, and in some of the dips up to 4.2 MeV" | Condense: "from 1 keV to about 1 MeV, and in some of the dips up to a few MeV" | The per-flavor numbers (Fig. 14 shows them). |
| 48 | 1059 | DET | The parenthesis "(1.3 MeV if strong neutrino self-interactions change the baryon density…)" | Cut, or move to App. H | A cosmology caveat (in App. H). |
| 49 | 1061 | NUM | "10, 13, 18, and 42 MeV for $\nu_e$, all flavors, $\nu_\mu$, and $\nu_\tau$" | Condense: "up to 10–40 MeV, depending on the flavor" | The per-flavor values. |
| 50 | 1083 | DET | "except for the scalar below 1 neV, where we set none" | Cut | A detail visible in Fig. 14. |
| 51 | 1084–1085 | DET | "six years", "7.5 years", "single relic mass of 0.1 eV" | Keep (they define the earlier works) or trim the exposures | Exposure detail. |

## Sec. VI, Summary

Just rewritten with you; nothing further.

## Not flagged

Paragraphs that a "Figure X shows…" rule requires (e.g., l.200's list of the panels of Fig. 3), definitions used later, and the statistics, which follow his statistics rules.

## His decisions (2026-12-09, from the page's database)

- **Go (48):** 1, 2, 4–12, 14–19, 21–51.
- **No-go (3):** 3, 13, 20.
- **Notes:**
  - 18: "But don't make it hard to follow".
  - 21: "Condense if the formula is in App. C".
  - 25: "But if it is not clear why only nu2 is mentioned, then it's a no-go".
  - 36: "Condense to one sentence, any important detail goes to App. B".
  - 39: "Yes, wanted" (keep "no steeper than E^-3").
