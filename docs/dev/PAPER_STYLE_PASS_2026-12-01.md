# Clarity and style pass of paper/main.tex, 2026-12-01

His request (2026-12-01): "Do it yourself, slowly, and section by section" -- unclear or awkward text, deviations
from /paper-writing, unnecessary implementation detail. Text: main.tex at e55f0d9. Nothing applied until his word.

Applied 2026-12-01 night (his "Apply the rest"; S10: Farzan removed; S27: HEALPix kept with its 7-degree pixels; S25: both citations dropped, his "Yes, drop them"). Each item: where, the rule or problem, the proposed text (```tex, naming the text it replaces). Facts are not
changed by any item unless said; each rewrite carries only claims already in the paper (fact-checked in
docs/dev/PAPER_FACT_CHECK_2026-12-01.md).

Paragraph shape (Part II.A: about 4 sentences, 90-150 words): 20 of 136 paragraphs exceed 6 sentences or 170
words (lines 90, 149, 217, 236, 245, 269, 312, 356, 406, 574, 598, 681, 753, 793, 802, 819, 831, 930, 1150, 1207).
Splits are proposed below only where the paragraph carries two jobs.

## Abstract and Sec. I

**S1 (l. 92, 138). The neutrinos do not cross the Sun.** Sec. III and Fig. 7 follow "a path past the Sun".
Replaces "from their sources through the Universe, the Milky Way, the Sun, and the Earth, with the three acting together.":
```tex
from their sources through the Universe and the Milky Way, past the Sun, and through the Earth, with the three acting together.
```
Replaces "along their whole trip, through the Universe, the Milky Way, the Sun, and the Earth, with the potential":
```tex
along their whole trip, through the Universe and the Milky Way, past the Sun, and through the Earth, with the potential
```

**S2 (l. 94-96, 154, 889). "Limits on L_e - L_mu below 10^-24 eV" leaves the mass implicit;** a reader meeting it in
the abstract cannot tell that 10^-24 eV is the mediator's mass. Also, alpha is not defined in the abstract.
Replaces the abstract's sentences "For $L_e - L_\alpha$, an earlier estimate ..." through "... from 1~keV to 4~MeV.":
```tex
For $L_e - L_\mu$ and $L_e - L_\tau$, an earlier estimate that applied the potential at the detector along the whole trip misplaces the limits by up to 11.5 orders of magnitude in the coupling, in both directions.
Fitting IceCube's flavor composition and spectrum, we find limits at 95\%~C.L.\ on the coupling of the $L_e - L_\mu$ boson lighter than $10^{-24}$~eV and of the $L_e - L_\tau$ boson lighter than $10^{-22}$~eV that only the cosmological bound on the neutrino lifetime surpasses.
For a scalar coupled to $\nu_\tau$, with a mass from 1~keV to 4~MeV, our limits surpass laboratory bounds.
```
Replaces, in Sec. I, "our limits on $L_e - L_\mu$ below $10^{-24}$~eV and on $L_e - L_\tau$ below $10^{-22}$~eV are stronger":
```tex
our limits on the coupling of the $L_e - L_\mu$ boson lighter than $10^{-24}$~eV and of the $L_e - L_\tau$ boson lighter than $10^{-22}$~eV are stronger
```
Replaces, in the Summary's bold sentence, "limit $L_e - L_\mu$ below $10^{-24}$~eV and $L_e - L_\tau$ below $10^{-22}$~eV":
```tex
limit the $L_e - L_\mu$ boson lighter than $10^{-24}$~eV and the $L_e - L_\tau$ boson lighter than $10^{-22}$~eV
```

**S3 (l. 149-157). One paragraph, two jobs (9 sentences, 191 words):** why the whole trip matters for L_e - L_alpha,
then the limits. Split before "With today's IceCube data", giving 5 + 4 sentences. In the first part, "On the real
trip" (colloquial) becomes "Along the whole trip". Replaces "On the real trip, the potential acts":
```tex
Along the whole trip, the potential acts
```

## Sec. II

**S4 (l. 173). "The latter two ... act through decays and through collisions with relic neutrinos"** reads as if
L_e - L_alpha did not; Fig. 3 and Sec. III give decays and collisions to all three. Replaces "The latter two do not
couple to ordinary matter; they act through decays and through collisions with relic neutrinos.":
```tex
All three act through neutrino decays and through collisions with relic neutrinos.
The latter two do not couple to ordinary matter, so only the first also acts through a potential.
```

**S5 (l. 220). "vacuum values"** is a loose paraphrase of the standard term. Replaces "the vacuum values of the Higgs
doublets":
```tex
the vacuum expectation values of the Higgs doublets
```

**S6 (l. 217-224). One paragraph, two jobs (8 sentences, 196 words):** the coupling used, then the Z mixing and
why we drop it. Split before "In the model of Ref.~\cite{Jana:2026pwx}".

**S7 (l. 250). "move neutrinos between states":** the states are not defined until Sec. III. Replaces "move
neutrinos between states":
```tex
move neutrinos from one mass state to another
```

**S8 (l. 256). Three parentheticals in one sentence** (my edit today added the third). Replaces the sentence "With
our decay rates, this bound excludes ... (see also Ref.~\cite{Dror:2020fbh}).":
```tex
With our decay rates, this bound excludes the vectors of $L_e - L_\alpha$ and of the dark portal whose coupling over mass, $g'/M$ or $g_D |U_{\alpha 4}|^2/M$, exceeds about $10^{-9}$~eV$^{-1}$ wherever a decay is open, that is, below a few hundredths of an eV (see also Ref.~\cite{Dror:2020fbh}).
For the dark portal coupled to $\nu_e$, the bound lies at $10^{-8.5}$~eV$^{-1}$.
```

**S9 (l. 272). "this excludes g' > ..."**: perturbative unitarity does not exclude couplings; it fails there, and the
next sentences treat it so ("We mark this region ... draw no conclusions"). Replaces "For $L_e - L_\mu$, this excludes
$g' > 10^{1.76}\, M/{\rm eV}$ when the lightest neutrino is nearly massless.":
```tex
For $L_e - L_\mu$, it fails above the line $g' = 10^{1.76}\, M/{\rm eV}$ when the lightest neutrino is nearly massless.
```

## Sec. III

**S10 (l. 300). Farzan:2008eg is cited here,** in both your Overleaf copy of today and the repo. On 2026-11-29 you
removed it from Sec. III.1 ("it doesn't fit there"); it came back in a later version. Keep or remove? (No text
proposed: your call.)

**S11 (l. 312-322). One paragraph, three jobs (11 sentences, 191 words):** how sources make neutrinos and their
composition; where the sources are; how the composition and xi enter. Split before "The extragalactic sources lie at
redshifts up to $z = 4$".

**S12 (l. 401-414). One paragraph, three jobs (10 sentences, 226 words):** the absorption rate; the thermal motion of
the relics; the secondaries. Split before "We average $\Gamma_r$" and before "Each absorption of a neutrino of energy
$E'$".

## Sec. IV

**S14 (l. 542). "Fitting IceCube's broken power law to segments computed our way"** is cryptic: the reader must
rebuild what "our way" is. What was done (docs/dev/AUDIT_2026-11-08_report.md, A6): IceCube's broken power law
fitted to its segments, each compared with our counterpart, gives a normalization of 1.615 against 1.77 and an index
above the break of 2.82 against 2.735. Replaces the sentence:
```tex
If we fit IceCube's broken power law to the segments, compared with each as we compare our flux, its normalization comes out $0.9\sigma$ lower and its index above the break $1.2\sigma$ higher than in IceCube's own fit.
```

**S15 (Table II, l. 557). "without IC59"**: an internal name that the reader does not know. Replaces "Northern-sky
tracks, without IC59":
```tex
Northern-sky tracks, without the 59-string configuration
```

**S16 (l. 579). A sentence that starts with math after a colon** ("as for a site at the North Pole: $\Delta\chi^2$
changed"). Replaces "we reversed the declination bands of all the other sites, as for a site at the North Pole:
$\Delta\chi^2$ changed by less than $10^{-3}$.":
```tex
we reversed the declination bands of all the other sites, as for a site at the North Pole, and found that $\Delta\chi^2$ changed by less than $10^{-3}$.
```

**S17 (l. 586). IceTracks-DR2 "with 11.6~yr of data"**: the release holds 13.6 yr; we use the 79- and 86-string
configurations (analysis/events.py). Replaces "we use IceCube's release IceTracks-DR2, with 11.6~yr of data~\cite{IceCube:IceTracksDR2},":
```tex
we use the 11.6~yr of data that IceCube's release IceTracks-DR2~\cite{IceCube:IceTracksDR2} holds for its 79- and 86-string configurations,
```

**S18 (l. 652-655). Implementation detail for an illustration.** Since the second data set left the paper, the
event samples serve only Fig. 10, where the backgrounds are held at their best fit (Sec. V says so). The sentence on how their
uncertainties enter (six regions of Barr's phase space, the cosmic-ray index, the prompt normalization, per-
configuration normalizations) does not affect anything the paper shows. Replaces the two sentences "For IceCube's
through-going tracks, ..." through "... each with a normalization within its prior.":
```tex
For IceCube's through-going tracks, the background is atmospheric neutrinos, conventional and prompt, which we compute with MCEq~\cite{Fedynitch:2015zma}, using the hadronic interaction model SIBYLL-2.3d~\cite{Riehn:2019jet} and the cosmic-ray flux H3a~\cite{Gaisser:2011klf}.
For the MESE events, we take the atmospheric neutrinos and muons of the release.
```
(Barr:2006it stays cited in Table III's caption.)

**S19 (l. 663). "with a monotone cubic"**: interpolation method, an implementation detail (Part II.E). Replaces "We
place the edge of the excluded region by interpolating $\Delta\chi^2$ in $\log_{10} g$ with a monotone cubic.":
```tex
We place the edge of the excluded region by interpolating $\Delta\chi^2$ between the couplings that we compute.
```

**S20 (l. 681-692). Coverage: one paragraph of 12 sentences, 291 words,** with an implementation aside. Split before
"If the threshold of 3.84 held exactly". Replaces "We fit the pseudo-data as the real data, scan of the lightest mass
included, and read the limit in the same way (starting each fit from sixteen additional points, so that none stops
short of its minimum).":
```tex
We fit the pseudo-data, and read their limits, as we do the real data.
```
Replaces the awkward "To gauge by how much, we find the threshold that $\Delta\chi^2$ at the true coupling exceeds in
only 5\% of those pseudo-experiments, 6.7.":
```tex
In these pseudo-experiments, $\Delta\chi^2$ at the true coupling exceeds 6.7 in only 5\% of cases, as it would exceed 3.84 if Wilks's theorem held.
```

## Sec. V

**S21 (l. 706-707). "Without decays, it turns each mass state into one flavor state, which keeps the composition
near the standard one"** leaves the reader to work out why. The reason: from pion-decay sources the three mass
states arrive in nearly equal numbers, 0.30, 0.39 and 0.31 (NuFIT 6.1 angles of our configurations), so whichever
flavor each becomes, the shares stay near one third. Replaces the sentence:
```tex
Without decays, it turns each mass state into one flavor state; since the three mass states arrive in nearly equal numbers, the composition stays near the standard one.
```

**S22 (l. 733). Mid-sentence "thus"** (Part II.B). Replaces "The figure thus shows the size of each effect against
the errors of the data.":
```tex
Thus, the figure shows the size of each effect against the errors of the data.
```

**S23 (l. 747, Fig. 10 caption). A sentence that starts with math.** Replaces "$L_e - L_\mu$ and the dark portal
remove mostly tracks;":
```tex
The examples of $L_e - L_\mu$ and of the dark portal remove mostly tracks;
```

**S24 (l. 753-763). One paragraph, two jobs (11 sentences, 241 words):** what sets our limits, then how they compare
with the existing bounds. Split before "The existing bounds~\cite{Bauer:2018onh, ...} are stronger than ours at most
masses."

**S25 (l. 760). Sabti:2019mhn and Wise:2018rnb are cited as "existing bounds"** but are neither drawn in Fig. 11 nor
listed in Table F.1, whose caption the figure points to. Either drop the two citations from this sentence or add
them to Table F.1 as bounds not drawn. Your call (no text proposed).

## Sec. VI (Summary)

No item. The limitations paragraph went in with your section approvals of 2026-11-28 (0d1bfcf); the fixes of the
fact check are already applied.

## Appendices

**S26 (App. B, l. 986). "It is then as forward as one that leaves the relic in its state"** is awkward and "It"
has no clear referent. Replaces "It is then as forward as one that leaves the relic in its state, since":
```tex
Such a scattering is still forward, like one that leaves the relic in its state, since
```

**S27 (App. B, l. 1064 and 1066). Implementation detail, candidates to cut** (Part II.E; your 2026-11-22 order to
remove internal implementation): "Since the transport is linear in its sources, we solve it once for each population
of sources and at a few values of each spectral index, and interpolate between them in the fits." (how the fits are
sped up) and "We compute the flux in 768 directions, the pixels of HEALPix with $N_{\rm side} = 8$~\cite{Gorski:2004by}."
(sky pixels). Neither changes what the reader needs to judge the limits; the error budget in l. 1063 stays. Cutting
the second removes the only citation of Gorski:2004by. Your call.

**S28 (App. D, l. 1159). "At smaller masses, they occur together only at couplings two to four orders of magnitude
above our limits" is stale after today's dark-portal extension.** Recomputed today with the region's approximate
boundary, g ~ 2e-9 eV / M (decision-B map, log 2026-11-07), against today's and the projected edges at 1e-5 to 1e-3
eV: the region starts 1.0 to 7.0 decades above the edges (today's dark portal on nu_mu at 1e-3 eV: 1.0; L_e - L_mu:
1.5). The map's own code was not rerun. Replaces the sentence:
```tex
At smaller masses, they occur together only at couplings at least ten times above our limits.
```

**S29 (App. E, l. 1177). "For secret interactions at every mass, ... the potential is negligible"** contradicts
Table I: the scalar's potential is not modeled (we leave out the region where it matters), and the dark portal has
none at all. Replaces "For secret interactions at every mass, and for the dark portal and $L_e - L_\alpha$ above
1~keV, the potential is negligible.":
```tex
The dark portal sources no potential.
The potentials of $L_e - L_\alpha$ above 1~keV and of secret interactions, outside the regions that we leave out, are negligible (Table~\ref{tab:terms}).
```

## Not proposed (checked, kept)

- Short repeats of one concept across sections (Majorana scalar vertex in Sec. II, Fig. 2 and App. A; a vector's
  three helicities in Sec. III and App. D; decays conserving the number of neutrinos in Apps. B and D): concepts,
  not passages.
- Long paragraphs that carry one job: Sec. III's transport terms (l. 356), Sec. IV's mixing (l. 598), Sec. V's
  "Which processes" (l. 793), preference (l. 802) and comparison with earlier work (l. 831), App. A (l. 930), App. D
  (l. 1150), App. E (l. 1207).
- MCEq, SIBYLL-2.3d and H3a (Sec. IV): physics inputs with citations, not tool details.
- The limitations paragraph of the Summary: in with your approvals of 2026-11-28.
