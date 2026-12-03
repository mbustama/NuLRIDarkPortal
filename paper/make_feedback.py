"""Build paper/main_feedback.tex from paper/main.tex: the co-authors' feedback edits in color, tagged by question,
with a front page of their questions. main.tex is read only."""
src = open("main.tex").read()
t = src

def rep(old, new):
    global t
    assert t.count(old) == 1, ("not unique/found", old[:80])
    t = t.replace(old, new)

M = lambda n, s: r"\leavevmode\fbtag{mariia}{M" + n + r"}{\color{mariia}" + s + "}"
S = lambda n, s: r"\leavevmode\fbtag{sudipta}{" + n + r"}{\color{sudipta}" + s + "}"

# ---- preamble: colors, tag macro
rep(r"""\definecolor{darkgreen}{rgb}{0,0.5,0}
""", r"""\definecolor{darkgreen}{rgb}{0,0.5,0}
\definecolor{mariia}{rgb}{0.0,0.55,0.15}
\definecolor{sudipta}{rgb}{0.92,0.42,0.0}
\newcommand{\fbinline}[2]{\textcolor{#1}{\textbf{[#2]}}}
\setlength{\marginparwidth}{0.95cm}
\setlength{\marginparsep}{0.75cm}
% Margin notes as zero-width boxes placed by their saved x position (zref-savepos): no float and no paragraph,
% so lineno numbers no extra line and the text breaks exactly as in main.tex. Left-column notes end 0.95 cm from
% the page's left edge (left of the line numbers); right-column notes start 1.55 cm from its right edge.
\usepackage{zref-savepos}
\newcounter{fbn}
\newcommand{\fbbox}[2]{\hbox{\scriptsize\textcolor{#1}{\textbf{[#2]}}}}
\newcommand{\fbplace}[1]{\stepcounter{fbn}\zsaveposx{fbn\arabic{fbn}}%
  \ifnum\zposx{fbn\arabic{fbn}}<\numexpr\paperwidth/2\relax
    \rlap{\kern\numexpr\number\dimexpr0.95cm\relax-\zposx{fbn\arabic{fbn}}\relax sp\llap{\smash{#1}}}%
  \else
    \rlap{\kern\numexpr\number\dimexpr\paperwidth-1.55cm\relax-\zposx{fbn\arabic{fbn}}\relax sp\smash{#1}}%
  \fi}
\newcommand{\fbtag}[2]{\fbplace{\fbbox{#1}{#2}}}
\newcommand{\fbtagtwo}[4]{\fbplace{\vtop{\fbbox{#1}{#2}\fbbox{#3}{#4}}}}
\newcommand{\fbpending}[2]{\fbplace{\vtop{\fbbox{#1}{#2}\hbox{\scriptsize\textcolor{#1}{\textit{pending}}}}}}
""")

# ---- front page
front = r"""\begin{document}

\onecolumngrid
\nolinenumbers
\thispagestyle{empty}
\begin{center}
{\Large\bfseries Edits in response to feedback}\\[4pt]
{\small Draft of 2026-12-03. Edits in reply to Mariia are in \textcolor{mariia}{\textbf{green}}, those in reply to Sudipta in \textcolor{sudipta}{\textbf{orange}}. The margin next to each edit gives the number of the comment that it answers, e.g., \fbinline{mariia}{M1} or \fbinline{sudipta}{S2}. Line numbers in the comments refer to the draft that they read.}
\end{center}
\vspace{4pt}

\noindent\textbf{\textcolor{mariia}{Mariia}}
\begin{enumerate}\itemsep 4pt
\item[\textbf{M1.}] Is Eq.~(11) valid for Majorana neutrinos too, as far as the transition matrix is concerned? Also, where does the factor 1/2 come from? If the 1/2 is meant as a chirality coefficient, it differs between vertices, neutrino nature and background regimes, so it may be easier to include it via a scenario-dependent factor in the definition of $\Gamma_r$.\par\smallskip\textbf{Reply.} As written, Eq.~(11) gave the rate for a vector mediator with Majorana neutrinos, which is what we use for $L_e - L_\alpha$, the dark portal, and the Majorana vector of secret interactions. The 1/2 is the chirality share: a vector couples only to the left-chiral part of the relic, which is half of a relic at rest; for Majorana relics, which come in both helicities in equal numbers, it is half at any speed. Following your suggestion, we moved it into $\Gamma_r$, which now reads $\Gamma_r = 2\pi\, n_{\rm hel} (1+z)^3\, \delta(s - M^2)$ for Majorana neutrinos, a narrow resonance, and relics at rest. For Dirac neutrinos, only the relic antineutrinos absorb a neutrino, so the rate at rest is half as large. The scalar couples to both chiralities, through $U^T G U$ for Majorana and $U^\dagger G U$ for Dirac neutrinos; its rate comes from the cross sections of Appendix~E, not from Eq.~(11). The text after Eq.~(11) now says all of this, and Sec.~II states that $L_e - L_\alpha$ and the dark portal use Majorana neutrinos. The limits do not change: the code already used these factors.\par\smallskip\textit{Edited: Sec.~III.4 (Eq.~(11) and the text after it), Sec.~II, Appendix~B.}
\item[\textbf{M2.}] Lines 204--205. It may be worth adding ``for a narrow resonance and a relic at rest'' there, as is done in the text after Eq.~(11).\par\smallskip\textbf{Reply.} Agreed: $E = M^2/(2 m_r)$ holds for a relic at rest, and we now say so. We left out ``narrow'', since the width of the resonance does not move its peak.\par\smallskip\textit{Edited: Sec.~II.4 (Mass regimes).}
\item[\textbf{M3.}] Lines 257--260. The phrase ``average out over cosmological distances'' may suggest that the averaging is due to the distance itself, while the oscillation length is far shorter than the trip and the phases are lost almost at its beginning ($<$\,pc). Suggested: ``Since their oscillations average out early in the trip, \ldots''.\par\smallskip\textbf{Reply.} Agreed. In vacuum, the longest oscillation length is about 0.01~pc at 10~PeV and 0.03~pc at 30~PeV, so the phases average out early in the trip. We adopted your wording.\par\smallskip\textit{Edited: Sec.~III.1.}
\item[\textbf{M4.}] Lines 284--286. It was not obvious why $z = 4$ was chosen. Suggested: sources beyond $z = 4$ contribute only a minor fraction of the observed TeV--PeV flux, because their neutrinos are heavily redshifted and the star-formation rate declines at high redshift.\par\smallskip\textbf{Reply.} We added the reason, with a number. Beyond $z = 4$, the star-formation rate that we use falls as $(1+z)^{-3.5}$. Sources there would add less than 2\% to the flux without a new interaction: 1.8\%, 1.0\%, and 0.6\% for spectral indices of 2, 2.5, and 3 (our estimate).\par\smallskip\textit{Edited: Sec.~III.2.}
\item[\textbf{M5.}] Lines 372--375. I suggest adding $E' \gg M$ for clarity.\par\smallskip\textbf{Reply.} Added. It always holds at resonance, where $E'/M = M/(2 m_r) \gg 1$.\par\smallskip\textit{Edited: Sec.~III.4.}
\item[\textbf{M6.}] Lines 377--382. ``Light mediator'' does not have a single meaning in the paper: in general it covers masses from $10^{-30}$ to $10^9$~eV; for scatterings with small momentum transfer, Fig.~3(c, d), light means $M < \sqrt{s}$; for decays, Fig.~3(g), it means $M$ below the mass splitting.\par\smallskip\textbf{Reply.} Agreed. Where the text meant a specific range, it now states the condition, as in Table~II: scatterings with small momentum transfer act below 1~keV, and a neutrino decays only by emitting a mediator lighter than the difference between two neutrino masses. ``Light mediators'' remains only in its general sense (title, introduction, Sec.~II) and where a clause defines it.\par\smallskip\textit{Edited: Sec.~II.4 (Mass regimes), Sec.~III.5.}
\end{enumerate}

\noindent\textbf{\textcolor{sudipta}{Sudipta}}
\begin{enumerate}\itemsep 4pt
\item[\textbf{S1a.}] Dirac vs.\ Majorana nature for $L_e - L_\alpha$ and the dark portal: for secret interactions we discuss both cases explicitly, but for the other two models I could not find in the text whether we consider neutrinos to be Dirac or Majorana.\par\smallskip\textbf{Reply.} Majorana, for both: the transport that we use for these two models handles only Majorana neutrinos. Sec.~II now says so (Mariia raised the same point, M1).\par\smallskip\textit{Edited: Sec.~II (together with M1).}
\item[\textbf{S1b.}] Last paragraph of Appendix~D: when the mediator mass is comparable to the neutrino masses, the daughters of the mediator decay are mildly relativistic in its rest frame. Because the mediator is strongly boosted, the daughters emitted backward have their direction, and therefore their helicity, reversed in the lab frame. For Majorana neutrinos, these arrive as antineutrinos, but for Dirac neutrinos they could be sterile for a vector mediator and invisible to the detector.\par\smallskip\textbf{Reply.} You are right, and the calculation already includes it: the helicity amplitudes of the mediator's decay keep the masses of the daughters, so a Dirac daughter that reaches us with the opposite helicity counts as sterile (a unit test checks this for the vector). Only the text was inaccurate: ``a vector decays into two visible ones'' holds only for daughters that are highly relativistic in its rest frame. Appendix~D now describes the effect as you do. It matters only for the Dirac vector of secret interactions, near the threshold $M \approx m_k + m_l$, i.e., for $M$ of order $10^{-2}$~eV.\par\smallskip\textit{Edited: Appendix~D.}
\item[\textbf{S2.}] For all three limit plots, there is a plateau in the mediator mass range $(10^{-2}, 10^4)$~eV, where neutrino decay has no effect. Sec.~V.5 mentions it for $L_e - L_\alpha$, the dark portal, and the vector of secret interactions. Such a plateau is there for the scalar too. Is something different there?\par\smallskip\textbf{Reply.} Nothing is different. Above a few hundredths of an eV, no neutrino decay can emit any mediator, so collisions with the relic neutrinos set the limits of every model, the scalar included. Sec.~V.5 named only three models because our test of which collisions matter, at 1 and 100~eV, covered $L_e - L_\mu$, the dark portal coupled to $\nu_e$, and the vector coupled to $\nu_\tau$. Sec.~V.5 now says that the same holds for the scalar.\par\smallskip\textit{Edited: Sec.~V.5.}
\item[\textbf{S3.}] In the $L_e - L_\mu$ limits (Fig.~11), there is a small allowed band between $10^{-13}$ and $10^{-5}$~eV, mentioned in Sec.~V.2. It would be good to mention why such regions appear, or whether this is physics-driven or due to statistics.\par\smallskip\textbf{Reply.} It is physics-driven, not statistics. Across the band, $\Delta\chi^2$ depends on $g'/M$ alone, the same at masses of $10^{-12}$, $10^{-9}$, and $10^{-6}$~eV: about 7--9 just below it, 2.3--2.6 inside it, and 7 or more above it. The band also appears with pion-decay sources, so it does not come from fitting the source composition. A check at $M = 10^{-9}$~eV that splits $\chi^2$ into its flavor and spectrum parts shows that the flavor composition at Earth alone makes the band; the spectrum part stays flat. Inside the band, the shares of $\nu_e$, $\nu_\mu$, and $\nu_\tau$ are about 0.47--0.50, 0.28--0.41, and 0.10--0.23, which IceCube's flavor measurement allows. Just below it, the flux is $\nu_e$-rich, about 60\% $\nu_e$; just above it, it has almost no $\nu_\tau$. Sec.~V.2 now says this.\par\smallskip\textit{Edited: Sec.~V.2.}
\item[\textbf{S4.}] Please add a funding statement to the acknowledgements: ``SD is supported by the U.S.\ Department of Energy Grant DE-SC-0010113''.\par\smallskip\textbf{Reply.} Added.\par\smallskip\textit{Edited: Acknowledgments.}
\end{enumerate}
\clearpage
\twocolumngrid
\linenumbers
"""

# ---- Mariia
# M1: Eq. (11) and the text after it
rep(r"""For a vector mediator, state $a$ is absorbed at the rate""",
    M("1", r"For a vector mediator,") + r""" state $a$ is absorbed at the rate""")
rep(r""" \Gamma^{\rm abs}_a(E, z) = \sum_r \Gamma_r(E, z) \left| (U^\dagger G W)_{ra} \right|^2 \;,""",
    r""" {\color{mariia} \Gamma^{\rm abs}_a(E, z) = \sum_r \Gamma_r(E, z) \left| (U^\dagger G W)_{ra} \right|^2} \;,""")
rep(r"""The vector couples only to the left-chiral part of the relic, which makes up half of a relic at rest (Appendix~\ref{app:thermal}).
For Majorana neutrinos, a narrow resonance, and relics at rest, $\Gamma_r = 2\pi\, n_{\rm hel} (1+z)^3\, \delta(s - M^2)$,""",
    M("1", r"""The vector couples only to the left-chiral part of the relic, which makes up half of a relic at rest (Appendix~\ref{app:thermal}).
For Majorana neutrinos, a narrow resonance, and relics at rest, $\Gamma_r = 2\pi\, n_{\rm hel} (1+z)^3\, \delta(s - M^2)$,"""))
rep(r"""For Dirac neutrinos, only the relic antineutrinos absorb a neutrino, so, at rest, $\Gamma_r$ is half as large.
The scalar couples to both chiralities, through other matrices (Appendix~\ref{app:vertices}), so we take its absorption from the cross sections of Appendix~\ref{app:si}.""",
    M("1", r"""For Dirac neutrinos, only the relic antineutrinos absorb a neutrino, so, at rest, $\Gamma_r$ is half as large.
The scalar couples to both chiralities, through other matrices (Appendix~\ref{app:vertices}), so we take its absorption from the cross sections of Appendix~\ref{app:si}."""))
rep(r"""The rate of absorption is that of Eq.~(\ref{equ:absorption}) for a vector and follows from the cross sections of Appendix~\ref{app:si} for the scalar.""",
    r"""The rate of absorption is that of Eq.~(\ref{equ:absorption}) """ + M("1", r"""for a vector and follows from the cross sections of Appendix~\ref{app:si} for the scalar""") + ".")
# M2
rep(r"""A neutrino of energy $E$ is at resonance with a relic neutrino of mass $m_r$ at rest when $E = M^2/(2 m_r)$.""",
    M("2", r"""A neutrino of energy $E$ is at resonance with a relic neutrino of mass $m_r$ at rest when $E = M^2/(2 m_r)$."""))
# M3
rep(r"""Since their oscillations average out early in the trip,""",
    r"""Since their oscillations average out """ + M("3", "early in the trip") + ",")
# M4
rep(r"""Sources beyond $z = 4$, where this rate falls as $(1+z)^{-3.5}$, would add less than 2\% to the flux for spectral indices from 2 to 3, without a new interaction.""",
    M("4", r"""Sources beyond $z = 4$, where this rate falls as $(1+z)^{-3.5}$, would add less than 2\% to the flux for spectral indices from 2 to 3, without a new interaction."""))
# M5
rep(r"""Each absorption of a neutrino of energy $E' \gg M$ returns two neutrinos.""",
    r"""Each absorption of a neutrino of energy """ + M("5", r"$E' \gg M$") + r""" returns two neutrinos.""")
# M6
rep(r"""Below 1~keV, scatterings on the relics with small momentum transfer""",
    M("6", r"Below 1~keV,") + r""" scatterings on the relics with small momentum transfer""")
rep(r"""Below 1~keV, two more processes move neutrinos between states""",
    M("6", r"Below 1~keV,") + r""" two more processes move neutrinos between states""")
rep(r"""by emitting a mediator lighter than the difference between their masses""",
    r"""by emitting """ + M("6", r"a mediator lighter than the difference between their masses"))

# ---- Sudipta
rep(r"""For $L_e - L_\alpha$ and the dark portal, we take the neutrinos to be Majorana; for secret interactions, we consider both Majorana and Dirac neutrinos.""",
    r"\leavevmode\fbtagtwo{sudipta}{S1a}{mariia}{M1}{\color{sudipta}For $L_e - L_\alpha$ and the dark portal, we take the neutrinos to be Majorana; for secret interactions, we consider both Majorana and Dirac neutrinos.}")
rep(r"""A vector decays into two visible neutrinos if they are highly relativistic in its rest frame.
Near this threshold, a daughter emitted backward in that frame reaches us with the opposite helicity: an antineutrino for Majorana neutrinos, a sterile neutrino for Dirac ones.
Our helicity amplitudes, which keep the daughters' masses, include this.""",
    S("S1b", r"""A vector decays into two visible neutrinos if they are highly relativistic in its rest frame.
Near this threshold, a daughter emitted backward in that frame reaches us with the opposite helicity: an antineutrino for Majorana neutrinos, a sterile neutrino for Dirac ones.
Our helicity amplitudes, which keep the daughters' masses, include this."""))
rep(r"""cannot be emitted in neutrino decays, so collisions with the relic neutrinos set the limits of every model there, the scalar of secret interactions included""",
    r"""cannot be emitted in """ + r"{\color{sudipta}neutrino decays}" + r""", so collisions with the relic neutrinos """ + S("S2", r"set the limits of every model there, the scalar of secret interactions included"))
rep(r"""Inside this band, the flavor composition at Earth is compatible with IceCube's flavor measurement.
On either side, it is not: the flux is $\nu_e$-rich, about 60\% $\nu_e$, at smaller $g'/M$, and has almost no $\nu_\tau$ at larger $g'/M$.""",
    S("S3", r"""Inside this band, the flavor composition at Earth is compatible with IceCube's flavor measurement.
On either side, it is not: the flux is $\nu_e$-rich, about 60\% $\nu_e$, at smaller $g'/M$, and has almost no $\nu_\tau$ at larger $g'/M$."""))
rep(r"""SD is supported by the U.S. Department of Energy Grant \mbox{DE-SC-0010113}.""",
    S("S4", r"""SD is supported by the U.S. Department of Energy Grant \mbox{DE-SC-0010113}."""))

rep("\\begin{document}\n", front)
rep("\\maketitle\n", "\\maketitle\n\\setcounter{page}{1}\n")
open("main_feedback.tex", "w").write(t)
print("main_feedback.tex written;", t.count(r"\fbtag{mariia}"), "green tags,", t.count(r"\fbtag{sudipta}"), "orange tags")
