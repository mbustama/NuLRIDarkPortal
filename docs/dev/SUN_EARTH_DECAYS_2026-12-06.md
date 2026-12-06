# Decays from the Sun on (branch sun-earth-decays, started 2026-12-06)

His go (2026-12-06): "Start. But be sure we can return to the current code if needed. When implementing, please try
to make the code fast, without sacrificing correctness."

Return point: tag `solver-before-sun-decays` (= fd751ad, the solver of every campaign run). This branch lives in
its own worktree (`.claude/worktrees/sun-earth-decays`); the main checkout is untouched.

## Why

Step 1 (2026-12-05; `tools/sun_earth_decay_depth.py`, `output/analysis/sun_earth_decay_scan.json`,
`output/figures/sun_decay_depth.png`): with the solver's own in-medium widths (dp_medium.widths, equal to dp_decay's
vacuum rates at zero potential), the heavier states decay with depth > 1% between the Sun and the detector at
allowed points just below today's limits (L_e - L_mu 1e-23..1e-12 eV, L_e - L_tau 1e-19..1e-12 eV), where the
cosmological decays are incomplete. The solver has no decays from the Sun on. The October thresholds (840, 3.4e5)
were not reproduced.

## Design

Decays couple energy bins (daughters below the parent) and kinds (Majorana flips), so the Sun and Earth stages,
today per kind and per bin, need both kinds and all bins together where decays act.

1. Gate (exact fallback): an upper bound of the decay depth over the Sun's paths and the Earth's chords (largest
   width over bins, states and kinds at the largest sigma met, times the path length). Below DECAY_LOCAL_MIN the old
   per-kind code runs unchanged, bit for bit.
2. Sun (and the Earth's exterior, the same point-source transit): per path, one position grid shared by every bin
   and both kinds (sigma = E c(t), c(t) = coef2 (n_bg + n(t)) the same for all bins at a position, so dp_medium's
   ladder coordinate x0(c) serves all bins at once). Strang splitting per segment: coherent march to the segment's
   midpoint (dp_transit._march generalized to stop at any t), the decays at the midpoint over the segment's length
   (populations in the local eigenbasis by dp_medium.decay_sweep: exact losses and daughters, number kept;
   coherences damped by exp(-(G_a + G_b) h / 2) with G from dp_medium.widths), coherent march to the segment's end.
   Grid: geometric in the source's density, POINTS_PER_DECADE per decade, plus the turn point. Paths averaged as now.
3. Earth chords: the same splitting on the chord's steps (all bins and both kinds per chord). The decays use the
   eigenstates of the new potential alone (dp_medium's single texture); the Standard Model's potential enters the
   coherent steps as now. Exactness condition: sigma_SM << sigma where decays act (checked and recorded per run).
4. Speed: njit kernels; paths and chords in parallel; ladders built once per run over the sigma range met.

## Checks before any launch

(a) decays off -> identical to the old code; (b) constant potential, no rotation: populations e^(-G L) and daughters
equal to one decay_sweep over L, independent of the grid; (c) number of neutrinos plus antineutrinos (with those
below the grid) conserved; (d) grid doubled: results within 1e-3; (e) depths match step 1's calculator; (f) a Tycho
pilot at the production worker count for the cost, then his go for the rerun of the affected columns.

## Status log

- 2026-12-06: src/dp_local_decays.py: _march_between (dp_transit._march from any t to any t; one call t_max -> 0
  reproduces the old march exactly, 0 difference), source_transit_decays (Sun / Earth exterior, Strang splitting on a
  grid geometric in the source's density), propagate_earth_spatial_decays (both kinds: Sun, exterior, chords' exterior
  and 'avg' steps with decays; per-kind chord averages as the old code; gate DECAY_LOCAL_MIN).
- Bug found and fixed: dp_medium.widths can return tiny negative widths (closed channels); multiplied by AU-scale
  segment lengths they grew coherences by exp(+1e5). Clipped at 0 (as decay_sweep skips La <= 0).
- Checks so far (scratch: /tmp/.../sd/harness.py, t_red.py, t_handover.py, t_conv.py; L_e - L_mu, M = 1e-18 eV,
  g = 1e-21, m_l = 0.1, the solver's own arrivals):
  * decays off (zero coupling in the ladder, gate forced): the whole handover equals the old per-kind one to 4e-13
    of the flux; the Sun transit alone (synthetic coherent arrivals) to 2e-4, and the new one is the closer to a
    reference with an 8x finer frame table (3e-5 vs 2.4e-4).
  * decays on: the detected flux changes by up to 66% (10 TeV - 10 PeV): the effect is large at this allowed point.
  * Sun grid convergence (points per decade 16/32/64/128): successive differences 3.6e-3, 3.4e-3, 1.6e-3 of the flux
    (worst bin 9e15 eV, nubar_e): first order, as expected where the decays are much faster than the eigenbasis turns
    (the splitting moves a population ~ theta_seg^2 per segment into a fast-decaying state). Earth steps x2: 4e-12.
  * dp_medium.decay_sweep returns small negative populations at large rates (its sign-indefinite deposit bases):
    -0.8% of the local population at the worst bin; the totals are right.
- Next: batch the Sun/exterior over the 20 declination bands x runs (propagators once per segment, applied to every
  input; the decays per input), wire into dark_portal_solver (_flux_from_setup and _flux_runs' Galaxy-crossing path)
  behind params 'local_decays' (default on in this branch; off = the old code bit for bit), unit tests, Tycho pilot.
- 2026-12-06 (later): batched handover (LocalHandover: arrivals, surface = Sun + exterior with the coherent
  propagators once per segment and the decays per input in parallel, chords per band; steps with depth < 1e-10
  skipped), wired into dark_portal_solver: propagate_spectrum (one input, every chord) and _flux_runs' Galaxy-crossing
  path (each band's input through the Sun and the band's chords). Switch: config dark_portal.local_decays (None/True:
  on where the depth bound >= 1e-6; False: the old handover) and the module flag LOCAL_DECAYS.
- End to end (propagation_worker, L_e - L_mu, M = 1e-18 eV, g' = 1e-21, m_l = 0.1): local_decays False equals the
  main checkout (fd751ad) to 2e-16 (one ulp); on, the flavor fractions at 1 PeV go from (0.20, 0.20, 0.60) to
  (0.5, 0.5, 0.0) and the flux to 0.81, 0.54, 0.47 of before at 100 TeV, 1 PeV, 10 PeV.
- An Earth-dominated point (M = 1e-13, g' = 3e-19): the decays change the flux by 1.4%; grid x2 6e-4, Earth steps x2
  5e-4.
- NUMERICAL CAVEAT (measured): dp_medium.decay_sweep's daughters (the runs' moments in mu and sigma) lose precision
  as the potential grows: the output's response to 1e-15 changes of its input, per step of depth 1, is 4e-15,
  3e-13, 1e-11, 3e-9, 2e-7, 2e-5, 2e-3 at sigma / dm21^2 = 1e3, 1e5, ..., 1e15 (1 PeV). The Galaxy's crossing
  (sigma / dm21^2 <= ~1e4) is unaffected; in the Sun's strongest potentials the final fluxes carry ~1e-3 of noise
  (the grid-convergence differences above). The widths (totals) are smooth. A fix would rewrite the deposit in
  well-conditioned variables (Q = z mu_a - mu'_b from the eigenvalues' O(m^2) parts); not done.
- Cost (laptop, 12 cores; 120 bins): one input 3-5 s; 2 runs x 20 bands 37 s (was 68 s before the parallel decays);
  decays off: the old handover.
- tests/test_local_decays.py: 4 tests, 14 s (coarse grid): segment march = old march (exact), decays off = old
  handover (1e-10), batch = single (1e-12), gate and switch.
- 2026-12-06 (morning): Tycho run 1155646 (40 configs) CANCELLED after 7.5 h (his "Stop it and fix"): fits stalled and
  jumped between basins at strong couplings (Delta chi^2 34, 0.5, 109 at neighbouring couplings, M = 1e-13 eV); ~2 of
  32 cores busy per task (exact_profile.chain_length 8 with <= 8 couplings: one chain per mass column).
- ROOT CAUSE (measured): dp_medium's in-medium kinematics and vertices lost precision at large sigma. (i) The
  eigenvalues' finite parts were formed as mu - sigma D0 and dd_a - dd_b (eps sigma: 10% of dm21^2 at
  sigma / dm21^2 = 1e15). (ii) The vertices |<b|K|a>|^2 were traces of mass-basis projectors (O(1) entries), whose
  rounding eps |K|^2, against a suppressed vertex (m^2 / sigma)^2 |K|^2 and multiplied by Q^2 / M^2 ~ sigma^2, made
  the widths wrong above sigma / dm21^2 ~ 1e14 (2% at 1e14, 26% at 1e16, NEGATIVE at 1e18-1e20; step 1's negative
  depths) and the daughters ill-conditioned (a 1e-15 input change moved the detected flux by 3.5% at L_e - L_mu,
  M = 1e-14 eV, g' = 10^-17.5, where the Earth's sigma reaches 1e21 dm21^2).
- FIX (src/dp_medium.py): _ladder_eigen keeps eta = mu - sigma D0_a and dev = <S> - D0_a from the graded Jacobi's
  texture-basis eigenvectors (dev = sum_k |V_ka|^2 (s_k - s_a): the own term exactly zero); every kinematic difference
  (open check, alpha_hat, Q(z = 1), delta, the decay order in a bin, zeno) is formed from them; the two kinds' equal
  asymptotes made exactly equal (64 eps, as texture_basis). The vertex traces are taken on the texture bases
  (P9t = V V^dag; vertex_matrices_texture, the kept vertex from the flavor-basis coupling directly), where a
  suppressed vertex is a product of small accurate components. lad[2] (mass-basis P9) kept for dp_sweep's mediators.
- Checks of the fix (scratchpad sd/): widths against a 40-digit direct integration of the module's |A|^2 (wcheck.py,
  wcheck_hi.py): agree to the ladder's interpolation (~1e-3) at sigma / dm21^2 = 1e-2 .. 1e20 (the old ladder only
  to 1e12). Widths grow as sigma (the flips through the mediator's longitudinal mode, not mixing-suppressed): the
  decays from the Sun and the Earth on are PHYSICAL. Input response at the Earth point: 1e-15 -> 2.8e-15 (was 3.5%);
  end to end, m_lightest x (1 + 4.5e-8): 1.2e-13 (was 1.3%). Decays off: branch = main checkout fd751ad to 1.4e-14 (two
  points). Number out / in <= 1 (0.9977, 0.99999, 0.972 at three points); no negative populations; Sun grid x2:
  1.5e-13, 3.5e-8, 4.3e-13; Earth steps x2: <= 3e-12. Unit tests test_local_decays + test_medium: 17 passed.
- 2026-12-06 (night): rerun 1158532/1158602 cancelled -- the Galactic component used unit responses through the
  local stage (_galactic_responses), invalid where the decays couple bins and kinds. Now the Galactic band and site
  populations go through LocalHandover.run_bands (_galactic_local, _galactic_local_bands; propagate_sky_basis,
  galactic_allsky); _galactic_transfer raises where the decays act. Full suite on effb74a: 12 failures, fixed or
  under check (massless daughters' exact zeros in _explicit; dp_galactic_path's stand-in ladder; one test's capture).
