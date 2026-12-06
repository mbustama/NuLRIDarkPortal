"""
dp_local_decays.py -- the decays from the Sun on (docs/dev/SUN_EARTH_DECAYS_2026-12-06.md; his go 2026-12-06).

The transit through a point source's potential (dp_transit.source_transit: the Sun, the Earth's exterior) with the
neutrinos' decays into the mediator acting along it. Decays couple the energy bins (a daughter lies below its parent)
and the kinds (Majorana flips), so both kinds and every bin march together along each path, on one grid of positions:
at a position t, sigma = E c(t) for every bin, c(t) = coef2 (n_bg + n(t)), and dp_medium's ladder coordinate x0(c)
serves all bins at once.

Per segment [t_a, t_b] of the grid (Strang splitting): the coherent march t_a -> t_m (the segment's midpoint,
dp_transit's adiabatic-frame integrator, unchanged), the decays at t_m over the segment's length h (in the local
eigenbasis: the populations by dp_medium.decay_sweep -- exact losses, daughters by the plans, number kept -- and the
coherences damped by exp(-(G_a + G_b) h / 2), G from dp_medium.widths), the coherent march t_m -> t_b. Second order in
the segment length; the grid is geometric in the source's density (points_per_decade), so it is refined where the
potential, and with it the rates and the eigenbasis, changes.

Exactness: with no decays (G = 0) a segment is the coherent march alone, the old transit to the integrator's own
accuracy (the march restarted at the grid's positions, each start aligned with the frame table as the old march's).
"""
import numpy as np
from numba import njit, prange

import dp_medium
from dp_spatial import _evolve_rho_all_bins, propagator_3x3
from dp_transit import (_path_r, _path_n, _r_of_n, _t_of_r, _column_minus, _transit_step, _transit_step_propagator,
                        _first_node_above,
                        _sandwich, _overlap, frame_at, align_columns, log_unitary3, _GLX8, _GLW8,
                        _TRANSIT_START_FRACTION)


@njit(cache=True)
def _march_between(E, kappa, n_bg, C, m, D, ca, t_start, t_stop, rho_in, sig_nodes, nu_nodes, W_nodes, K_nodes,
                   Q, Mp, s, floor, glx, glw, rho_out, mode=0):
    """dp_transit._march from t_start down to t_stop >= 0 instead of t_max down to 0: mode 0, the flavor density
    matrix rho_in at t_start to rho_out at t_stop; mode 1, the propagator P into rho_out (rho_out = P rho_in P^dag
    for any rho_in; rho_in unused). The same steps as the old march between table nodes; with t_start = t_max and
    t_stop = 0 it is the old march."""
    twoE = 2.0 * E
    rho = np.empty((3, 3), dtype=np.complex128)
    T = np.empty((3, 3), dtype=np.complex128)
    Om = np.empty((3, 3), dtype=np.complex128)
    Uo = np.empty((3, 3), dtype=np.complex128)
    X = np.empty((3, 3), dtype=np.complex128)
    Kp = np.empty((3, 3), dtype=np.complex128)
    Wc = np.empty((3, 3), dtype=np.complex128)
    Wn = np.empty((3, 3), dtype=np.complex128)
    nu_c = np.empty(3)
    nu_n = np.empty(3)
    N = len(sig_nodes)
    t_c = t_start
    n_c = _path_n(t_c, C, m, D, ca)
    sig_c = kappa * (n_bg + n_c)
    frame_at(Q, Mp, s, floor, sig_c, nu_c, Wc)
    j0 = _first_node_above(sig_nodes, sig_c)
    if N > 0:
        align_columns(W_nodes[min(j0, N - 1)], Wc)
    if mode == 0:
        _sandwich(Wc, rho_in, rho, T, True)
    else:
        for a in range(3):
            for b in range(3):
                rho[a, b] = np.conjugate(Wc[b, a])
    c_node = -1
    t_turn = D * ca
    two = ca > 0.0 and t_stop < t_turn < t_start
    n_seg = 2 if two else 1
    for seg in range(n_seg):
        if two and seg == 0:
            t_end = t_turn
            far = True
        else:
            t_end = t_stop
            far = t_stop >= t_turn
        n_end = _path_n(t_end, C, m, D, ca)
        sig_end = kappa * (n_bg + n_end)
        rising = sig_end >= sig_c
        r_c = _path_r(t_c, D, ca)
        r_end = _path_r(t_end, D, ca)
        if rising:
            j = _first_node_above(sig_nodes, sig_c)
            if c_node >= 0:
                j = c_node + 1
        else:
            j = _first_node_above(sig_nodes, sig_c) - 1
            if j >= 0:
                if sig_nodes[j] >= sig_c:
                    j -= 1
            if c_node >= 0:
                j = c_node - 1
        while True:
            if rising:
                if j >= N or sig_nodes[j] >= sig_end:
                    break
            else:
                if j < 0 or sig_nodes[j] <= sig_end:
                    break
            sig_j = sig_nodes[j]
            n_target = sig_j / kappa - n_bg
            r_j = _r_of_n(n_target, C, m, D, min(r_c, r_end), max(r_c, r_end))
            t_j = _t_of_r(r_j, D, ca, far)
            if t_j > t_c:
                t_j = t_c
            if t_j < t_end:
                t_j = t_end
            for k in range(3):
                nu_n[k] = nu_nodes[j, k]
            if c_node >= 0:
                if rising:
                    for a in range(3):
                        for b in range(3):
                            Kp[a, b] = K_nodes[c_node, a, b]
                else:
                    for a in range(3):
                        for b in range(3):
                            Kp[a, b] = -K_nodes[j, a, b]
            else:
                _overlap(Wc, W_nodes[j], X)
                log_unitary3(X, Kp)
            h = t_c - t_j
            J = kappa * _column_minus(t_j, t_c, n_c, C, m, D, ca, glx, glw)
            if mode == 0:
                _transit_step(rho, Kp, nu_c, nu_n, sig_c, sig_j, h, J, twoE, Om, Uo, T)
            else:
                _transit_step_propagator(rho, Kp, nu_c, nu_n, sig_c, sig_j, h, J, twoE, Om, Uo, T)
            t_c = t_j
            n_c = _path_n(t_c, C, m, D, ca)
            sig_c = sig_j
            for k in range(3):
                nu_c[k] = nu_n[k]
            for a in range(3):
                for b in range(3):
                    Wc[a, b] = W_nodes[j, a, b]
            c_node = j
            r_c = _path_r(t_c, D, ca)
            j = j + 1 if rising else j - 1
        frame_at(Q, Mp, s, floor, sig_end, nu_n, Wn)
        align_columns(Wc, Wn)
        _overlap(Wc, Wn, X)
        log_unitary3(X, Kp)
        h = t_c - t_end
        J = kappa * _column_minus(t_end, t_c, n_c, C, m, D, ca, glx, glw) if h > 0.0 else 0.0
        if mode == 0:
            _transit_step(rho, Kp, nu_c, nu_n, sig_c, sig_end, h, J, twoE, Om, Uo, T)
        else:
            _transit_step_propagator(rho, Kp, nu_c, nu_n, sig_c, sig_end, h, J, twoE, Om, Uo, T)
        t_c = t_end
        n_c = n_end
        sig_c = sig_end
        for k in range(3):
            nu_c[k] = nu_n[k]
        for a in range(3):
            for b in range(3):
                Wc[a, b] = Wn[a, b]
        c_node = -1
    if mode == 0:
        _sandwich(Wc, rho, rho_out, T, False)
    else:
        for a in range(3):
            for b in range(3):
                acc = 0.0 + 0.0j
                for k in range(3):
                    acc += Wc[a, k] * rho[k, b]
                rho_out[a, b] = acc


@njit(cache=True, parallel=True)
def _march_all(E, coef2, n_bg, C, m, D, ca, t_a, t_b, rho, tabs_sig, tabs_nu, tabs_W, tabs_K, Qs, Mps, ss, floors,
               glx, glw):
    """Every bin of both kinds from t_a to t_b along one path, in place (rho: (2, N, 3, 3) flavor basis)."""
    N = E.shape[0]
    for x in prange(2 * N):
        k = x // N
        i = x - k * N
        rin = np.empty((3, 3), dtype=np.complex128)
        rout = np.empty((3, 3), dtype=np.complex128)
        for a in range(3):
            for b in range(3):
                rin[a, b] = rho[k, i, a, b]
        _march_between(E[i], E[i] * coef2, n_bg, C, m, D, ca, t_a, t_b, rin, tabs_sig[k], tabs_nu[k], tabs_W[k],
                       tabs_K[k], Qs[k], Mps[k], ss[k], floors[k], glx, glw, rout)
        for a in range(3):
            for b in range(3):
                rho[k, i, a, b] = rout[a, b]


@njit(cache=True)
def _decay_at(E, c, h_len, rho, Qs, Mps, ss, floors, lad, x0, W0, W1, F0, F1, Wf, pend, acc, add, sub, act):
    """The decays over a length h_len at the coefficient c (sigma = E c), in place on rho (2, N, 3, 3), flavor basis:
    each bin's density matrix in its local eigenbasis, the populations through dp_medium.decay_sweep, the coherences
    damped by exp(-(G_a + G_b) h / 2)."""
    N = E.shape[0]
    nu = np.empty(3)
    T = np.empty((3, 3), dtype=np.complex128)
    Re = np.empty((3, 3), dtype=np.complex128)
    dp_medium.widths(lad, x0, E, W0, W1)
    for k in range(2):
        for i in range(N):
            W = Wf[k, i]
            frame_at(Qs[k], Mps[k], ss[k], floors[k], E[i] * c, nu, W)
            _sandwich(W, rho[k, i], Re, T, True)
            G = W0[i] if k == 0 else W1[i]
            for a in range(3):
                for b in range(3):
                    if a != b:
                        # widths at rounding level can come out slightly negative (a closed channel's plan); as
                        # decay_sweep (which skips La <= 0), never let them grow a coherence
                        ga = G[a] if G[a] > 0.0 else 0.0
                        gb = G[b] if G[b] > 0.0 else 0.0
                        Re[a, b] *= np.exp(-0.5 * (ga + gb) * h_len)
            for a in range(3):
                if k == 0:
                    F0[i, a] = Re[a, a].real
                else:
                    F1[i, a] = Re[a, a].real
            for a in range(3):
                for b in range(3):
                    rho[k, i, a, b] = Re[a, b]          # held in the eigenbasis until the sweep is done
    dp_medium.decay_sweep(lad, x0, E, F0, F1, h_len, pend, acc, add, sub, act)
    for k in range(2):
        for i in range(N):
            for a in range(3):
                for b in range(3):
                    Re[a, b] = rho[k, i, a, b]
            for a in range(3):
                Re[a, a] = complex(F0[i, a] if k == 0 else F1[i, a], 0.0)
            _sandwich(Wf[k, i], Re, rho[k, i], T, False)


def path_grid(C, m, D, ca, t_max, n_bg, points_per_decade):
    """Positions t from t_max down to 0 (and the closest approach where the path passes it), geometric in the source's
    density term n(t) on each monotonic stretch, points_per_decade per decade (at least one segment per stretch)."""
    t_turn = D * ca
    marks = [t_max]
    if ca > 0.0 and 0.0 < t_turn < t_max:
        marks.append(t_turn)
    marks.append(0.0)
    out = [t_max]
    for ta, tb in zip(marks[:-1], marks[1:]):
        na, nb = _path_n(ta, C, m, D, ca), _path_n(tb, C, m, D, ca)
        dec = abs(np.log10(max(nb, 1e-300) / max(na, 1e-300)))
        k = max(1, int(np.ceil(dec * points_per_decade)))
        far = tb >= t_turn
        ra, rb = _path_r(ta, D, ca), _path_r(tb, D, ca)
        for j in range(1, k):
            n_t = na * (nb / na) ** (j / k)
            r = _r_of_n(n_t, C, m, D, min(ra, rb), max(ra, rb))
            out.append(float(min(max(_t_of_r(r, D, ca, far), tb), ta)))
        out.append(tb)
    return np.array(out, dtype=np.float64)


def source_transit_decays(E_bins, rho_in, tabs, coef_abs, n_bg, C, m, D, ca, w, lad, points_per_decade=8,
                          t_max=None):
    """Both kinds' transit through one point source with the decays (module notes): rho_in (2, N, 3, 3) flavor
    density matrices per unit energy, tabs the two kinds' dp_transit.frame_table; lad a dp_medium.Ladder of both
    kinds covering the largest coefficient met. Returns rho_out (2, N, 3, 3), the paths' weighted mean."""
    E = np.ascontiguousarray(E_bins, dtype=np.float64)
    N = len(E)
    coef2 = 2.0 * float(coef_abs)
    rho_out = np.zeros((2, N, 3, 3), dtype=np.complex128)
    if t_max is None:
        t_max = _t_max_paths(tabs[0], E, coef2, n_bg, C, m, D, ca)
    sig = [np.ascontiguousarray(t["sig"]) for t in tabs]
    args = (tuple(sig), tuple(t["nu"] for t in tabs), tuple(t["W"] for t in tabs), tuple(t["K"] for t in tabs),
            tuple(t["Q"] for t in tabs), tuple(t["Mp"] for t in tabs), tuple(t["s"] for t in tabs),
            tuple(t["floor"] for t in tabs))
    Qs, Mps, ss, floors = args[4], args[5], args[6], args[7]
    W0 = np.zeros((N, 3))
    W1 = np.zeros((N, 3))
    F0 = np.zeros((N, 3))
    F1 = np.zeros((N, 3))
    Wf = np.zeros((2, N, 3, 3), dtype=np.complex128)
    pend, acc, add, sub, act = lad.buffers()
    for p in range(len(ca)):
        rho = np.array(rho_in, dtype=np.complex128, copy=True)
        grid = path_grid(C, m, D, float(ca[p]), float(t_max[p]), n_bg, points_per_decade)
        for ta, tb in zip(grid[:-1], grid[1:]):
            tm = 0.5 * (ta + tb)
            _march_all(E, coef2, n_bg, C, m, D, float(ca[p]), ta, tm, rho, *args[:4], Qs, Mps, ss, floors,
                       _GLX8, _GLW8)
            c = coef2 * (n_bg + _path_n(tm, C, m, D, float(ca[p])))
            x0 = lad.coord(c)
            _decay_at(E, c, ta - tb, rho, Qs, Mps, ss, floors, lad.arrays, x0, W0, W1, F0, F1, Wf, pend, acc, add,
                      sub, act)
            _march_all(E, coef2, n_bg, C, m, D, float(ca[p]), tm, tb, rho, *args[:4], Qs, Mps, ss, floors,
                       _GLX8, _GLW8)
        rho_out += float(w[p]) * rho
    return rho_out


def _t_max_paths(tab, E, coef2, n_bg, C, m, D, ca):
    """The paths' starts, as dp_transit.source_transit: where the source's density falls to _TRANSIT_START_FRACTION
    of max(n_bg, n_gap(E_max))."""
    ev = np.sort(np.linalg.eigvalsh(tab["Mp"]))
    gap_min = float(np.min(np.diff(ev)))
    n_gap = gap_min / (coef2 * float(E[-1]) * max(float(np.max(np.abs(tab["s"]))), 1e-300))
    n_thr = _TRANSIT_START_FRACTION * max(n_bg, n_gap)
    if n_thr >= C:
        r_far = D * 1.0000001
    else:
        r_hi = D
        while C * np.exp(-m * (r_hi - D)) * D / r_hi > n_thr:
            r_hi *= 2.0
        r_far = _r_of_n(n_thr, C, m, D, D, r_hi)
    return np.array([D * c + np.sqrt(max(r_far * r_far - D * D * (1.0 - c * c), 0.0)) for c in ca])


# ---------------------------------------------------------------------------------------------------------------------
# The whole spatial handover with the decays (both kinds): the Sun, the Earth's exterior, the chords.

#: below this decay depth (an upper bound over the Sun's paths and the longest chord) the old per-kind handover runs,
#: bit for bit
DECAY_LOCAL_MIN = 1e-6
#: the Sun's and the Earth exterior's grid, points per decade of the source's density
POINTS_PER_DECADE = 8


@njit(cache=True)
def _half_steps(E, rho_k, M_rot, V, L, H_buf, U_buf, T_buf):
    """One kind's coherent step of length L at the constant potential V (dp_spatial._evolve_rho_all_bins)."""
    _evolve_rho_all_bins(E, rho_k, M_rot, V, L, H_buf, U_buf, T_buf)


def _kind_tabs(tabs):
    return (tuple(np.ascontiguousarray(t["Q"]) for t in tabs), tuple(np.ascontiguousarray(t["Mp"]) for t in tabs),
            tuple(np.ascontiguousarray(t["s"]) for t in tabs), tuple(float(t["floor"]) for t in tabs))


class _Decayer:
    """The decays at a coefficient c over a length, on both kinds' density matrices (the work arrays held)."""

    def __init__(self, E, tabs, lad):
        self.E = E
        self.lad = lad
        self.Qs, self.Mps, self.ss, self.floors = _kind_tabs(tabs)
        N = len(E)
        self.W0, self.W1 = np.zeros((N, 3)), np.zeros((N, 3))
        self.F0, self.F1 = np.zeros((N, 3)), np.zeros((N, 3))
        self.Wf = np.zeros((2, N, 3, 3), dtype=np.complex128)
        self.buf = lad.buffers()

    def __call__(self, rho, c, L):
        if L <= 0.0:
            return
        x0 = self.lad.coord(c)
        _decay_at(self.E, c, L, rho, self.Qs, self.Mps, self.ss, self.floors, self.lad.arrays, x0, self.W0, self.W1,
                  self.F0, self.F1, self.Wf, *self.buf)

    def depth(self, c, L):
        """The largest width over bins, states and kinds at c, times L."""
        x0 = self.lad.coord(c)
        dp_medium.widths(self.lad.arrays, x0, self.E, self.W0, self.W1)
        return float(max(self.W0.max(), self.W1.max(), 0.0)) * L


def _kind_prefix(E_bins, F_arr, args, kw):
    """One kind's setup and its arrival at the Sun, as dp_spatial._propagate_earth_spatial_direct and transit_to_earth
    up to the Sun's transit: (st, tab, rho at the Galaxy's and the Moon's potential, coef_abs, m_eff, n_gal, n_sun,
    n_bg)."""
    import dp_spatial
    import dp_transit as dpt
    from dp_core import N_n_sun, N_n_moon, d_sun_eV_inv, d_moon_eV_inv
    from dp_cosmo import yukawa_horizon_inv_m2
    (M_rot, u_arr, m_Zd, g_D, eps_prime, T_nu0, use_debye, eta_bg, depth_km, use_SM, n_e_earth, anti,
     n_sun_paths, n_chords) = args
    st = dp_spatial._earth_setup(M_rot, u_arr, m_Zd, g_D, eps_prime, T_nu0, use_debye, eta_bg, depth_km, use_SM,
                                 n_e_earth, anti, n_sun_paths, n_chords, kw['U_LRI_struct'], kw['V_SM_struct'],
                                 kw['use_gpu'], kw['earth_step_scheme'], kw['earth_zenith_average'], kw['earth_sky'],
                                 kw['earth_band_costh'], kw['earth_nodes_per_band'], kw['matter_charge'],
                                 kw['debye_sq_z0'], kw['potential_product'])
    Coef, m_eff, S = st['Coef'], st['m_eff'], st['U_LRI_struct']
    S_signed = np.ascontiguousarray((np.sign(Coef) if Coef != 0.0 else 1.0) * np.asarray(S, dtype=np.complex128))
    tab = dpt.frame_table(M_rot, S_signed, kw['transit_dtheta'])
    coef_abs = abs(float(Coef))
    n_n0, R_H, charge = kw['n_n0_eV3'], kw['R_H_eV_inv'], kw['matter_charge']
    m_bare = m_Zd if kw['debye_sq_z0'] is not None else None
    if charge is None:
        n_gal = dpt.galactic_effective_density(m_eff, n_n0, R_H) if m_eff > 0 else 0.0
        N_sun_q, N_moon_q = N_n_sun, N_n_moon
        n_floor = n_n0
    else:
        import dp_matter
        n_gal = dp_matter.galactic_effective_density(charge, m_eff, n_n0, R_H) if m_eff > 0 else 0.0
        N_sun_q, N_moon_q, _ = dp_matter.point_sources(charge)
        n_floor = dp_matter.cosmic_density(charge, n_n0)
    if m_bare is not None and m_eff > m_bare and m_eff > 0:
        n_gal = n_gal + n_floor * m_eff * m_eff * (yukawa_horizon_inv_m2(m_bare * m_bare, R_H)
                                                   - yukawa_horizon_inv_m2(m_eff * m_eff, R_H))
    n_sun, n_moon = 0.0, 0.0
    if m_eff > 0:
        n_sun = N_sun_q * (m_eff ** 2) / (4.0 * np.pi * d_sun_eV_inv) * np.exp(-m_eff * d_sun_eV_inv)
        n_moon = N_moon_q * (m_eff ** 2) / (4.0 * np.pi * d_moon_eV_inv) * np.exp(-m_eff * d_moon_eV_inv)
    n_bg = n_gal + n_moon
    E_c = np.ascontiguousarray(E_bins, dtype=np.float64)
    F = np.ascontiguousarray(F_arr, dtype=np.float64)
    if kw['arrival'] == "flavor":
        F_pop = np.empty_like(F)
        dpt.flavor_populations(E_c, F, 2.0 * coef_abs, n_gal, tab["Q"], tab["Mp"], tab["s"], tab["floor"], F_pop)
        F = F_pop
    elif kw['arrival'] != "eigen":
        raise ValueError(f"arrival must be 'eigen' or 'flavor', got {kw['arrival']!r}")
    rho = np.empty((len(E_c), 3, 3), dtype=np.complex128)
    dpt.galactic_map(E_c, F, 2.0 * coef_abs, n_bg, tab["Q"], tab["Mp"], tab["s"], tab["floor"], rho)
    return dict(st=st, tab=tab, rho=rho, coef_abs=coef_abs, m_eff=m_eff, n_gal=n_gal, n_sun=n_sun, n_bg=n_bg,
                M_rot=np.ascontiguousarray(M_rot, dtype=np.complex128), depth_km=depth_km,
                n_sun_paths=n_sun_paths, anti=anti)


def _chord_profile(k, costh, N_steps, depth_km, n_amb):
    """One kind's chord: the 'avg' steps' densities (with the ambient one), the SM electrons, the baseline."""
    import dp_spatial
    st = k['st']
    baseline = dp_spatial.get_baseline_earth(depth_km, costh)
    cross = dp_spatial._earth_layer_crossings(baseline, costh, depth_km)
    nbar = dp_spatial.chord_density_seq(st['earth_yk'])(baseline, costh, N_steps, depth_km, n_amb, cross,
                                                       dp_spatial._GL10_X, dp_spatial._GL10_W, st['earth_yk'])
    ne = dp_spatial._sm_electron_seq(st['sm'], baseline, costh, N_steps, depth_km, cross)
    return baseline, np.asarray(nbar, dtype=np.float64), ne


def propagate_earth_spatial_decays(E_bins, F_arr, handovers, G_flavor, U_pmns, m_nu, M, decay_min=DECAY_LOCAL_MIN,
                                   points_per_decade=POINTS_PER_DECADE, stats=None):
    """Both kinds' spatial handover (dp_spatial.propagate_earth_spatial, per kind) with the decays from the Sun on:
    F_arr (2, N, 3) the arrivals (the handovers' populations), handovers [(args, kw)] per kind (the solver's
    arrival_only handover, kw with N_steps_earth); G_flavor, U_pmns, m_nu, M the decays' coupling (flavor basis, the
    whole of it), mixing, masses and mediator mass. Returns per kind what propagate_earth_spatial returns (F_earth, or
    (F_earth, F_bands) with earth_band_costh), or None when the decays' depth bound is below decay_min (the caller then
    runs the old per-kind handover, bit for bit). stats: a dict, filled with the depth bound and the SM-to-new
    potential ratio where the decays act."""
    import dp_spatial
    import dp_transit as dpt
    from dp_core import d_sun_eV_inv
    E = np.ascontiguousarray(E_bins, dtype=np.float64)
    N = len(E)
    ks = [_kind_prefix(E, F_arr[s], *handovers[s]) for s in range(2)]
    kw = handovers[0][1]
    k0 = ks[0]
    coef_abs, m_eff, n_bg, n_sun = k0['coef_abs'], k0['m_eff'], k0['n_bg'], k0['n_sun']
    coef2 = 2.0 * coef_abs
    if coef_abs <= 0.0:
        return None
    st0 = k0['st']
    tabs = [k['tab'] for k in ks]
    N_steps = int(kw['N_steps_earth'])
    depth_km = k0['depth_km']
    # the Sun's paths
    if kw['sun_path_cos'] is None:
        ca, w = dpt.sun_paths(k0['n_sun_paths'])
    else:
        ca, w = np.array([float(kw['sun_path_cos'])]), np.array([1.0])
    t_max = _t_max_paths(tabs[0], E, coef2, n_bg, n_sun, m_eff, d_sun_eV_inv, ca) if n_sun > 0.0 else None
    n_amb = n_bg + n_sun
    # the Earth: the exterior's source (as transit_to_earth) and the chords' profiles
    yk = st0['earth_yk']
    ext_on = dp_spatial.earth_exterior_active(m_eff) and int(yk[0][0]) != dp_spatial._YUKAWA_CONTACT
    if ext_on:
        R_km = float(yk[0][2])
        r_split_km = dp_spatial._EXT_R_SPLIT * R_km
        C_E = dp_spatial._ext_density_cm3(r_split_km, yk) * dp_spatial.cm_inv3_to_eV3
        D_E = r_split_km * dp_spatial._KM_IN_EV_INV
    costh_all = st0['earth_costh']
    prof = [_chord_profile(k0, c, N_steps, depth_km, n_amb) for c in costh_all]
    # the largest coefficient met, for the ladder
    n_max = n_amb
    if t_max is not None:
        for c_, t_ in zip(ca, t_max):
            n_max = max(n_max, n_bg + _path_n(min(max(d_sun_eV_inv * c_, 0.0), t_), n_sun, m_eff, d_sun_eV_inv, c_))
    if ext_on:
        n_max = max(n_max, n_amb + C_E)
    for (_, nbar, _) in prof:
        n_max = max(n_max, float(np.max(nbar)))
    for ext in st0['ext_data']:
        if ext is not None and len(ext[2]):
            n_max = max(n_max, n_amb + float(np.max(ext[2])))
    kinds = [(k['M_rot'], np.ascontiguousarray((np.sign(k['st']['Coef']) if k['st']['Coef'] != 0.0 else 1.0)
                                                * np.asarray(k['st']['U_LRI_struct'], dtype=np.complex128)))
             for k in ks]
    lad = dp_medium.Ladder(E, np.asarray(G_flavor, dtype=np.complex128), np.asarray(U_pmns, dtype=np.complex128),
                           np.asarray(m_nu, dtype=np.float64), float(M), kinds, coef2 * n_max * 1.05)
    dec = _Decayer(E, tabs, lad)
    # the gate: the depth along the Sun's radial path and its closest one, and along the longest chord
    bound = 0.0
    if t_max is not None:
        for p in (0, len(ca) - 1):
            grid = path_grid(n_sun, m_eff, d_sun_eV_inv, float(ca[p]), float(t_max[p]), n_bg, 4)
            bound = max(bound, sum(dec.depth(coef2 * (n_bg + _path_n(0.5 * (a + b), n_sun, m_eff, d_sun_eV_inv,
                                                                       float(ca[p]))), a - b)
                                   for a, b in zip(grid[:-1], grid[1:])))
    for (baseline, nbar, _) in prof:
        L = baseline / N_steps * 1e3 * dp_spatial.m_to_eV_inv
        bound = max(bound, sum(dec.depth(coef2 * float(n), L) for n in nbar))
    if stats is not None:
        stats['depth_bound'] = bound
    if bound < decay_min:
        return None
    # 1. the Sun
    rho = np.stack([k['rho'] for k in ks])
    if t_max is not None:
        rho = source_transit_decays(E, rho, tabs, coef_abs, n_bg, n_sun, m_eff, d_sun_eV_inv, ca, w, lad,
                                    points_per_decade=points_per_decade, t_max=t_max)
    # 2. the Earth's exterior beyond r_split (radial, as transit_to_earth)
    if ext_on:
        rho = source_transit_decays(E, rho, tabs, coef_abs, n_amb, C_E, m_eff, D_E, np.array([-1.0]),
                                    np.array([1.0]), lad, points_per_decade=points_per_decade)
    # 3. the chords: the exterior below r_split, then the 'avg' steps; Strang splitting per step
    H_buf = np.zeros((3, 3), dtype=np.complex128)
    U_buf = np.zeros((3, 3), dtype=np.complex128)
    T_buf = np.zeros((3, 3), dtype=np.complex128)
    sm_ratio = 0.0
    rho_chords = np.zeros((2, len(costh_all), N, 3, 3), dtype=np.complex128)
    for c, costh in enumerate(costh_all):
        r = rho.copy()
        for s in range(2):
            ext = ks[s]['st']['ext_data'][c]
            if ext is not None:
                Ud = ext[0]
                for i in range(N):
                    r[s, i] = Ud @ r[s, i] @ np.conjugate(Ud).T
        ext0 = st0['ext_data'][c]
        if ext0 is not None:
            for j in range(len(ext0[1])):
                L = float(ext0[1][j])
                if L <= 0.0:
                    continue
                for s in range(2):
                    stk = ks[s]['st']
                    V = np.ascontiguousarray((stk['Coef'] * (n_amb + stk['ext_data'][c][2][j])) * stk['U_LRI_struct'],
                                             dtype=np.complex128)
                    _evolve_rho_all_bins(E, r[s], ks[s]['M_rot'], V, 0.5 * L, H_buf, U_buf, T_buf)
                dec(r, coef2 * (n_amb + float(ext0[2][j])), L)
                for s in range(2):
                    stk = ks[s]['st']
                    V = np.ascontiguousarray((stk['Coef'] * (n_amb + stk['ext_data'][c][2][j])) * stk['U_LRI_struct'],
                                             dtype=np.complex128)
                    _evolve_rho_all_bins(E, r[s], ks[s]['M_rot'], V, 0.5 * L, H_buf, U_buf, T_buf)
        baseline, nbar, ne = prof[c]
        L = baseline / N_steps * 1e3 * dp_spatial.m_to_eV_inv
        Vs = []
        for s in range(2):
            stk = ks[s]['st']
            sm = stk['sm']
            Vs.append([np.ascontiguousarray((stk['Coef'] * nbar[j]) * stk['U_LRI_struct'] + stk['V_SM']
                                            + (sm[0] * ne[j] if sm is not None else 0.0)) for j in range(N_steps)])
        for j in range(N_steps):
            for s in range(2):
                _evolve_rho_all_bins(E, r[s], ks[s]['M_rot'], Vs[s][j], 0.5 * L, H_buf, U_buf, T_buf)
            cj = coef2 * float(nbar[j])
            if dec.depth(cj, L) > decay_min * 1e-3:
                # the decays use the new potential's eigenstates: record the SM's share where they act
                vsm = float(np.max(np.abs(Vs[0][j] - (ks[0]['st']['Coef'] * nbar[j]) * ks[0]['st']['U_LRI_struct'])))
                vnew = coef_abs * float(nbar[j]) * float(np.max(np.abs(np.linalg.eigvalsh(st0['U_LRI_struct']))))
                sm_ratio = max(sm_ratio, vsm / max(vnew, 1e-300))
                dec(r, cj, L)
            for s in range(2):
                _evolve_rho_all_bins(E, r[s], ks[s]['M_rot'], Vs[s][j], 0.5 * L, H_buf, U_buf, T_buf)
        rho_chords[:, c] = r
    if stats is not None:
        stats['sm_over_new'] = sm_ratio
    out = []
    for s in range(2):
        stk = ks[s]['st']
        avg = dp_spatial.average_earth_chords(rho_chords[s], costh_all, stk['Coef'], stk['U_LRI_struct'], depth_km,
                                              n_amb, m_eff, stk['earth_yk'], kw['earth_zenith_average'])
        F_earth = np.real(np.diagonal(avg, axis1=1, axis2=2)).copy()
        if stk['earth_band_costh'] is not None:
            bands = dp_spatial.average_earth_chords_bands(rho_chords[s], costh_all, stk['earth_band_costh'],
                                                          stk['Coef'], stk['U_LRI_struct'], depth_km, n_amb, m_eff,
                                                          stk['earth_yk'], kw['earth_zenith_average'])
            out.append((F_earth, np.real(np.diagonal(bands, axis1=2, axis2=3)).copy()))
        else:
            out.append(F_earth)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Batched: several arrivals (the declination bands x the runs of a point) through the same Sun and Earth. The coherent
# propagators of each segment and step are computed once and applied to every input; the decays act per input.

@njit(cache=True, parallel=True)
def _props_all(E, coef2, n_bg, C, m, D, ca, t_a, t_b, tabs_sig, tabs_nu, tabs_W, tabs_K, Qs, Mps, ss, floors, glx,
               glw, P):
    """The coherent propagators of every bin of both kinds from t_a to t_b along one path: P (2, N, 3, 3)."""
    N = E.shape[0]
    for x in prange(2 * N):
        k = x // N
        i = x - k * N
        dummy = np.zeros((3, 3), dtype=np.complex128)
        out = np.empty((3, 3), dtype=np.complex128)
        _march_between(E[i], E[i] * coef2, n_bg, C, m, D, ca, t_a, t_b, dummy, tabs_sig[k], tabs_nu[k], tabs_W[k],
                       tabs_K[k], Qs[k], Mps[k], ss[k], floors[k], glx, glw, out, 1)
        for a in range(3):
            for b in range(3):
                P[k, i, a, b] = out[a, b]


@njit(cache=True, parallel=True)
def _apply_props(rho, P):
    """rho (B, 2, N, 3, 3) <- P rho P^dag per kind and bin, Hermitian kept."""
    B = rho.shape[0]
    N = rho.shape[2]
    for x in prange(B * 2 * N):
        bb = x // (2 * N)
        y = x - bb * 2 * N
        k = y // N
        i = y - k * N
        T = np.empty((3, 3), dtype=np.complex128)
        for a in range(3):
            for b in range(3):
                acc = 0.0 + 0.0j
                for q in range(3):
                    acc += P[k, i, a, q] * rho[bb, k, i, q, b]
                T[a, b] = acc
        for a in range(3):
            for b in range(a, 3):
                acc = 0.0 + 0.0j
                for q in range(3):
                    acc += T[a, q] * np.conjugate(P[k, i, b, q])
                if a == b:
                    rho[bb, k, i, a, a] = complex(acc.real, 0.0)
                else:
                    rho[bb, k, i, a, b] = acc
                    rho[bb, k, i, b, a] = np.conjugate(acc)


@njit(cache=True)
def _frames_widths(E, c, Qs, Mps, ss, floors, lad, x0, W0, W1, Wf):
    """The local eigenbases of every bin of both kinds at sigma = E c (Wf) and the widths (W0, W1)."""
    N = E.shape[0]
    nu = np.empty(3)
    dp_medium.widths(lad, x0, E, W0, W1)
    for k in range(2):
        for i in range(N):
            frame_at(Qs[k], Mps[k], ss[k], floors[k], E[i] * c, nu, Wf[k, i])


@njit(cache=True)
def _decay_one(E, h_len, rho, lad, x0, W0, W1, F0, F1, Wf, pend, acc, add, sub, act):
    """_decay_at on one input (rho (2, N, 3, 3)) with the eigenbases and widths given (_frames_widths)."""
    N = E.shape[0]
    T = np.empty((3, 3), dtype=np.complex128)
    Re = np.empty((3, 3), dtype=np.complex128)
    for k in range(2):
        for i in range(N):
            _sandwich(Wf[k, i], rho[k, i], Re, T, True)
            for a in range(3):
                for b in range(3):
                    if a != b:
                        ga = W0[i, a] if k == 0 else W1[i, a]
                        gb = W0[i, b] if k == 0 else W1[i, b]
                        ga = ga if ga > 0.0 else 0.0
                        gb = gb if gb > 0.0 else 0.0
                        Re[a, b] *= np.exp(-0.5 * (ga + gb) * h_len)
            for a in range(3):
                if k == 0:
                    F0[i, a] = Re[a, a].real
                else:
                    F1[i, a] = Re[a, a].real
            for a in range(3):
                for b in range(3):
                    rho[k, i, a, b] = Re[a, b]
    dp_medium.decay_sweep(lad, x0, E, F0, F1, h_len, pend, acc, add, sub, act)
    for k in range(2):
        for i in range(N):
            for a in range(3):
                for b in range(3):
                    Re[a, b] = rho[k, i, a, b]
            for a in range(3):
                Re[a, a] = complex(F0[i, a] if k == 0 else F1[i, a], 0.0)
            _sandwich(Wf[k, i], Re, rho[k, i], T, False)


@njit(cache=True, parallel=True)
def _decay_batch(E, h_len, rho_b, lad, x0, W0, W1, Wf, F0b, F1b, pend_b, acc_b, add_b, sub_b, act_b):
    """_decay_one on every input of rho_b (B, 2, N, 3, 3) in parallel, each with its own work arrays."""
    for b in prange(rho_b.shape[0]):
        _decay_one(E, h_len, rho_b[b], lad, x0, W0, W1, F0b[b], F1b[b], Wf, pend_b[b], acc_b[b], add_b[b], sub_b[b],
                   act_b[b])


#: a decay step whose largest depth (width x length, over bins, states and kinds) is below this is skipped: its
#: effect on any population or coherence is below it
DEPTH_SKIP = 1e-10


class _BatchDecayer(_Decayer):
    """The decays at c over L on a batch of inputs (B, 2, N, 3, 3): eigenbases and widths once, decays per input (in
    parallel); steps with a depth below DEPTH_SKIP skipped."""

    def _work(self, B):
        if getattr(self, '_B', None) != B:
            pend, acc, add, sub, act = self.buf
            N = len(self.E)
            self._B = B
            self._wb = (np.zeros((B, N, 3)), np.zeros((B, N, 3)), np.zeros((B,) + pend.shape),
                        np.zeros((B,) + acc.shape), np.zeros((B,) + add.shape), np.zeros((B,) + sub.shape),
                        np.zeros((B,) + act.shape, dtype=np.bool_))
        return self._wb

    def __call__(self, rho_b, c, L):
        if L <= 0.0:
            return
        x0 = self.lad.coord(c)
        _frames_widths(self.E, c, self.Qs, self.Mps, self.ss, self.floors, self.lad.arrays, x0, self.W0, self.W1,
                       self.Wf)
        if max(float(self.W0.max()), float(self.W1.max()), 0.0) * L < DEPTH_SKIP:
            return
        _decay_batch(self.E, L, rho_b, self.lad.arrays, x0, self.W0, self.W1, self.Wf, *self._work(rho_b.shape[0]))


def source_transit_decays_batch(E_bins, rho_in, tabs, coef_abs, n_bg, C, m, D, ca, w, lad,
                                points_per_decade=POINTS_PER_DECADE, t_max=None):
    """source_transit_decays for a batch of inputs rho_in (B, 2, N, 3, 3): per path and segment the coherent
    propagators once, the decays per input. Returns (B, 2, N, 3, 3)."""
    E = np.ascontiguousarray(E_bins, dtype=np.float64)
    N = len(E)
    coef2 = 2.0 * float(coef_abs)
    if t_max is None:
        t_max = _t_max_paths(tabs[0], E, coef2, n_bg, C, m, D, ca)
    targs = (tuple(np.ascontiguousarray(t["sig"]) for t in tabs), tuple(t["nu"] for t in tabs),
             tuple(t["W"] for t in tabs), tuple(t["K"] for t in tabs))
    Qs, Mps, ss, floors = _kind_tabs(tabs)
    dec = _BatchDecayer(E, tabs, lad)
    P = np.empty((2, N, 3, 3), dtype=np.complex128)
    out = np.zeros_like(rho_in)
    for p in range(len(ca)):
        cp = float(ca[p])
        rho = np.array(rho_in, dtype=np.complex128, copy=True)
        grid = path_grid(C, m, D, cp, float(t_max[p]), n_bg, points_per_decade)
        for ta, tb in zip(grid[:-1], grid[1:]):
            tm = 0.5 * (ta + tb)
            _props_all(E, coef2, n_bg, C, m, D, cp, ta, tm, *targs, Qs, Mps, ss, floors, _GLX8, _GLW8, P)
            _apply_props(rho, P)
            dec(rho, coef2 * (n_bg + _path_n(tm, C, m, D, cp)), ta - tb)
            _props_all(E, coef2, n_bg, C, m, D, cp, tm, tb, *targs, Qs, Mps, ss, floors, _GLX8, _GLW8, P)
            _apply_props(rho, P)
        out += float(w[p]) * rho
    return out


@njit(cache=True, parallel=True)
def _step_props(E, M_rot, V, L, U):
    """exp(-i (M_rot / 2E + V) L) per bin (dp_spatial's step propagator), U (N, 3, 3)."""
    N = E.shape[0]
    for i in prange(N):
        H = np.empty((3, 3), dtype=np.complex128)
        Ui = np.empty((3, 3), dtype=np.complex128)
        inv2E = 1.0 / (2.0 * E[i])
        for a in range(3):
            for b in range(3):
                H[a, b] = inv2E * M_rot[a, b] + V[a, b]
        propagator_3x3(H, L, Ui)
        for a in range(3):
            for b in range(3):
                U[i, a, b] = Ui[a, b]


class LocalHandover:
    """The spatial handover of both kinds with the decays (module notes), for one point: built once from the solver's
    arrival_only handovers [(args, kw)] per kind and the decays' coupling (G_flavor in the flavor basis, the whole of
    it), mixing U_pmns, masses m_nu and mediator mass M. .active: the decays' depth bound reaches decay_min (else the
    old per-kind handover is to run). Inputs are the handovers' populations, (B, 2, N, 3) for a batch."""

    def __init__(self, E_bins, handovers, G_flavor, U_pmns, m_nu, M, decay_min=DECAY_LOCAL_MIN,
                 points_per_decade=POINTS_PER_DECADE):
        import dp_spatial
        import dp_transit as dpt
        from dp_core import d_sun_eV_inv
        self.E = E = np.ascontiguousarray(E_bins, dtype=np.float64)
        N = len(E)
        self.handovers = handovers
        self.ks = ks = [_kind_prefix(E, np.zeros((N, 3)), *handovers[s]) for s in range(2)]
        self.kw = kw = handovers[0][1]
        k0 = ks[0]
        self.coef_abs, self.m_eff, self.n_bg, self.n_sun = k0['coef_abs'], k0['m_eff'], k0['n_bg'], k0['n_sun']
        self.coef2 = coef2 = 2.0 * self.coef_abs
        self.ppd = points_per_decade
        self.st0 = st0 = k0['st']
        self.tabs = [k['tab'] for k in ks]
        self.N_steps = int(kw['N_steps_earth'])
        self.depth_km = k0['depth_km']
        self.bound = 0.0
        self.active = False
        self.stats = {}
        if self.coef_abs <= 0.0:
            return
        if kw['sun_path_cos'] is None:
            self.ca, self.w = dpt.sun_paths(k0['n_sun_paths'])
        else:
            self.ca, self.w = np.array([float(kw['sun_path_cos'])]), np.array([1.0])
        self.D = d_sun_eV_inv
        self.t_max = (_t_max_paths(self.tabs[0], E, coef2, self.n_bg, self.n_sun, self.m_eff, d_sun_eV_inv, self.ca)
                      if self.n_sun > 0.0 else None)
        self.n_amb = n_amb = self.n_bg + self.n_sun
        yk = st0['earth_yk']
        self.ext_on = dp_spatial.earth_exterior_active(self.m_eff) and int(yk[0][0]) != dp_spatial._YUKAWA_CONTACT
        if self.ext_on:
            R_km = float(yk[0][2])
            r_split_km = dp_spatial._EXT_R_SPLIT * R_km
            self.C_E = dp_spatial._ext_density_cm3(r_split_km, yk) * dp_spatial.cm_inv3_to_eV3
            self.D_E = r_split_km * dp_spatial._KM_IN_EV_INV
        self.costh = np.asarray(st0['earth_costh'], dtype=np.float64)
        self.prof = [_chord_profile(k0, c, self.N_steps, self.depth_km, n_amb) for c in self.costh]
        n_max = n_amb
        if self.t_max is not None:
            for c_, t_ in zip(self.ca, self.t_max):
                n_max = max(n_max, self.n_bg + _path_n(min(max(d_sun_eV_inv * c_, 0.0), t_), self.n_sun, self.m_eff,
                                                       d_sun_eV_inv, c_))
        if self.ext_on:
            n_max = max(n_max, n_amb + self.C_E)
        for (_, nbar, _) in self.prof:
            n_max = max(n_max, float(np.max(nbar)))
        for ext in st0['ext_data']:
            if ext is not None and len(ext[2]):
                n_max = max(n_max, n_amb + float(np.max(ext[2])))
        kinds = [(k['M_rot'], np.ascontiguousarray((np.sign(k['st']['Coef']) if k['st']['Coef'] != 0.0 else 1.0)
                                                    * np.asarray(k['st']['U_LRI_struct'], dtype=np.complex128)))
                 for k in ks]
        self.lad = dp_medium.Ladder(E, np.asarray(G_flavor, dtype=np.complex128),
                                    np.asarray(U_pmns, dtype=np.complex128), np.asarray(m_nu, dtype=np.float64),
                                    float(M), kinds, coef2 * n_max * 1.05)
        self.dec = _BatchDecayer(E, self.tabs, self.lad)
        bound = 0.0
        if self.t_max is not None:
            for p in (0, len(self.ca) - 1):
                cp = float(self.ca[p])
                grid = path_grid(self.n_sun, self.m_eff, d_sun_eV_inv, cp, float(self.t_max[p]), self.n_bg, 4)
                bound = max(bound, sum(self.dec.depth(coef2 * (self.n_bg + _path_n(0.5 * (a + b), self.n_sun,
                                                                                   self.m_eff, d_sun_eV_inv, cp)),
                                                      a - b) for a, b in zip(grid[:-1], grid[1:])))
        for (baseline, nbar, _) in self.prof:
            L = baseline / self.N_steps * 1e3 * dp_spatial.m_to_eV_inv
            bound = max(bound, sum(self.dec.depth(coef2 * float(n), L) for n in nbar))
        self.bound = bound
        self.stats['depth_bound'] = bound
        self.active = bound >= decay_min

    def arrivals(self, F_b):
        """The inputs (B, 2, N, 3) as density matrices at the Galaxy's and the Moon's potential (transit_to_earth)."""
        import dp_transit as dpt
        B = F_b.shape[0]
        rho = np.empty((B, 2, len(self.E), 3, 3), dtype=np.complex128)
        for b in range(B):
            for s in range(2):
                t = self.tabs[s]
                F = np.ascontiguousarray(F_b[b, s], dtype=np.float64)
                if self.kw['arrival'] == "flavor":
                    Fp = np.empty_like(F)
                    dpt.flavor_populations(self.E, F, self.coef2, self.ks[s]['n_gal'], t["Q"], t["Mp"], t["s"],
                                           t["floor"], Fp)
                    F = Fp
                dpt.galactic_map(self.E, F, self.coef2, self.n_bg, t["Q"], t["Mp"], t["s"], t["floor"], rho[b, s])
        return rho

    def surface(self, rho_b):
        """The Sun and the Earth's exterior beyond r_split, with the decays, on a batch (B, 2, N, 3, 3)."""
        if self.t_max is not None:
            rho_b = source_transit_decays_batch(self.E, rho_b, self.tabs, self.coef_abs, self.n_bg, self.n_sun,
                                                self.m_eff, self.D, self.ca, self.w, self.lad,
                                                points_per_decade=self.ppd, t_max=self.t_max)
        if self.ext_on:
            rho_b = source_transit_decays_batch(self.E, rho_b, self.tabs, self.coef_abs, self.n_amb, self.C_E,
                                                self.m_eff, self.D_E, np.array([-1.0]), np.array([1.0]), self.lad,
                                                points_per_decade=self.ppd)
        return rho_b

    def chords(self, rho_b, idx):
        """The chords idx (indices into .costh) of a batch at the surface: (B, 2, len(idx), N, 3, 3)."""
        import dp_spatial
        E, N, ks, n_amb = self.E, len(self.E), self.ks, self.n_amb
        B = rho_b.shape[0]
        out = np.zeros((B, 2, len(idx), N, 3, 3), dtype=np.complex128)
        U = np.empty((2, N, 3, 3), dtype=np.complex128)
        sm_ratio = self.stats.get('sm_over_new', 0.0)
        s_new = float(np.max(np.abs(np.linalg.eigvalsh(self.st0['U_LRI_struct']))))
        for q, c in enumerate(idx):
            r = rho_b.copy()
            ext0 = self.st0['ext_data'][c]
            if ext0 is not None:
                for s in range(2):
                    U[s] = ks[s]['st']['ext_data'][c][0][None, :, :]
                _apply_props(r, U)
                for j in range(len(ext0[1])):
                    L = float(ext0[1][j])
                    if L <= 0.0:
                        continue
                    for s in range(2):
                        stk = ks[s]['st']
                        V = np.ascontiguousarray((stk['Coef'] * (n_amb + stk['ext_data'][c][2][j]))
                                                 * stk['U_LRI_struct'], dtype=np.complex128)
                        _step_props(E, ks[s]['M_rot'], V, 0.5 * L, U[s])
                    _apply_props(r, U)
                    self.dec(r, self.coef2 * (n_amb + float(ext0[2][j])), L)
                    _apply_props(r, U)
            baseline, nbar, ne = self.prof[c]
            L = baseline / self.N_steps * 1e3 * dp_spatial.m_to_eV_inv
            for j in range(self.N_steps):
                for s in range(2):
                    stk = ks[s]['st']
                    sm = stk['sm']
                    V = np.ascontiguousarray((stk['Coef'] * nbar[j]) * stk['U_LRI_struct'] + stk['V_SM']
                                             + (sm[0] * ne[j] if sm is not None else 0.0))
                    _step_props(E, ks[s]['M_rot'], V, 0.5 * L, U[s])
                _apply_props(r, U)
                cj = self.coef2 * float(nbar[j])
                if self.dec.depth(cj, L) > 1e-9:
                    stk = ks[0]['st']
                    vsm = float(np.max(np.abs(stk['V_SM'] + (stk['sm'][0] * ne[j] if stk['sm'] is not None
                                                                else 0.0))))
                    sm_ratio = max(sm_ratio, vsm / max(self.coef_abs * float(nbar[j]) * s_new, 1e-300))
                    self.dec(r, cj, L)
                _apply_props(r, U)
            out[:, :, q] = r
        self.stats['sm_over_new'] = sm_ratio
        return out

    def average(self, rho_chords, idx, band_costh=None):
        """Per kind: the zenith average of the chords idx (rho_chords (2, len(idx), N, 3, 3)), and the bands'
        averages over band_costh (each band's edges among the chords). Returns [(F_whole, F_bands or None)]."""
        import dp_spatial
        out = []
        costh = self.costh[idx]
        for s in range(2):
            stk = self.ks[s]['st']
            avg = dp_spatial.average_earth_chords(rho_chords[s], costh, stk['Coef'], stk['U_LRI_struct'],
                                                  self.depth_km, self.n_amb, self.m_eff, stk['earth_yk'],
                                                  self.kw['earth_zenith_average'])
            F = np.real(np.diagonal(avg, axis1=1, axis2=2)).copy()
            Fb = None
            if band_costh is not None:
                bands = dp_spatial.average_earth_chords_bands(rho_chords[s], costh, band_costh, stk['Coef'],
                                                              stk['U_LRI_struct'], self.depth_km, self.n_amb,
                                                              self.m_eff, stk['earth_yk'],
                                                              self.kw['earth_zenith_average'])
                Fb = np.real(np.diagonal(bands, axis1=2, axis2=3)).copy()
            out.append((F, Fb))
        return out

    def run(self, F_arr):
        """One input (2, N, 3), every chord: per kind what propagate_earth_spatial returns."""
        rho = self.surface(self.arrivals(np.asarray(F_arr)[None]))
        idx = np.arange(len(self.costh))
        rc = self.chords(rho, idx)[0]
        band = self.ks[0]['st']['earth_band_costh']
        res = self.average(rc, idx, band)
        return [(F, Fb) if band is not None else F for F, Fb in res]

    def run_bands(self, F_bands):
        """The Galaxy crossing's inputs per declination band, F_bands (B, N_b, 2, N, 3) for B runs, each band's input
        through the Sun and the band's own chords: returns (B, N_b, 2, N, 3) the bands' fluxes per kind."""
        band = np.asarray(self.ks[0]['st']['earth_band_costh'], dtype=np.float64)
        Bn, Nb = F_bands.shape[0], F_bands.shape[1]
        if Nb != len(band) - 1:
            raise ValueError("run_bands: one input per band of the handovers' earth_band_costh")
        rho = self.surface(self.arrivals(F_bands.reshape((Bn * Nb,) + F_bands.shape[2:]))).reshape(
            (Bn, Nb, 2, len(self.E), 3, 3))
        out = np.zeros((Bn, Nb, 2, len(self.E), 3))
        for b in range(Nb):
            idx = np.where((self.costh >= band[b] - 1e-12) & (self.costh <= band[b + 1] + 1e-12))[0]
            rc = self.chords(rho[:, b], idx)
            for r in range(Bn):
                res = self.average(rc[r], idx, band[b:b + 2])
                for s in range(2):
                    out[r, b, s] = res[s][1][0]
        return out
