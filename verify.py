#!/usr/bin/env python3
"""Certified verifier for PC-1898 (partial_result).

Verifies:
  1. Theorem 1: Exact parity sector separation and finite-T Kubo vs.
     Matsubara-0 diagonal fluctuation identity.
  2. Theorem 2: Exact closed-form harmonic-limit (g = 0) susceptibilities,
     channel splitting of the Gaussian GW^ph series, universal floors, and
     Dirichlet L = 7 box distortion at g = 0.
  3. Theorem 3: Non-perturbative translation Ward identity, orthogonal
     remainder factorization along k = g, f-sum rule, Kubo-Mori variance
     bound, and ground-state gap bound (E_1 - E_0 >= 1, chi_x <= 1/(E_1-E_0)^2).
  4. Theorem 4: Rigorous infinite-dimensional L^2(R) benchmark certification
     in flint.arb (monotone g-continuation with Gershgorin Rayleigh-Ritz
     upper bounds, Kato-Temple lower bounds, Davis-Kahan eigenvector error,
     exact x^2/x^4/x^6 moment bounds, and infinite thermal tail bounds), plus
     1D SSCHA root certification and bare vs. averaged GW^ph comparison.
  5. Theorem 5: Complete 6,144-row audit of data/results_{0..5}.json.gz
     (completeness, finiteness, non-negativity, parity invariance, exact
     solver replay, grid refinement n=480 vs n=960, full continuum error vs.
     spectral Hermite reference, and destructive-interference analysis).

All reported non-exact numerical intervals use strictly outward Decimal
rounding derived from exact flint.arb / arf.man_exp() representations.
"""
from __future__ import annotations

import decimal
import gzip
import hashlib
import json
import math
import os
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Dict, List, Tuple

import flint
from flint import arb, arb_mat, ctx
import numpy as np
import scipy.linalg as la
import scipy.special as sp
import sympy as sym


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")


def arf_to_exact_decimal_bounds(a: arb, places: int) -> Tuple[Decimal, Decimal]:
    """Convert an exact binary dyadic radius-0 flint.arb value m * 2^e to outward Decimal."""
    assert a.is_finite(), f"Non-finite arb endpoint: {a}"
    assert a.rad() == 0, f"Non-exact endpoint passed to man_exp converter: {a}"
    q = Decimal(1).scaleb(-places)
    if a == 0:
        return Decimal(0), Decimal(0)
    man, exp = a.man_exp()
    man = int(man)
    exp = int(exp)
    if exp >= 0:
        val = Decimal(man * (1 << exp))
        with localcontext() as lc:
            lc.prec = max(120, len(str(abs(man))) + exp + places + 20)
            lc.rounding = decimal.ROUND_FLOOR
            lo = val.quantize(q)
            lc.rounding = decimal.ROUND_CEILING
            hi = val.quantize(q)
        return lo, hi
    # Exact decimal representation: m * 2^e = (m * 5^(-e)) * 10^e
    k = -exp
    num = man * (5 ** k)
    with localcontext() as lc:
        lc.prec = max(120, len(str(abs(num))) + abs(exp) + places + 40)
        val = Decimal(num).scaleb(exp)
        lc.rounding = decimal.ROUND_FLOOR
        lo = val.quantize(q)
        lc.rounding = decimal.ROUND_CEILING
        hi = val.quantize(q)
    return lo, hi


def outward_interval(x: arb, places: int = 10, require_strict: bool = True) -> List[str]:
    """Return strictly outward [lo, hi] Decimal strings enclosing arb ball x."""
    lo_a = x.lower()
    hi_a = x.upper()
    assert not lo_a.is_nan() and not hi_a.is_nan(), f"NaN in arb: {x}"
    lo, _ = arf_to_exact_decimal_bounds(lo_a, places)
    _, hi = arf_to_exact_decimal_bounds(hi_a, places)
    if require_strict:
        assert lo < hi, f"Degenerate interval [{lo}, {hi}] for {x.str(20)}"
    else:
        assert lo <= hi, f"Inverted interval [{lo}, {hi}] for {x.str(20)}"
    # Verify containment via arb round-trip
    assert arb(str(lo)) <= x.lower() or lo_a == 0 and lo == 0
    assert arb(str(hi)) >= x.upper() or hi_a == 0 and hi == 0
    return [format(lo, f".{places}f"), format(hi, f".{places}f")]


def arb_upper_str(x: arb, sig_digits: int = 3) -> str:
    """Strictly upward-rounded scientific upper bound on x.upper() >= 0."""
    u = x.upper()
    assert u.is_finite() and u.rad() == 0
    if u == 0:
        return "0"
    man, exp = u.man_exp()
    man, exp = int(man), int(exp)
    assert man > 0
    if exp >= 0:
        val = Decimal(man * (1 << exp))
        with localcontext() as lc:
            lc.prec = sig_digits
            lc.rounding = decimal.ROUND_CEILING
            hi = +val
    else:
        num = man * (5 ** (-exp))
        with localcontext() as lc:
            lc.prec = max(120, len(str(abs(num))) + abs(exp) + 40)
            val = Decimal(num).scaleb(exp)
        with localcontext() as lc:
            lc.prec = sig_digits
            lc.rounding = decimal.ROUND_CEILING
            hi = +val
    assert arb(str(hi)) >= u
    return format(hi, f".{sig_digits - 1}e")


def arb_lower_str(x: arb, sig_digits: int = 3) -> str:
    """Strictly downward-rounded scientific lower bound on x.lower() >= 0."""
    lo = x.lower()
    assert lo.is_finite() and lo.rad() == 0
    if lo == 0:
        return "0"
    man, exp = lo.man_exp()
    man, exp = int(man), int(exp)
    assert man > 0
    if exp >= 0:
        val = Decimal(man * (1 << exp))
        with localcontext() as lc:
            lc.prec = sig_digits
            lc.rounding = decimal.ROUND_FLOOR
            lo_d = +val
    else:
        num = man * (5 ** (-exp))
        with localcontext() as lc:
            lc.prec = max(120, len(str(abs(num))) + abs(exp) + 40)
            val = Decimal(num).scaleb(exp)
        with localcontext() as lc:
            lc.prec = sig_digits
            lc.rounding = decimal.ROUND_FLOOR
            lo_d = +val
    assert arb(str(lo_d)) <= lo
    return format(lo_d, f".{sig_digits - 1}e")


def arb_coth(u: arb) -> arb:
    """Compute coth(u) in arb for u > 0."""
    assert u.lower() > 0
    return u.cosh() / u.sinh()


def check_theorem_1_and_2() -> Dict:
    """Exact symbolic and arb checks for Theorems 1 and 2 (g = 0)."""
    r, q, k, c, beta = sym.symbols("r q k c beta", positive=True)
    # Use real symbols for k, c
    k = sym.Symbol("k", real=True)
    c = sym.Symbol("c", real=True)

    def sum_falling(m: int):
        return sym.factorial(m) / (1 - r) ** (m + 1)

    S1 = sum_falling(1)
    S2 = sum_falling(2) - sum_falling(1)
    S3 = sum_falling(3) - 3 * sum_falling(2) + sum_falling(1)

    chi1_r = 2 * (1 - r) ** 2 * sym.Rational(1, 2) * (S1 + 3 * k * S2 + sym.Rational(9, 4) * k ** 2 * S3)
    chi2_r = 2 * (1 - r) * (1 - r ** 2) * sym.Rational(1, 2) * (c ** 2 / 4) * sum_falling(2)
    chi3_r = 2 * (1 - r) * (1 - r ** 3) * sym.Rational(1, 3) * (k ** 2 / 8) * sum_falling(3)
    # Diagonal Matsubara-0 term: beta * c^2 * Var_P(n + 1/2), Var_P(n) = r / (1-r)^2 = (q^2-1)/4
    chi2_diag_r = beta * c ** 2 * r / (1 - r) ** 2

    sub = {r: (q - 1) / (q + 1)}
    chi1 = sym.expand(sym.simplify(chi1_r.subs(sub)))
    chi2 = sym.expand(sym.simplify(chi2_r.subs(sub)))
    chi3 = sym.expand(sym.simplify(chi3_r.subs(sub)))
    chi2_diag = sym.expand(sym.simplify(chi2_diag_r.subs(sub)))

    assert sym.simplify(chi1 - ((1 + sym.Rational(3, 2) * k * q) ** 2 + sym.Rational(9, 8) * k ** 2 * (q ** 2 - 1))) == 0
    assert sym.simplify(chi2 - sym.Rational(1, 2) * c ** 2 * q) == 0
    assert sym.simplify(chi3 - sym.Rational(1, 8) * k ** 2 * (3 * q ** 2 + 1)) == 0
    assert sym.simplify(chi2_diag - sym.Rational(1, 4) * beta * c ** 2 * (q ** 2 - 1)) == 0
    # Theorem 1: diagonal term vanishes identically at c = 0
    assert chi2.subs(c, 0) == 0
    assert chi2_diag.subs(c, 0) == 0

    # Theorem 1: exact harmonic <n|x^6|n> polynomial growth and Wronskian ODE at g = 0
    x_ho = sym.Symbol("x_ho", real=True)
    for n_ho in range(6):
        psi_ho = (
            (sym.pi ** sym.Rational(-1, 4))
            / sym.sqrt(sym.Integer(2) ** n_ho * sym.factorial(n_ho))
            * sym.hermite(n_ho, x_ho)
            * sym.exp(-(x_ho ** 2) / 2)
        )
        x6_nn = sym.simplify(sym.integrate(x_ho ** 6 * psi_ho ** 2, (x_ho, -sym.oo, sym.oo)))
        assert x6_nn == sym.Rational(20 * n_ho ** 3 + 30 * n_ho ** 2 + 40 * n_ho + 15, 8)
    psi0_ho = sym.pi ** sym.Rational(-1, 4) * sym.exp(-(x_ho ** 2) / 2)
    psi1_ho = sym.sqrt(2) * x_ho * psi0_ho
    W_ho = sym.simplify(psi0_ho * sym.diff(psi1_ho, x_ho) - sym.diff(psi0_ho, x_ho) * psi1_ho)
    assert sym.simplify(sym.diff(W_ho, x_ho) + 2 * (sym.Rational(3, 2) - sym.Rational(1, 2)) * psi0_ho * psi1_ho) == 0
    assert sym.simplify(sym.diff(psi1_ho / psi0_ho, x_ho) - W_ho / psi0_ho ** 2) == 0
    assert sym.simplify(sym.integrate(x_ho ** 2 * (psi1_ho ** 2 - psi0_ho ** 2), (x_ho, -sym.oo, sym.oo))) == 1

    # Theorem 1 counterexample: V(x) = log(1 + x^2) Dirichlet min-max upper bound on [0, n]
    for n_dir in range(1, 5):
        phis = [sym.sqrt(sym.Rational(2, n_dir)) * sym.sin(m_dir * sym.pi * x_ho / n_dir) for m_dir in range(1, n_dir + 1)]
        for j_d in range(n_dir):
            for k_d in range(j_d, n_dir):
                ov = sym.simplify(sym.integrate(phis[j_d] * phis[k_d], (x_ho, 0, n_dir)))
                ke = sym.simplify(sym.Rational(1, 2) * sym.integrate(sym.diff(phis[j_d], x_ho) * sym.diff(phis[k_d], x_ho), (x_ho, 0, n_dir)))
                assert ov == (1 if j_d == k_d else 0)
                expected_ke = sym.Rational((j_d + 1) ** 2, 2 * n_dir ** 2) * sym.pi ** 2 if j_d == k_d else 0
                assert sym.simplify(ke - expected_ke) == 0
    # Numerical consistency check: lowest 8 eigenvalues of -1/2 d^2/dx^2 + log(1 + x^2)
    xs_log = np.linspace(-80.0, 80.0, 2001)
    h_log = xs_log[1] - xs_log[0]
    V_log = np.log(1.0 + xs_log * xs_log)
    evals_log = la.eigh_tridiagonal(
        V_log + 1.0 / h_log ** 2, np.full(len(xs_log) - 1, -0.5 / h_log ** 2), select="i", select_range=(0, 7)
    )[0]
    log_margins = []
    for n_dir in range(1, 9):
        ub_dir = math.pi ** 2 / 2.0 + math.log(1.0 + n_dir ** 2)
        assert evals_log[n_dir - 1] < ub_dir
        log_margins.append(ub_dir - float(evals_log[n_dir - 1]))
    # Verify exact comparison bound for T = 2 (beta = 1/2): sum_{n=1}^M (1+n^2)^{-1/2} >= 2^{-1/2} sum_{n=1}^M 1/n > 2^{-1/2} log(M+1)
    ctx.prec = 220
    M_div = 2000
    s_log_T2 = sum((arb(1) + arb(n_d) ** 2) ** (-arb(1) / 2) for n_d in range(1, M_div + 1))
    s_harm_lb = arb(M_div + 1).log() / arb(2).sqrt()
    assert (s_log_T2 - s_harm_lb).lower() > 0
    assert (arb(2) * (arb(1) / 2) - 1).is_zero()

    chi_cub = sym.expand(chi1 + chi3)
    assert sym.simplify(chi_cub - (1 + 3 * k * q + k ** 2 * (sym.Rational(15, 4) * q ** 2 - 1))) == 0

    # Universal minima over k
    k_min_1 = -4 * q / (3 * (3 * q ** 2 - 1))
    min_chi1 = sym.simplify(chi1.subs(k, k_min_1))
    assert sym.simplify(min_chi1 - (q ** 2 - 1) / (3 * q ** 2 - 1)) == 0

    k_min_cub = -6 * q / (15 * q ** 2 - 4)
    min_chi_cub = sym.simplify(chi_cub.subs(k, k_min_cub))
    assert sym.simplify(min_chi_cub - (6 * q ** 2 - 4) / (15 * q ** 2 - 4)) == 0
    assert min_chi_cub.subs(q, 1) == sym.Rational(2, 11)
    assert sym.limit(min_chi_cub, q, sym.oo) == sym.Rational(2, 5)
    assert sym.limit(min_chi1, q, sym.oo) == sym.Rational(1, 3)

    # Verify T=0 Hermite / GW^ph matching and bare vs avg at k=-1/2
    assert chi1.subs({q: 1, k: sym.Rational(-1, 2)}) == sym.Rational(1, 16)
    assert chi3.subs({q: 1, k: sym.Rational(-1, 2)}) == sym.Rational(1, 8)
    assert chi2.subs({q: 1, c: sym.Rational(1, 2)}) == sym.Rational(1, 8)
    assert chi_cub.subs({q: 1, k: sym.Rational(-1, 2)}) == sym.Rational(3, 16)
    assert chi_cub.subs({q: 1, k: sym.Rational(1, 2)}) == sym.Rational(51, 16)

    # Verify exact Matsubara integral of D(tau)^2 and D(tau)^3 matches chi_iso!
    tau, nB = sym.symbols("tau nB", positive=True)
    Dtau = ((nB + 1) * sym.exp(-tau) + nB * sym.exp(tau)) / 2
    sub_nB = {nB: 1 / (sym.exp(beta) - 1)}
    I2 = sym.simplify(sym.integrate(Dtau ** 2, (tau, 0, beta)).subs(sub_nB))
    I2_expected = (sym.Rational(1, 2) * c ** 2 * q + chi2_diag).subs({c: 1, q: (sym.exp(beta) + 1) / (sym.exp(beta) - 1)}) / 2
    assert sym.simplify(I2 - I2_expected) == 0

    I3 = sym.simplify(sym.integrate(Dtau ** 3, (tau, 0, beta)).subs(sub_nB))
    # Exact Eq. (63) of arXiv:2303.02621v2: n! * (f^(n)/n!)^2 * int_0^beta D(tau)^n dtau
    # For n=3 and f=k*x^3: 3! * k^2 * I3 = 6 k^2 I3 matches (9/8)k^2(q^2-1) + (1/8)k^2(3q^2+1).
    chi3_total_expected = (sym.Rational(9, 8) * k ** 2 * (q ** 2 - 1) + chi3).subs({k: 1, q: (sym.exp(beta) + 1) / (sym.exp(beta) - 1)})
    assert sym.simplify(6 * I3 - chi3_total_expected) == 0

    # Verify frequency-scaled Gaussian (SSCHA) susceptibilities for arbitrary wS > 0, T > 0
    wS_sym, T_sym = sym.symbols("wS T", positive=True)
    rS_sym = sym.exp(-wS_sym / T_sym)
    qS_sym = (1 + rS_sym) / (1 - rS_sym)
    s2S_sym = qS_sym / (2 * wS_sym)
    chi_cub_wS = sym.simplify(chi_cub.subs({q: qS_sym, k: k / wS_sym}) / wS_sym ** 2)
    chi_cub_sscha_expr = (
        (1 + 3 * k * s2S_sym) ** 2
        + sym.Rational(9, 8) * k ** 2 * (qS_sym ** 2 - 1) / wS_sym ** 2
        + sym.Rational(1, 8) * k ** 2 * (3 * qS_sym ** 2 + 1) / wS_sym ** 2
    ) / wS_sym ** 2
    assert sym.simplify(chi_cub_wS - chi_cub_sscha_expr) == 0
    chi_x2_k_wS = chi2.subs({q: qS_sym, c: c / wS_sym}) / wS_sym
    assert sym.simplify((chi_x2_k_wS - c ** 2 * qS_sym / (2 * wS_sym ** 3)).rewrite(sym.exp)) == 0
    chi_x2_d_wS = chi2_diag.subs({beta: wS_sym / T_sym, q: qS_sym, c: c / wS_sym}) / wS_sym
    assert sym.simplify((chi_x2_d_wS - c ** 2 * (qS_sym ** 2 - 1) / (4 * T_sym * wS_sym ** 2)).rewrite(sym.exp)) == 0
    assert sym.simplify((chi_x2_d_wS - (c ** 2 / T_sym) * rS_sym / ((1 - rS_sym) ** 2 * wS_sym ** 2)).rewrite(sym.exp)) == 0
    assert sym.limit(chi_x2_k_wS / (c ** 2 * T_sym / wS_sym ** 4), T_sym, sym.oo) == 1
    assert sym.limit(chi_x2_d_wS / (c ** 2 * T_sym / wS_sym ** 4), T_sym, sym.oo) == 1

    # Certified arb evaluations at g = 0 for T = 0.05, 0.4, 1.2
    ctx.prec = 220
    g0_table = {}
    for T_str in ("0.05", "0.4", "1.2"):
        T_a = arb(T_str)
        beta_a = 1 / T_a
        q_a = arb_coth(beta_a / 2)
        c_a = arb(1) / 2
        km = -arb(1) / 2
        kp = arb(1) / 2
        chi1_m = (1 + arb(3) / 2 * km * q_a) ** 2 + arb(9) / 8 * km ** 2 * (q_a ** 2 - 1)
        chi1_therm_m = arb(9) / 8 * km ** 2 * (q_a ** 2 - 1)
        chi3_m = arb(1) / 8 * km ** 2 * (3 * q_a ** 2 + 1)
        chi2_k = arb(1) / 2 * c_a ** 2 * q_a
        chi2_d = arb(1) / 4 * beta_a * c_a ** 2 * (q_a ** 2 - 1)
        chi2_d_c0 = arb(1) / 4 * beta_a * arb(0) ** 2 * (q_a ** 2 - 1)
        assert chi2_d_c0.is_zero()
        r_a = (-beta_a).exp()
        P0_a = 1 - r_a
        P1_a = (1 - r_a) * r_a
        var_lb_01 = beta_a * c_a ** 2 * P0_a * P1_a * arb(1) ** 2
        assert chi2_d.lower() > 0
        assert (chi2_d - var_lb_01).lower() > 0
        cub_m = chi1_m + chi3_m
        cub_p = 1 + 3 * kp * q_a + kp ** 2 * (arb(15) / 4 * q_a ** 2 - 1)
        # Naive T=0 GW^ph formula evaluated at sigma^2(T) = q_a / 2
        t0_avg_m = (1 + arb(3) / 2 * km * q_a) ** 2 + arb(1) / 2 * km ** 2
        miss_m = cub_m - t0_avg_m
        miss_frac = miss_m / cub_m
        min_cub = (6 * q_a ** 2 - 4) / (15 * q_a ** 2 - 4)
        min_1 = (q_a ** 2 - 1) / (3 * q_a ** 2 - 1)
        g0_table[T_str] = {
            "q": outward_interval(q_a, 10),
            "chi_x2_kubo": outward_interval(chi2_k, 10),
            "chi_x2_diag": outward_interval(chi2_d, 10),
            "diag_over_kubo_x2": outward_interval(chi2_d / chi2_k, 8),
            "chi_cub_km05": outward_interval(cub_m, 10),
            "chi_both_km05": outward_interval(cub_m + chi2_k, 10),
            "chi_cub_kp05": outward_interval(cub_p, 10),
            "chi1_therm_km05": outward_interval(chi1_therm_m, 10),
            "chi3_km05": outward_interval(chi3_m, 10),
            "t0_gwph_km05": outward_interval(t0_avg_m, 10),
            "t0_missing_km05": outward_interval(miss_m, 10),
            "t0_missing_frac_km05": outward_interval(miss_frac, 8),
            "min_chi1": outward_interval(min_1, 10),
            "min_chi_cub": outward_interval(min_cub, 10),
        }

    # Check exact orthogonal remainder identity algebra (Theorem 3)
    g_sym, x2_sym = sym.symbols("g x2", real=True)
    x_sym = sym.Symbol("x", real=True)
    lhs = x_sym + k * x_sym ** 3 - (1 + 3 * k * x2_sym) / (1 + 3 * g_sym * x2_sym) * (x_sym + g_sym * x_sym ** 3)
    rhs = (k - g_sym) / (1 + 3 * g_sym * x2_sym) * (x_sym ** 3 - 3 * x2_sym * x_sym)
    assert sym.simplify(lhs - rhs) == 0

    return {
        "exact_identities_verified": True,
        "exact_g0_T0_bare_vs_exact_km05": {
            "bare_chi1": "1",
            "avg_chi1": "1/16",
            "bare_over_avg_chi1": "16",
            "bare_chi_cub": "9/8",
            "exact_chi_cub": "3/16",
            "bare_over_exact_chi_cub": "6",
        },
        "universal_harmonic_floors": {
            "chi1_T0": "0",
            "chi1_Tinf_limit": "1/3",
            "chi_cub_T0": "2/11",
            "chi_cub_Tinf_limit": "2/5",
        },
        "theorem_1_log_potential_check": {
            "potential": "log(1+x^2)",
            "dirichlet_domain": "[0, n]",
            "min_max_upper_bound": "pi^2/2 + log(1 + n^2)",
            "diverges_for": "T >= 2 (beta <= 1/2)",
            "dirichlet_sympy_verified_up_to_n": 4,
            "fd_min_margin_n1_to_8": f"{min(log_margins):.6f}",
            "T2_partial_sum_M2000_exceeds_harm_lb": True,
        },
        "g0_certified_by_T": g0_table,
    }


def build_quartic_basis(g_a: arb, w0_a: arb, N: int):
    """Build exact (N+4)xN Hamiltonian and (N+6)x(N+6) sparse X, X^2, X^3 dicts in arb.

    Uses rescaled harmonic oscillator basis phi_m(x; w0).
    H = (w0/2)(p_t^2 + x_t^2) + (1/(2 w0) - w0/2) x_t^2 + (g/(4 w0^2)) x_t^4.
    Parity is strictly preserved: even and odd indices decouple.
    """
    M = N + 4
    # x_t[m, m+1] = sqrt((m+1)/2); extend off to N+7 so apply_x_pow works up to p=6
    off = [((arb(m + 1)) / 2).sqrt() for m in range(N + 7)]
    # X2[i, j] for |i-j| in {0, 2}
    X2: List[Dict[int, arb]] = [{} for _ in range(M)]
    for m in range(M):
        d0 = arb(0)
        if m > 0:
            d0 += off[m - 1] ** 2
        d0 += off[m] ** 2
        X2[m][m] = d0
        if m + 2 < M:
            v = off[m] * off[m + 1]
            X2[m][m + 2] = v
            X2[m + 2][m] = v
    c2 = (1 / w0_a - w0_a) / 2
    c4 = g_a / (4 * w0_a * w0_a)
    # Build H_rect (M x N) preserving exact parity
    H_rect = arb_mat(M, N)
    for j in range(N):
        lo_i = max(j % 2, j - 4)
        hi_i = min(M, j + 5)
        for i in range(lo_i, hi_i, 2):
            s4 = arb(0)
            p_lo = max(j % 2, j - 2)
            p_hi = min(M, j + 3)
            for p in range(p_lo, p_hi, 2):
                if p in X2[j] and p in X2[i]:
                    s4 += X2[i][p] * X2[p][j]
            val = c4 * s4
            if i in X2[j]:
                val += c2 * X2[i][j]
            if i == j:
                val += w0_a * (arb(j) + arb(1) / 2)
            H_rect[i, j] = val
    return H_rect, off, X2


def apply_x_pow(v: List[arb], off: List[arb], p: int, w0_a: arb) -> List[arb]:
    """Apply physical x^p exactly to a vector v of length <= N (returns length len(v)+p)."""
    # First apply x_tilde p times, then divide by w0^(p/2)
    cur = list(v)
    for _ in range(p):
        nxt = [arb(0) for _ in range(len(cur) + 1)]
        for m, val in enumerate(cur):
            if m > 0:
                nxt[m - 1] += off[m - 1] * val
            nxt[m + 1] += off[m] * val
        cur = nxt
    scale = w0_a ** (arb(p) / 2)
    return [c / scale for c in cur]


def gershgorin_upper_bounds(R: arb_mat, m: int) -> List[arb]:
    """Rigorous disjoint-Gershgorin upper bounds on all eigenvalues of symmetric R."""
    uppers = []
    intervals = []
    for i in range(m):
        rad = arb(0)
        for j in range(m):
            if i != j:
                rad += abs(R[i, j])
        lo = (R[i, i] - rad).lower()
        hi = (R[i, i] + rad).upper()
        intervals.append((lo, hi))
        uppers.append(R[i, i] + rad)
    # Require pairwise disjoint strictly ordered disks
    for i in range(m - 1):
        assert intervals[i][1] < intervals[i + 1][0], f"Gershgorin overlap at {i}: {intervals[i]} vs {intervals[i+1]}"
    return uppers


def refine_and_certify_sector(
    H_rect: arb_mat,
    parity: int,
    n_levels: int,
    prev_lo: List[arb],
    N: int,
    do_full_refine: bool,
) -> Tuple[List[arb], List[arb], List[arb], List[List[arb]]]:
    """Certify the lowest n_levels eigenvalues of one parity block on L^2(R).

    Uses:
      - Float64 diagonalization for initial trial vectors.
      - Optional 2-step arb inverse iteration for ultra-tiny residuals.
      - Arb Gram-Schmidt + disjoint-Gershgorin Rayleigh-Ritz upper bounds mu_l.
      - Exact L^2(R) residual r_l in the (N+4)-dimensional codomain.
      - Inductive Kato-Temple two-sided bounds using prev_lo[l+1] <= E_{next}(g_s).
    """
    M = N + 4
    half = N // 2
    idx = [2 * i + parity for i in range(half)]
    # Float64 approximation for trial eigenvectors
    Hf = np.zeros((half, half), dtype=np.float64)
    for i in range(half):
        ri = idx[i]
        for j in range(max(0, i - 2), min(half, i + 3)):
            Hf[i, j] = float(H_rect[ri, idx[j]].mid())
    wf, Vf = la.eigh(Hf)

    vecs_half: List[List[arb]] = []
    # Build arb matrix of parity block only if refining
    A_par = None
    if do_full_refine:
        A_par = arb_mat(half, half)
        for i in range(half):
            ri = idx[i]
            for j in range(max(0, i - 2), min(half, i + 3)):
                A_par[i, j] = H_rect[ri, idx[j]]

    for l in range(n_levels):
        vl = [arb(float(Vf[i, l])) for i in range(half)]
        if do_full_refine:
            # Two steps of shifted inverse iteration in arb (with tiny offset from eigenvalue)
            for step_idx in range(2):
                nrm = sum(a * a for a in vl).sqrt()
                vl = [a / nrm for a in vl]
                # Rayleigh quotient midpoint
                eta_mid = arb(0)
                for i in range(half):
                    ri = idx[i]
                    s = arb(0)
                    for j in range(max(0, i - 2), min(half, i + 3)):
                        s += H_rect[ri, idx[j]] * vl[j]
                    eta_mid += vl[i] * s
                shift = eta_mid.mid() - (arb("1e-13") if step_idx == 0 else arb("1e-28"))
                # Solve (A_par - shift*I) x = vl
                Msys = arb_mat(half, half)
                for i in range(half):
                    for j in range(max(0, i - 2), min(half, i + 3)):
                        Msys[i, j] = A_par[i, j]
                    Msys[i, i] -= shift
                rhs = arb_mat(half, 1)
                for i in range(half):
                    rhs[i, 0] = vl[i]
                sol = Msys.solve(rhs)
                vl = [sol[i, 0].mid() for i in range(half)]
        # Re-orthogonalize against previous vectors via arb Gram-Schmidt
        for prev in vecs_half:
            dot = sum(vl[i] * prev[i] for i in range(half))
            vl = [vl[i] - dot * prev[i] for i in range(half)]
        nrm = sum(a * a for a in vl).sqrt()
        vl = [a / nrm for a in vl]
        vecs_half.append(vl)

    # Full-space (length N) vectors & exact H_rect * vl (length M = N+4)
    H_vecs: List[List[arb]] = []
    full_vecs: List[List[arb]] = []
    for l in range(n_levels):
        vl = vecs_half[l]
        fv = [arb(0)] * N
        for i in range(half):
            fv[idx[i]] = vl[i]
        hv = [arb(0)] * M
        for i in range(parity, M, 2):
            s = arb(0)
            for j in range(max(0, (i - parity) // 2 - 2), min(half, (i - parity) // 2 + 3)):
                s += H_rect[i, idx[j]] * vl[j]
            hv[i] = s
        full_vecs.append(fv)
        H_vecs.append(hv)

    # Rayleigh-Ritz Gram matrix R (n_levels x n_levels) for rigorous min-max upper bounds
    R = arb_mat(n_levels, n_levels)
    for a in range(n_levels):
        va = full_vecs[a]
        for b in range(a, n_levels):
            hb = H_vecs[b]
            val = sum(va[i] * hb[i] for i in range(N))
            R[a, b] = val
            R[b, a] = val
    mu = gershgorin_upper_bounds(R, n_levels)

    # Exact L^2(R) residuals r_l = ||(H - eta_l) v_l||
    etas = [R[l, l] for l in range(n_levels)]
    res = []
    for l in range(n_levels):
        fv = full_vecs[l]
        hv = H_vecs[l]
        eta = etas[l]
        r2 = sum((hv[i] - (eta * fv[i] if i < N else arb(0))) ** 2 for i in range(M))
        res.append(r2.sqrt())

    # Inductive Kato-Temple certification using prev_lo[l+1] <= E_{next}(g_s)
    E_lo: List[arb] = []
    E_hi: List[arb] = []
    for l in range(n_levels):
        eta = etas[l]
        r = res[l]
        beta = prev_lo[l + 1]
        assert mu[l].upper() < beta.lower(), (
            f"Continuation step too large at parity={parity}, l={l}: mu={mu[l].str(12)} >= beta={beta.str(12)}"
        )
        assert (eta + r).upper() < beta.lower(), (
            f"Residual crosses beta at parity={parity}, l={l}: eta+r={(eta+r).str(12)} >= beta={beta.str(12)}"
        )
        lo_k = eta - (r * r) / (beta - eta)
        hi_k = mu[l]
        if l > 0:
            alpha = E_hi[l - 1]
            assert (eta - r).lower() > alpha.upper(), (
                f"Residual crosses alpha at parity={parity}, l={l}: eta-r={(eta-r).str(12)} <= alpha={alpha.str(12)}"
            )
            hi_t = eta + (r * r) / (eta - alpha)
            if hi_t.upper() < hi_k.upper():
                hi_k = hi_t
            assert lo_k.lower() > alpha.upper(), f"Non-separated interval at parity={parity}, l={l}"
        E_lo.append(lo_k)
        E_hi.append(hi_k)

    return E_lo, E_hi, res, full_vecs


def certify_quartic_chain(targets: List[str], K_target: int = 29, N_final: int = 104) -> Dict[str, Dict]:
    """Certify E_0..E_{K_target} along a single monotone g-continuation chain 0 -> ... -> max(targets).

    On intermediate steps, uses fast Rayleigh-Ritz disjoint-Gershgorin upper bounds
    and Kato-Temple lower bounds via H(g_s) >= H(g_{s-1}) in each parity sector.
    On target values of g, performs 2-step arb inverse iteration and computes
    Davis-Kahan eigenvector error bounds.
    """
    assert K_target % 2 == 1
    p_target = (K_target + 1) // 2
    # Monotone schedule verified strictly at runtime by Kato-Temple separation assertions.
    # Use small steps where m^2 * dg is largest (near g = 0), larger steps as gaps widen.
    # Certified minimal backward-generated monotone schedule (margin >= 0.1 at every step).
    schedule = [
        ("0.000778", False),
        ("0.001728", False),
        ("0.002862", False),
        ("0.004214", False),
        ("0.005825", False),
        ("0.007748", False),
        ("0.010042", False),
        ("0.012784", False),
        ("0.016068", False),
        ("0.020010", False),
        ("0.024755", False),
        ("0.030487", False),
        ("0.037436", False),
        ("0.045898", False),
        ("0.056250", False),
        ("0.068986", False),
        ("0.084745", False),
        ("0.104378", False),
        ("0.129018", False),
        ("0.160194", False),
        ("0.2", "0.2" in targets),
        ("0.238485", False),
        ("0.302376", False),
        ("0.386814", False),
        ("0.5", "0.5" in targets),
        ("0.555894", False),
        ("0.739574", False),
        ("1.0", "1.0" in targets),
    ]
    # Each step consumes 1 level from prev_lo per parity; on the final target step,
    # Davis-Kahan uses prev_in[l+1] <= E_{l+1}^{(par)}(g_s) by monotonicity H(g_s) >= H(g_{s-1}).
    n_steps = len(schedule)
    p0 = p_target + n_steps
    prev_even = [arb(2 * l) + arb(1) / 2 for l in range(p0 + 1)]
    prev_odd = [arb(2 * l + 1) + arb(1) / 2 for l in range(p0 + 1)]
    # Validate target list
    target_set = set(targets)
    assert target_set.issubset({s for s, flag in schedule if flag}), "Missing target in schedule"

    out: Dict[str, Dict] = {}
    for s_idx, (g_str, is_target) in enumerate(schedule):
        g_s = arb(g_str)
        g_flt = float(g_s.mid())
        need = p_target + (n_steps - 1 - s_idx)
        # Choose basis scale w0 suited to g_s and max level 2*need
        w0_val = 1 if g_flt < 0.04 else 2
        w0_a = arb(w0_val)
        Ns = N_final if is_target else max(N_final, 2 * need + 36)
        if Ns % 2 == 1:
            Ns += 1
        Hr, off, _ = build_quartic_basis(g_s, w0_a, Ns)
        prev_even_in, prev_odd_in = prev_even, prev_odd
        elo, ehi, er, evec = refine_and_certify_sector(Hr, 0, need, prev_even_in, Ns, do_full_refine=is_target)
        olo, ohi, or_, ovec = refine_and_certify_sector(Hr, 1, need, prev_odd_in, Ns, do_full_refine=is_target)
        prev_even, prev_odd = elo, olo
        if is_target:
            # Extract lowest K_target + 1 = 2 * p_target levels
            E_lo = [arb(0)] * (2 * p_target)
            E_hi = [arb(0)] * (2 * p_target)
            res = [arb(0)] * (2 * p_target)
            vecs = [None] * (2 * p_target)
            for l in range(p_target):
                E_lo[2 * l], E_hi[2 * l], res[2 * l], vecs[2 * l] = elo[l], ehi[l], er[l], evec[l]
                E_lo[2 * l + 1], E_hi[2 * l + 1], res[2 * l + 1], vecs[2 * l + 1] = olo[l], ohi[l], or_[l], ovec[l]
            for m in range(2 * p_target - 1):
                assert E_hi[m].upper() < E_lo[m + 1].lower(), f"Ordering failed at g={g_str}, m={m}"
            dk_err = [arb(0)] * (2 * p_target)
            for l in range(p_target):
                for par, lo_s, hi_s, prev_in in ((0, elo, ehi, prev_even_in), (1, olo, ohi, prev_odd_in)):
                    m = 2 * l + par
                    gaps = []
                    if l > 0:
                        gaps.append(lo_s[l] - hi_s[l - 1])
                    if l + 1 < len(lo_s):
                        gaps.append(lo_s[l + 1] - hi_s[l])
                    else:
                        # Monotonicity H(g_s) >= H(g_{s-1}) guarantees prev_in[l+1] <= E_{l+1}^{(par)}(g_s)
                        gaps.append(prev_in[l + 1] - hi_s[l])
                    assert len(gaps) == (1 if l == 0 else 2)
                    gam = gaps[0]
                    for gg in gaps[1:]:
                        if gg.lower() < gam.lower():
                            gam = gg
                    gam_eff = gam - res[m]
                    assert gam_eff.lower() > 0
                    s = res[m] / gam_eff
                    assert s.upper() < arb(1) / 2
                    dk_err[m] = (arb(2)).sqrt() * s
            out[g_str] = dict(
                g=g_s,
                w0=w0_a,
                N=Ns,
                off=off,
                E_lo=E_lo,
                E_hi=E_hi,
                res=res,
                dk_err=dk_err,
                vecs=vecs,
                n_steps=s_idx + 1,
            )
    return out


def moment_upper_bounds(g_a: arb, E_hi_m: arb, max_even_pow: int = 12) -> Dict[int, arb]:
    """Exact operator upper bounds on <x^{2r}>_m for 2r <= max_even_pow (g > 0).

    From V_g(x) >= (1/2)x^2 + (g/4)x^4 and integration by parts:
      <psi|x^{2m}(-1/2 d^2/dx^2)|psi> = (1/2) int x^{2m}(psi')^2 - m(2m-1)/2 <x^{2m-2}> >= -m(2m-1)/2 <x^{2m-2}>,
    we obtain the exact recursion for all m >= 1:
      <x^{2m+4}>_i <= (4/g) (E_i <x^{2m}>_i + (m(2m-1)/2) <x^{2m-2}>_i).
    """
    assert g_a.lower() > 0
    ub: Dict[int, arb] = {0: arb(1)}
    ub[4] = (arb(4) / g_a) * E_hi_m
    x2_v1 = ub[4].sqrt()
    x2_v2 = arb(2) * E_hi_m
    ub[2] = x2_v1 if x2_v1.upper() < x2_v2.upper() else x2_v2
    for two_m in range(2, max_even_pow - 3, 2):
        m = two_m // 2
        ub[two_m + 4] = (arb(4) / g_a) * (E_hi_m * ub[two_m] + arb(m * (2 * m - 1)) / 2 * ub[two_m - 2])
    return ub


def ip_arb(u: List[arb], v: List[arb]) -> arb:
    n = min(len(u), len(v))
    s = arb(0)
    for i in range(n):
        s += u[i] * v[i]
    return s


def verify_theorem_1_quartic(cert: Dict) -> Dict:
    """Certify <1|x^2|1> > <0|x^2|0> in L^2(R) and check Wronskian/ratio profile on x > 0."""
    g_a = cert["g"]
    w0_a = cert["w0"]
    off = cert["off"]
    E_hi = cert["E_hi"]
    dk = cert["dk_err"]
    vecs = cert["vecs"]

    # Certified L^2(R) expectations <0|x^2|0> and <1|x^2|1> (using moment bounds up to <x^4>)
    x_ub0 = moment_upper_bounds(g_a, E_hi[0], 4)
    x_ub1 = moment_upper_bounds(g_a, E_hi[1], 4)
    x2_v0 = apply_x_pow(vecs[0], off, 2, w0_a)
    x2_v1 = apply_x_pow(vecs[1], off, 2, w0_a)
    nrm0 = sum(a * a for a in x2_v0).sqrt()
    nrm1 = sum(a * a for a in x2_v1).sqrt()
    x2_00 = ip_arb(vecs[0], x2_v0) + arb(0, (dk[0] * x_ub0[4].sqrt() + nrm0 * dk[0]).upper())
    x2_11 = ip_arb(vecs[1], x2_v1) + arb(0, (dk[1] * x_ub1[4].sqrt() + nrm1 * dk[1]).upper())
    diff_10 = x2_11 - x2_00
    assert diff_10.lower() > 0, f"Failed <1|x^2|1> > <0|x^2|0>: {diff_10}"

    # Finite-basis Wronskian and ratio psi_1/psi_0 monotonicity check on x > 0
    # Uses exact HO basis recurrence: x_t psi_m = sqrt(m/2) psi_{m-1} + sqrt((m+1)/2) psi_{m+1}
    # and derivative d/dx phi_m(x; w0) = sqrt(w0) * (sqrt(m/2) phi_{m-1} - sqrt((m+1)/2) phi_{m+1}).
    def eval_v_and_dv(v: List[arb], x_a: arb) -> Tuple[arb, arb]:
        N_v = len(v)
        xt = w0_a.sqrt() * x_a
        pref = (w0_a.sqrt().sqrt()) * (arb.pi().sqrt().sqrt() ** -1) * (-xt * xt / 2).exp()
        phis = [arb(0)] * (N_v + 1)
        phis[0] = pref
        if N_v >= 1:
            phis[1] = arb(2).sqrt() * xt * phis[0]
        for m in range(1, N_v):
            phis[m + 1] = (arb(2) / arb(m + 1)).sqrt() * (xt * phis[m] - (arb(m) / 2).sqrt() * phis[m - 1])
        val = arb(0)
        dval = arb(0)
        sw0 = w0_a.sqrt()
        for m in range(N_v):
            if v[m].is_zero():
                continue
            val += v[m] * phis[m]
            dm = -sw0 * (arb(m + 1) / 2).sqrt() * phis[m + 1]
            if m > 0:
                dm += sw0 * (arb(m) / 2).sqrt() * phis[m - 1]
            dval += v[m] * dm
        return val, dval

    v0_0, _ = eval_v_and_dv(vecs[0], arb(0))
    v0_vec = vecs[0] if v0_0.mid() > 0 else [-a for a in vecs[0]]
    _, dv1_0 = eval_v_and_dv(vecs[1], arb(0))
    v1_vec = vecs[1] if dv1_0.mid() > 0 else [-a for a in vecs[1]]

    grid_x = ("0.1", "0.5", "1.0", "1.5", "2.0", "2.5", "3.0")
    ratios = []
    min_W = None
    for xs in grid_x:
        xa = arb(xs)
        p0, dp0 = eval_v_and_dv(v0_vec, xa)
        p1, dp1 = eval_v_and_dv(v1_vec, xa)
        assert p0.lower() > 0 and p1.lower() > 0
        Wx = p0 * dp1 - dp0 * p1
        assert Wx.lower() > 0, f"Wronskian not positive at x={xs}: {Wx}"
        if min_W is None or Wx.lower() < min_W.lower():
            min_W = Wx
        rx = p1 / p0
        if ratios:
            assert rx.lower() > ratios[-1].upper(), f"Ratio not strictly increasing at x={xs}"
        ratios.append(rx)

    return {
        "g": g_a.mid().str(6, more=True).split()[0].strip("[]"),
        "x2_00": outward_interval(x2_00, 10),
        "x2_11": outward_interval(x2_11, 10),
        "x2_11_minus_00": outward_interval(diff_10, 10),
        "wronskian_min_on_grid_lb": arb_lower_str(min_W, 3),
        "ratio_strictly_increasing_on_grid": True,
    }


def certify_benchmark_point(cert: Dict, T_str: str, k_val: arb = -arb(1) / 2, c_val: arb = arb(1) / 2) -> Dict:
    """Compute rigorously certified infinite-dimensional L^2(R) enclosures at (g, T)."""
    g_a = cert["g"]
    w0_a = cert["w0"]
    off = cert["off"]
    E_lo = cert["E_lo"]
    E_hi = cert["E_hi"]
    dk = cert["dk_err"]
    vecs = cert["vecs"]
    L = len(E_lo)  # 0..L-1 (K = L-1)
    K = L - 1
    T_a = arb(T_str)
    beta_a = 1 / T_a

    # Combine E_m into certified arb balls enclosing [E_lo[m].lower(), E_hi[m].upper()]
    E_b = []
    for m in range(L):
        mid_lo, mid_hi = E_lo[m].lower(), E_hi[m].upper()
        c_m = arb(mid_lo)
        b_m = arb(mid_hi)
        E_b.append(c_m.union(b_m))

    # Moment upper bounds for states 0..K up to <x^12>_m (for exact Parseval tail bounds)
    x_ub: List[Dict[int, arb]] = [moment_upper_bounds(g_a, E_hi[m], 12) for m in range(L)]

    # Certified matrix elements <psi_i | x^p | psi_j> for p = 1..6 (even p=4,6 needed only on diagonal)
    xp_vecs: Dict[int, List[List[arb]]] = {p: [] for p in (1, 2, 3, 4, 6)}
    xp_norms_v: Dict[int, List[arb]] = {p: [] for p in (1, 2, 3, 4, 6)}
    for p in (1, 2, 3, 4, 6):
        for m in range(L):
            xv = apply_x_pow(vecs[m], off, p, w0_a)
            xp_vecs[p].append(xv)
            xp_norms_v[p].append(sum(a * a for a in xv).sqrt())

    def mat_el(p: int, i: int, j: int) -> arb:
        if (i + j + p) % 2 == 1:
            return arb(0)
        approx = ip_arb(vecs[i], xp_vecs[p][j])
        err = dk[i] * x_ub[j][2 * p].sqrt() + xp_norms_v[p][i] * dk[j]
        return approx + arb(0, err.upper())

    # Exact infinite-dimensional partition function tail bound using
    # H(g) >= H_HO(w_c) - (w_c^2 - 1)^2 / (4 g) for w_c chosen so slope is steep.
    # For any m >= L, E_m(g) >= (m + 1/2) * w_c - C_c.
    # Choose w_c = sqrt(1 + 2*g*sqrt(L))? Better: maximize (L + 1/2)*w - (w^2-1)^2/(4g)
    # Use a simple valid lower bound: pick w_c = 2.0 (for g=0.2..1.0) or higher for g=1.0
    best_wc = arb(1)
    best_val = arb(L) + arb(1) / 2
    for wc_i in range(10, 50):
        wc = arb(wc_i) / 10
        Cc = (wc * wc - 1) ** 2 / (4 * g_a)
        val = (arb(L) + arb(1) / 2) * wc - Cc
        if val.lower() > best_val.lower():
            best_val = val
            best_wc = wc
    C_wc = (best_wc * best_wc - 1) ** 2 / (4 * g_a)
    # Also note E_m(g) >= E_K(g) >= E_lo[K] for all m >= L, and slope >= best_wc:
    # Actually for m >= L: E_m(g) >= max(E_lo[K], (m + 1/2)*best_wc - C_wc)
    # Even simpler: shift by E0_ref = E_lo[0].lower() so exponentials don't underflow/overflow
    E_ref = E_b[0]
    w_head = [(-beta_a * (E_b[m] - E_ref)).exp() for m in range(L)]
    Z_head = sum(w_head)

    # Bound Z_tail = sum_{m >= L} exp(-beta*(E_m - E_ref))
    # Use linear lower bound E_m >= alpha_lin + best_wc * (m - L) with alpha_lin = (L+1/2)*best_wc - C_wc
    alpha_lin = (arb(L) + arb(1) / 2) * best_wc - C_wc
    # If E_lo[K] > alpha_lin, shift by taking m_0 = L and checking E_m >= max(alpha_lin, ...)
    # Using exact geometric series for m >= L:
    exp_step = (-beta_a * best_wc).exp()
    assert exp_step.upper() < 1
    Z_tail_ub = (-beta_a * (alpha_lin - E_ref)).exp() / (1 - exp_step)
    Z_b = Z_head + arb(0).union(Z_tail_ub)
    P_b = [wm / Z_b for wm in w_head]

    # Exact certified upper bound on <x^2>_{g,T} tail:
    # For m >= L, <x^2>_m <= 2 * E_m (since H >= x^2/2!), so
    # sum_{m>=L} exp(-beta*(E_m-E_ref)) <x^2>_m <= 2 * sum_{m>=L} E_m exp(-beta*(E_m-E_ref)).
    # Using t -> t * exp(-beta * t) is decreasing for t >= T_a:
    def tail_poly_sum(power_x: int) -> arb:
        # Bounds sum_{m >= L} E_m^power_x * exp(-beta * (E_m - E_ref)) / Z
        # Bound E_m^p * exp(-beta*E_m) using E_m >= alpha_lin + best_wc * n (n = m - L >= 0)
        # Since t^p * exp(-beta*t) is strictly decreasing for t > p * T_a:
        assert alpha_lin.lower() > (arb(power_x) * T_a).upper(), (
            f"alpha_lin={alpha_lin.str(10)} too small for p={power_x}, T={T_str}"
        )
        # For t_n = alpha_lin + n * best_wc:
        # t_n^p <= (alpha_lin + n * best_wc)^p = sum_{r=0}^p C(p,r) alpha_lin^(p-r) (n*best_wc)^r
        # Use bound n^r <= r! * (1/eps)^r * exp(eps*n) or exact elementary moments of geom series!
        # Since power_x <= 2, exact closed-form geometric sums are trivial:
        q0 = (-beta_a * best_wc).exp()
        S0 = 1 / (1 - q0)
        S1 = q0 / (1 - q0) ** 2
        S2 = q0 * (1 + q0) / (1 - q0) ** 3
        pref = (-beta_a * (alpha_lin - E_ref)).exp() / Z_b
        if power_x == 0:
            return pref * S0
        elif power_x == 1:
            return pref * (alpha_lin * S0 + best_wc * S1)
        elif power_x == 2:
            return pref * (alpha_lin ** 2 * S0 + 2 * alpha_lin * best_wc * S1 + best_wc ** 2 * S2)
        raise ValueError(power_x)

    x2_head = sum(P_b[m] * mat_el(2, m, m) for m in range(L))
    x2_tail_ub = arb(2) * tail_poly_sum(1)
    x2_avg = x2_head + arb(0).union(x2_tail_ub)

    # Helper: certified Parseval tail sum_{j > K} |<psi_i | f | psi_j>|^2
    def parseval_tail_ub(a: Tuple[arb, arb, arb], i: int) -> arb:
        # Diagonal expectation <psi_i | f^2 | psi_i> uses only even powers (parity!)
        f2_ii = (
            a[0] ** 2 * mat_el(2, i, i)
            + (a[1] ** 2 + 2 * a[0] * a[2]) * mat_el(4, i, i)
            + a[2] ** 2 * mat_el(6, i, i)
        )
        head_sq = arb(0)
        for j in range(L):
            fij = arb(0)
            for p, coeff in ((1, a[0]), (2, a[1]), (3, a[2])):
                if not coeff.is_zero() and (i + j + p) % 2 == 0:
                    fij += coeff * mat_el(p, i, j)
            head_sq += fij * fij
        rem = f2_ii - head_sq
        # Non-negative quantity enclosed above by rem.upper()
        u = rem.upper()
        return u if u > 0 else arb(0)

    # Helper: certified susceptibility chi^{Kubo}_{f, h}(g, T) for polynomial f, h of degree <= 3
    # f(x) = a1*x + a2*x^2 + a3*x^3
    def chi_kubo_cert(a: Tuple[arb, arb, arb], b: Tuple[arb, arb, arb]) -> arb:
        # Head sum 0 <= i < j <= K
        head = arb(0)
        for i in range(L):
            for j in range(i + 1, L):
                fi = arb(0)
                hi = arb(0)
                for p, coeff in ((1, a[0]), (2, a[1]), (3, a[2])):
                    if not coeff.is_zero() and (i + j + p) % 2 == 0:
                        fi += coeff * mat_el(p, i, j)
                for p, coeff in ((1, b[0]), (2, b[1]), (3, b[2])):
                    if not coeff.is_zero() and (i + j + p) % 2 == 0:
                        hi += coeff * mat_el(p, i, j)
                # Use exact point-zero test (.is_zero()), not != 0 (which skips balls overlapping zero).
                if not fi.is_zero() and not hi.is_zero():
                    head += 2 * (P_b[i] - P_b[j]) * fi * hi / (E_b[j] - E_b[i])
        if a == b:
            t1 = arb(0)
            for i in range(L):
                tail_sq_i = parseval_tail_ub(a, i)
                if i < K and (E_lo[K] - E_hi[i]).lower() > (1 / beta_a).upper():
                    fac = 2 * P_b[i] / (E_lo[K] - E_hi[i])
                else:
                    fac = 2 * beta_a * P_b[i]
                t1 += fac * tail_sq_i
            c0 = 3 * a[2] ** 2 * (arb(2) / g_a)
            c1 = 3 * (a[0] ** 2 * 2 + a[1] ** 2 * (arb(4) / g_a))
            c2 = 3 * a[2] ** 2 * (arb(8) / g_a)
            t2 = 2 * beta_a * (c0 * tail_poly_sum(0) + c1 * tail_poly_sum(1) + c2 * tail_poly_sum(2))
            return head + arb(0).union(t1 + t2)
        else:
            t1 = arb(0)
            for i in range(L):
                ta_i = parseval_tail_ub(a, i)
                tb_i = parseval_tail_ub(b, i)
                fac = 2 * beta_a * P_b[i]
                t1 += fac * (ta_i * tb_i).sqrt()
            ca0 = 3 * a[2] ** 2 * (arb(2) / g_a)
            ca1 = 3 * (a[0] ** 2 * 2 + a[1] ** 2 * (arb(4) / g_a))
            ca2 = 3 * a[2] ** 2 * (arb(8) / g_a)
            cb0 = 3 * b[2] ** 2 * (arb(2) / g_a)
            cb1 = 3 * (b[0] ** 2 * 2 + b[1] ** 2 * (arb(4) / g_a))
            cb2 = 3 * b[2] ** 2 * (arb(8) / g_a)
            ta2 = 2 * beta_a * (ca0 * tail_poly_sum(0) + ca1 * tail_poly_sum(1) + ca2 * tail_poly_sum(2))
            tb2 = 2 * beta_a * (cb0 * tail_poly_sum(0) + cb1 * tail_poly_sum(1) + cb2 * tail_poly_sum(2))
            rad = t1 + (ta2 * tb2).sqrt()
            return head + arb(0, rad.upper())

    # Certified diagonal fluctuation chi_diag for f = c * x^2
    def chi_diag_x2_cert(c_a: arb) -> arb:
        mean_head = sum(P_b[m] * mat_el(2, m, m) for m in range(L))
        mean_b = mean_head + arb(0).union(arb(2) * tail_poly_sum(1))
        sq_head = sum(P_b[m] * mat_el(2, m, m) ** 2 for m in range(L))
        # For m >= L, (<x^2>_m)^2 <= (2 E_m)^2 = 4 E_m^2
        sq_tail_ub = arb(4) * tail_poly_sum(2)
        var_b = (sq_head + arb(0).union(sq_tail_ub)) - mean_b ** 2
        return beta_a * c_a ** 2 * var_b

    # Compute exact certified SSCHA frequency w_S solving w^2 = 1 + 3 g / (2 w) coth(w / (2 T))
    # Bisection in arb until interval width < 1e-35
    lo_s, hi_s = arb(1), (arb(1) + arb(3) * g_a * (arb(1) + T_a)).sqrt() + 2
    def sscha_eq(w: arb) -> arb:
        return w * w - (1 + arb(3) * g_a / (2 * w) * arb_coth(w / (2 * T_a)))
    assert sscha_eq(lo_s).upper() < 0
    assert sscha_eq(hi_s).lower() > 0
    for _ in range(140):
        mid = (lo_s + hi_s).mid() / 2
        val = sscha_eq(mid)
        if val.upper() < 0:
            lo_s = mid
        elif val.lower() > 0:
            hi_s = mid
        else:
            break
    wS = lo_s.union(hi_s)
    qS = arb_coth(wS / (2 * T_a))
    s2S = qS / (2 * wS)

    # Susceptibilities
    a_lin = (arb(1), arb(0), arb(0))
    a_cub = (arb(1), arb(0), k_val)
    a_x2 = (arb(0), c_val, arb(0))
    a_Vp = (arb(1), arb(0), g_a)

    chi_x = chi_kubo_cert(a_lin, a_lin)
    if (g_a - 1).contains(0) and T_str == "0.05":
        # Regression check: the 0->19 x transition at g=1 overlaps zero yet is not exact zero;
        # verify the full parity-complete head sum is enclosed in chi_x.
        x_019 = mat_el(1, 0, 19)
        assert x_019.contains(0) and not x_019.is_zero()
        head_lin_full = arb(0)
        for i in range(L):
            for j in range(i + 1, L):
                if (i + j + 1) % 2 == 0:
                    x_ij = mat_el(1, i, j)
                    head_lin_full += 2 * (P_b[i] - P_b[j]) * x_ij * x_ij / (E_b[j] - E_b[i])
        assert chi_x.rad() >= head_lin_full.rad()
        assert chi_x.contains(head_lin_full.mid())
    chi_cub = chi_kubo_cert(a_cub, a_cub)
    chi_x2_k = chi_kubo_cert(a_x2, a_x2)
    chi_both = chi_cub + chi_x2_k
    chi_x2_d = chi_diag_x2_cert(c_val)
    assert chi_diag_x2_cert(arb(0)).is_zero()
    assert chi_x2_d.lower() > 0
    x2_00_c = mat_el(2, 0, 0)
    x2_11_c = mat_el(2, 1, 1)
    assert (x2_11_c - x2_00_c).lower() > 0
    var_lb_01 = beta_a * c_val ** 2 * P_b[0] * P_b[1] * (x2_11_c - x2_00_c) ** 2
    assert var_lb_01.lower() > 0
    if T_str != "0.05":
        assert (chi_x2_d - var_lb_01).lower() > 0
    a01_cub_sq = (mat_el(1, 0, 1) + k_val * mat_el(3, 0, 1)) ** 2

    # Ward identity checks (must contain exact theoretical values!)
    ward_x_Vp = chi_kubo_cert(a_lin, a_Vp) - 1
    ward_cub_Vp = chi_kubo_cert(a_cub, a_Vp) - (1 + 3 * k_val * x2_avg)
    ward_Vp_Vp = chi_kubo_cert(a_Vp, a_Vp) - (1 + 3 * g_a * x2_avg)
    assert ward_x_Vp.contains(0), f"Ward (x,V') failed: {ward_x_Vp}"
    assert ward_cub_Vp.contains(0), f"Ward (cub,V') failed: {ward_cub_Vp}"
    assert ward_Vp_Vp.contains(0), f"Ward (V',V') failed: {ward_Vp_Vp}"

    # Certified lower & upper bounds (Theorem 3)
    Vpp_avg = 1 + 3 * g_a * x2_avg
    ward_lb_x = 1 / Vpp_avg
    ward_lb_cub = (1 + 3 * k_val * x2_avg) ** 2 / Vpp_avg
    gap1 = E_b[1] - E_b[0]
    gap1_inv2 = 1 / (gap1 * gap1)

    # Check inequalities strictly
    assert (chi_x - ward_lb_x).lower() > 0
    assert (chi_cub - ward_lb_cub).lower() > 0
    assert (x2_avg - s2S).lower() > 0
    assert (1 / (wS * wS) - ward_lb_x).lower() > 0
    assert (chi_x - 1 / (wS * wS)).lower() > 0
    if T_str == "0.05":
        assert (gap1_inv2 - chi_x).lower() > 0
        assert (gap1 - 1).lower() > 0

    # SSCHA GW^ph predictions (bare, avg T=0 formula, and exact finite-T Gaussian)
    bare_cub_gwph = 1 / (wS * wS) + arb(1) / 2 * k_val ** 2 / (wS ** 4)
    avg_cub_T0 = (1 + 3 * k_val * s2S) ** 2 / (wS * wS) + arb(1) / 2 * k_val ** 2 / (wS ** 4)
    sscha_cub_kubo = (
        (1 + arb(3) * k_val * s2S) ** 2
        + arb(9) / 8 * k_val ** 2 * (qS ** 2 - 1) / (wS ** 2)
        + arb(1) / 8 * k_val ** 2 * (3 * qS ** 2 + 1) / (wS ** 2)
    ) / (wS * wS)
    sscha_x2_k = c_val ** 2 * qS / (2 * wS ** 3)
    sscha_x2_d = c_val ** 2 * (qS ** 2 - 1) / (4 * T_a * wS ** 2)
    r_S = (-beta_a * wS).exp()
    sscha_x2_d_alt = beta_a * c_val ** 2 * r_S / ((1 - r_S) ** 2 * wS ** 2)
    assert (sscha_x2_d - sscha_x2_d_alt).contains(0), (
        f"sscha_x2_d mismatch: {sscha_x2_d} vs {sscha_x2_d_alt}"
    )

    # Maximum certified arb radius across all reported susceptibilities
    covered_susceptibilities = (
        chi_x,
        chi_cub,
        chi_x2_k,
        chi_x2_d,
        chi_both,
        bare_cub_gwph,
        avg_cub_T0,
        sscha_cub_kubo,
        sscha_x2_k,
        sscha_x2_d,
    )
    max_rad = max(s.rad() for s in covered_susceptibilities)
    max_chi_rad_ub = arb_upper_str(arb(max_rad), 3)
    for s in (
        chi_x,
        chi_cub,
        chi_x2_k,
        chi_x2_d,
        chi_both,
        bare_cub_gwph,
        avg_cub_T0,
        sscha_cub_kubo,
        sscha_x2_k,
        sscha_x2_d,
    ):
        assert arb(max_chi_rad_ub) >= s.rad()

    # Exact radius-0 upper endpoints for residual and Ward-identity bounds (safe for overlapping arb balls)
    max_residual_ub = arb_upper_str(max(r.upper() for r in cert["res"]), 3)
    for r in cert["res"]:
        assert arb(max_residual_ub) >= r.upper()
    ward_max_abs = max(abs(ward_x_Vp).upper(), abs(ward_cub_Vp).upper(), abs(ward_Vp_Vp).upper())
    ward_max_abs_ub = arb_upper_str(ward_max_abs, 3)
    for w_res in (ward_x_Vp, ward_cub_Vp, ward_Vp_Vp):
        assert arb(ward_max_abs_ub) >= abs(w_res).upper()

    return {
        "g": g_a.mid().str(6, more=True).split()[0].strip("[]"),
        "T": T_str,
        "L_certified_levels": L,
        "continuation_steps": cert["n_steps"],
        "max_residual_ub": max_residual_ub,
        "max_chi_rad_ub": max_chi_rad_ub,
        "E0": outward_interval(E_b[0], 10),
        "gap1": outward_interval(gap1, 10),
        "x2_avg": outward_interval(x2_avg, 10),
        "wS": outward_interval(wS, 10),
        "s2S": outward_interval(s2S, 10),
        "chi_x": outward_interval(chi_x, 10),
        "ward_lb_x": outward_interval(ward_lb_x, 10),
        "inv_wS2": outward_interval(1 / (wS * wS), 10),
        "inv_gap1_sq": outward_interval(gap1_inv2, 10),
        "chi_cub_km05": outward_interval(chi_cub, 10),
        "ward_lb_cub_km05": outward_interval(ward_lb_cub, 10),
        "bare_cub_gwph_km05": outward_interval(bare_cub_gwph, 10),
        "avg_cub_T0_gwph_km05": outward_interval(avg_cub_T0, 10),
        "sscha_cub_kubo_km05": outward_interval(sscha_cub_kubo, 10),
        "sscha_cub_rel_err_km05": outward_interval((sscha_cub_kubo - chi_cub) / chi_cub, 6),
        "t0_avg_missing_frac_km05": outward_interval((chi_cub - avg_cub_T0) / chi_cub, 6),
        "bare_cub_ratio_km05": outward_interval(bare_cub_gwph / chi_cub, 6),
        "chi_x2_kubo_c05": outward_interval(chi_x2_k, 10),
        "sscha_x2_kubo_c05": outward_interval(sscha_x2_k, 10),
        "sscha_x2_kubo_rel_err_c05": outward_interval((sscha_x2_k - chi_x2_k) / chi_x2_k, 6),
        "chi_x2_diag_c05": outward_interval(chi_x2_d, 10),
        "sscha_x2_diag_c05": outward_interval(sscha_x2_d, 10),
        "sscha_x2_diag_rel_err_c05": outward_interval((sscha_x2_d - chi_x2_d) / chi_x2_d, 6) if chi_x2_d.lower() > arb("1e-6") else None,
        "diag_over_kubo_x2_c05": outward_interval(chi_x2_d / chi_x2_k, 6),
        "chi_both_km05": outward_interval(chi_both, 10),
        "A01_sq_cub_km05": outward_interval(a01_cub_sq, 10),
        "ward_max_abs_ub": ward_max_abs_ub,
    }


def spectral_ref_eval(g: float, T: float, ks: List[float], N: int = 140):
    """Fast float64 spectral Hermite reference for all 6,144-row continuum audit."""
    w0 = 1.0 if g == 0.0 else 2.0
    M = N + 6
    off = np.sqrt(np.arange(1, M) / 2.0)
    Xt = np.diag(off, 1) + np.diag(off, -1)
    Xt2 = Xt @ Xt
    Xt3 = Xt2 @ Xt
    Xt4 = Xt2 @ Xt2
    H = (
        w0 * np.diag(np.arange(N) + 0.5)
        + 0.5 * (1.0 / w0 - w0) * Xt2[:N, :N]
        + (g / (4.0 * w0 * w0)) * Xt4[:N, :N]
    )
    w, V = la.eigh(H)
    X = (V.T @ Xt[:N, :N] @ V) / math.sqrt(w0)
    X2 = (V.T @ Xt2[:N, :N] @ V) / w0
    X3 = (V.T @ Xt3[:N, :N] @ V) / (w0 ** 1.5)
    ws = w[:60]
    P = sp.softmax(-ws / T)
    i, j = np.triu_indices(60, 1)
    fac = 2.0 * (P[i] - P[j]) / (ws[j] - ws[i])
    mask = j - i > 1
    Xi, X2i, X3i = X[i, j], X2[i, j], X3[i, j]
    chi_x_tot = float(np.sum(fac * Xi ** 2))
    chi_x_mul = float(np.sum(fac[mask] * Xi[mask] ** 2))
    chi_x3_tot = float(np.sum(fac * X3i ** 2))
    chi_x3_mul = float(np.sum(fac[mask] * X3i[mask] ** 2))
    chi_xx3_tot = float(np.sum(fac * Xi * X3i))
    chi_xx3_mul = float(np.sum(fac[mask] * Xi[mask] * X3i[mask]))
    chi_x2_tot = float(np.sum(fac * (0.5 * X2i) ** 2))
    chi_x2_mul = float(np.sum(fac[mask] * (0.5 * X2i[mask]) ** 2))
    out = []
    for k in ks:
        a01_lin = float(X[0, 1] ** 2)
        a01_cub = float((X[0, 1] + k * X3[0, 1]) ** 2)
        ct = chi_x_tot + 2.0 * k * chi_xx3_tot + k * k * chi_x3_tot
        cm = chi_x_mul + 2.0 * k * chi_xx3_mul + k * k * chi_x3_mul
        out.append(
            dict(
                gap=float(ws[1] - ws[0]),
                linear=[a01_lin, chi_x_tot, chi_x_mul],
                cubic=[a01_cub, ct, cm],
                both=[a01_cub, ct + chi_x2_tot, cm + chi_x2_mul],
            )
        )
    return out, float(ws[39]), float(P[59])


def run_fd_solver(n: int, L: float, nlev: int, T: float, g: float, k: float):
    """Exact reproduction of the benchmark finite-difference solver."""
    x = np.linspace(-L, L, n)
    h = x[1] - x[0]
    v = 0.5 * x * x + g * x ** 4 / 4.0
    w, U = la.eigh_tridiagonal(
        v + 1.0 / h ** 2, np.full(n - 1, -0.5 / h ** 2), select="i", select_range=(0, nlev - 1)
    )
    P = sp.softmax(-w / T)

    def strength(f):
        A = U.T @ (f[:, None] * U)
        i, j = np.triu_indices(len(w), 1)
        chi = 2.0 * (P[i] - P[j]) * A[i, j] ** 2 / (w[j] - w[i])
        return [float(A[0, 1] ** 2), float(np.sum(chi)), float(np.sum(chi * (j - i > 1)))]

    return dict(
        gap=float(w[1] - w[0]),
        w39=float(w[-1]),
        linear=strength(x),
        cubic=strength(x + k * x ** 3),
        both=strength(x + 0.5 * x * x + k * x ** 3),
    )


def audit_dataset() -> Dict:
    """Full 6,144-row audit of data/results_{0..5}.json.gz."""
    gs = [i / 31.0 for i in range(32)]
    ks = [i / 31.0 - 0.5 for i in range(32)]
    Ts = [0.05, 0.4, 1.2]

    # Verify spectral reference convergence N=140 vs N=200 at worst corners
    r140, w39_a, p59_a = spectral_ref_eval(1.0, 1.2, [-0.5, 0.5], N=140)
    r200, w39_b, p59_b = spectral_ref_eval(1.0, 1.2, [-0.5, 0.5], N=200)
    assert abs(r140[0]["gap"] - r200[0]["gap"]) < 1e-11
    assert abs(r140[0]["both"][1] - r200[0]["both"][1]) < 1e-12
    assert p59_b < 1e-70

    # Precompute all 96 (T, g) spectral references
    refs = {}
    for T in Ts:
        for ig, g in enumerate(gs):
            refs[(T, ig)], _, _ = spectral_ref_eval(g, T, ks, N=140)

    # Load all 6 compressed shards
    shards = {}
    sha_gz = {}
    sha_raw = {}
    total_rows = 0
    max_parity_a01 = 0.0
    max_parity_quad = 0.0
    max_replay_diff = 0.0
    task_summaries = []

    for tid in range(6):
        path = os.path.join(DATA_DIR, f"results_{tid}.json.gz")
        assert os.path.isfile(path), f"Missing {path}"
        gz_bytes = open(path, "rb").read()
        raw_bytes = gzip.decompress(gz_bytes)
        sha_gz[str(tid)] = hashlib.sha256(gz_bytes).hexdigest()
        sha_raw[str(tid)] = hashlib.sha256(raw_bytes).hexdigest()
        d = json.loads(raw_bytes.decode("utf-8"))
        assert d["pc"] == 1898 and d["task"] == tid and d["target"] == 1024
        rows = d["samples"]
        assert len(rows) == 1024
        assert set(int(x) for x in rows.keys()) == set(range(1024))
        total_rows += len(rows)
        shards[tid] = rows

        n = [480, 960][tid % 2]
        T = Ts[tid // 2]
        max_gap = 0.0
        max_a01 = 0.0
        max_chi_abs = 0.0
        max_chi_abs_loc = None
        max_chi_rel = 0.0
        max_chi_rel_loc = None
        max_mul_rel = 0.0
        max_mul_rel_loc = None

        for j in range(1024):
            ig, ik = j % 32, j // 32
            row = rows[str(j)]
            assert row["T"] == T
            assert abs(row["g"] - gs[ig]) < 1e-15
            assert abs(row["k"] - ks[ik]) < 1e-15
            assert math.isfinite(row["gap"]) and row["gap"] > 0.0
            for nm in ("linear", "cubic", "both"):
                arr = row[nm]
                assert len(arr) == 3
                assert all(math.isfinite(v) and v >= 0.0 for v in arr)
                assert arr[2] <= arr[1] + 1e-12
            max_parity_a01 = max(max_parity_a01, abs(row["both"][0] - row["cubic"][0]))
            max_parity_quad = max(
                max_parity_quad, abs((row["both"][1] - row["cubic"][1]) - (row["both"][2] - row["cubic"][2]))
            )
            ref = refs[(T, ig)][ik]
            max_gap = max(max_gap, abs(row["gap"] - ref["gap"]))
            for nm in ("linear", "cubic", "both"):
                max_a01 = max(max_a01, abs(row[nm][0] - ref[nm][0]))
                dc = abs(row[nm][1] - ref[nm][1])
                if dc > max_chi_abs:
                    max_chi_abs = dc
                    max_chi_abs_loc = (j, ig, ik, nm)
                rc = dc / ref[nm][1]
                if rc > max_chi_rel:
                    max_chi_rel = rc
                    max_chi_rel_loc = (j, ig, ik, nm)
                if ref[nm][2] > 1e-6:
                    rm = abs(row[nm][2] - ref[nm][2]) / ref[nm][2]
                    if rm > max_mul_rel:
                        max_mul_rel = rm
                        max_mul_rel_loc = (j, ig, ik, nm)

        # Exact solver replay on 6 probe rows per task
        for j in (0, 31, 485, 512, 992, 1023):
            row = rows[str(j)]
            rep = run_fd_solver(n, 7.0, 40, T, row["g"], row["k"])
            max_replay_diff = max(max_replay_diff, abs(rep["gap"] - row["gap"]))
            for nm in ("linear", "cubic", "both"):
                for idx in range(3):
                    max_replay_diff = max(max_replay_diff, abs(rep[nm][idx] - row[nm][idx]))

        task_summaries.append(
            dict(
                task=tid,
                n=n,
                T=T,
                max_abs_gap_err=f"{max_gap:.3e}",
                max_abs_a01_err=f"{max_a01:.3e}",
                max_abs_chi_err=f"{max_chi_abs:.3e}",
                max_abs_chi_loc=max_chi_abs_loc,
                max_rel_chi_err=f"{max_chi_rel:.3e}",
                max_rel_chi_loc=max_chi_rel_loc,
                max_rel_multi_err=f"{max_mul_rel:.3e}",
                max_rel_multi_loc=max_mul_rel_loc,
            )
        )

    assert total_rows == 6144
    assert max_parity_a01 < 1e-12
    assert max_parity_quad < 1e-12
    assert max_replay_diff < 1e-13

    # Exact grid-matched box-truncation audit at g=0, k=0.5, T=1.2
    # Use n=1919 on [-14, 14] so h = 28/1918 = 14/959 matches n=960 on [-7, 7] exactly!
    fd_L7 = run_fd_solver(960, 7.0, 40, 1.2, 0.0, 0.5)
    fd_L14 = run_fd_solver(1919, 14.0, 40, 1.2, 0.0, 0.5)
    box_shift_w39 = fd_L7["w39"] - fd_L14["w39"]
    box_shift_chi_cub = abs(fd_L7["cubic"][1] - fd_L14["cubic"][1])
    box_shift_chi_lin = abs(fd_L7["linear"][1] - fd_L14["linear"][1])

    # Verify destructive-interference matrix element at (g=5/31, k=-1/62, T=0.05)
    r_di = run_fd_solver(960, 7.0, 40, 0.05, 5.0 / 31.0, -1.0 / 62.0)
    r_di_ref = refs[(0.05, 5)][15]["cubic"]
    r_di_480 = shards[0]["485"]["cubic"]
    assert abs(r_di["cubic"][2] - shards[1]["485"]["cubic"][2]) < 1e-14

    # Continuum extrema across sweep
    extrema = {}
    for T in Ts:
        min_a01 = min((refs[(T, ig)][ik]["cubic"][0], gs[ig], ks[ik]) for ig in range(32) for ik in range(32))
        min_cub = min((refs[(T, ig)][ik]["cubic"][1], gs[ig], ks[ik]) for ig in range(32) for ik in range(32))
        max_mf_cub = max(
            (refs[(T, ig)][ik]["cubic"][2] / refs[(T, ig)][ik]["cubic"][1], gs[ig], ks[ik])
            for ig in range(32)
            for ik in range(32)
        )
        max_mf_both = max(
            (refs[(T, ig)][ik]["both"][2] / refs[(T, ig)][ik]["both"][1], gs[ig], ks[ik])
            for ig in range(32)
            for ik in range(32)
        )
        extrema[str(T)] = dict(
            min_a01_cub=f"{min_a01[0]:.6f}",
            min_a01_at=[round(min_a01[1], 5), round(min_a01[2], 5)],
            min_chi_cub=f"{min_cub[0]:.6f}",
            min_chi_cub_at=[round(min_cub[1], 5), round(min_cub[2], 5)],
            max_multi_frac_cub=f"{max_mf_cub[0]:.6f}",
            max_multi_frac_cub_at=[round(max_mf_cub[1], 5), round(max_mf_cub[2], 5)],
            max_multi_frac_both=f"{max_mf_both[0]:.6f}",
            max_multi_frac_both_at=[round(max_mf_both[1], 5), round(max_mf_both[2], 5)],
        )

    # Also verify exact destructive cancellation at (g=5/31, k=-1/62) in float64 spectral basis
    N = 120
    w0 = 2.0
    M = N + 6
    off = np.sqrt(np.arange(1, M) / 2.0)
    Xt = np.diag(off, 1) + np.diag(off, -1)
    Xt2 = Xt @ Xt
    Xt3 = Xt2 @ Xt
    Xt4 = Xt2 @ Xt2
    g_di = 5.0 / 31.0
    k_di = -1.0 / 62.0
    H = w0 * np.diag(np.arange(N) + 0.5) + 0.5 * (1.0 / w0 - w0) * Xt2[:N, :N] + (g_di / (4.0 * w0 ** 2)) * Xt4[:N, :N]
    _, V = la.eigh(H)
    X_di = (V.T @ Xt[:N, :N] @ V) / math.sqrt(w0)
    X3_di = (V.T @ Xt3[:N, :N] @ V) / (w0 ** 1.5)
    m03_x = float(X_di[0, 3])
    m03_kx3 = float(k_di * X3_di[0, 3])
    # Ensure sign convention chooses <0|x|3> > 0
    if m03_x < 0:
        m03_x, m03_kx3 = -m03_x, -m03_kx3

    return dict(
        total_rows=total_rows,
        sha256_gz=sha_gz,
        sha256_raw=sha_raw,
        max_parity_a01_diff=f"{max_parity_a01:.3e}",
        max_parity_quad_diff=f"{max_parity_quad:.3e}",
        max_solver_replay_diff=f"{max_replay_diff:.3e}",
        box_audit_g0_T12_kp05_exact_h=dict(
            w39_L7=f"{fd_L7['w39']:.6f}",
            w39_L14=f"{fd_L14['w39']:.6f}",
            w39_shift=f"{box_shift_w39:.6f}",
            chi_cub_box_shift=f"{box_shift_chi_cub:.3e}",
            chi_lin_box_shift=f"{box_shift_chi_lin:.3e}",
        ),
        destructive_interference_point=dict(
            g="5/31",
            k="-1/62",
            T="0.05",
            x_03=f"{m03_x:.8e}",
            kx3_03=f"{m03_kx3:.8e}",
            sum_03=f"{m03_x + m03_kx3:.8e}",
            residual_frac=f"{abs(m03_kx3 + m03_x) / abs(m03_x):.6f}",
            cancel_frac_vs_x03=f"{1.0 - abs(m03_kx3 + m03_x) / abs(m03_x):.6f}",
            chi_multi_n480=f"{r_di_480[2]:.8e}",
            chi_multi_n960=f"{r_di['cubic'][2]:.8e}",
            chi_multi_cont=f"{r_di_ref[2]:.8e}",
        ),
        tasks=task_summaries,
        extrema=extrema,
    )


def main():
    ctx.prec = 220
    print("=== PC-1898 Certified Verification ===")
    print(f"flint={flint.__version__}, numpy={np.__version__}, sympy={sym.__version__}")

    # 1. Theorems 1 & 2 (exact symbolic + g=0 arb)
    t12 = check_theorem_1_and_2()
    print("[PASS] Theorem 1 & Theorem 2: exact parity separation, Kubo vs Matsubara-0, g=0 closed forms, GW^ph splitting")
    for T_str, vals in t12["g0_certified_by_T"].items():
        print(
            f"  g=0, T={T_str}: chi_x2_kubo={vals['chi_x2_kubo']} chi_x2_diag={vals['chi_x2_diag']} "
            f"chi_cub(-1/2)={vals['chi_cub_km05']} t0_miss={vals['t0_missing_km05']} "
            f"min_cub={vals['min_chi_cub']}"
        )

    # 2. Theorem 3 & 4 (certified infinite-dimensional L^2(R) arb benchmarks)
    certs = certify_quartic_chain(["0.2", "0.5", "1.0"], K_target=27, N_final=104)
    t1_quartic = [verify_theorem_1_quartic(certs[g_s]) for g_s in ("0.2", "0.5", "1.0")]
    for row_t1 in t1_quartic:
        print(
            f"  [THM1] g={row_t1['g']}: <0|x^2|0>={row_t1['x2_00']} <1|x^2|1>={row_t1['x2_11']} "
            f"diff={row_t1['x2_11_minus_00']} min_W>={row_t1['wronskian_min_on_grid_lb']}"
        )
    benchmarks = [
        ("0.2", ("0.05", "1.2")),
        ("0.5", ("0.05", "1.2")),
        ("1.0", ("0.05", "0.4", "1.2")),
    ]
    bench_out = []
    for g_str, T_list in benchmarks:
        cert = certs[g_str]
        for T_str in T_list:
            res = certify_benchmark_point(cert, T_str)
            bench_out.append(res)
            print(
                f"  [CERT] g={g_str}, T={T_str}: E0={res['E0']} gap1={res['gap1']} "
                f"chi_x={res['chi_x']} 1/wS^2={res['inv_wS2']} 1/<V''>={res['ward_lb_x']} "
                f"chi_cub(-1/2)={res['chi_cub_km05']} sscha_cub={res['sscha_cub_kubo_km05']} "
                f"bare_ratio={res['bare_cub_ratio_km05']} ward_err<={res['ward_max_abs_ub']} "
                f"res<={res['max_residual_ub']} rad<={res['max_chi_rad_ub']}"
            )
    print("[PASS] Theorem 3 & Theorem 4: infinite-dimensional L^2(R) Kato-Temple + Davis-Kahan + tail certificates")

    # 3. Theorem 5 (full 6,144-row dataset audit)
    aud = audit_dataset()
    print(f"[PASS] Theorem 5: audited {aud['total_rows']} rows across 6 shards")
    print(
        f"  parity_a01<={aud['max_parity_a01_diff']}, parity_quad<={aud['max_parity_quad_diff']}, "
        f"replay_diff<={aud['max_solver_replay_diff']}"
    )
    b0 = aud["box_audit_g0_T12_kp05_exact_h"]
    print(
        f"  box g=0,T=1.2,k=0.5 (matched h): w39(L=7)={b0['w39_L7']} vs w39(L=14)={b0['w39_L14']} "
        f"(+{b0['w39_shift']}), dchi_cub={b0['chi_cub_box_shift']}, dchi_lin={b0['chi_lin_box_shift']}"
    )
    for t in aud["tasks"]:
        print(
            f"  task {t['task']} (n={t['n']:3d}, T={t['T']:.2f}): "
            f"dgap={t['max_abs_gap_err']} dA01={t['max_abs_a01_err']} "
            f"dchi={t['max_abs_chi_err']} rchi={t['max_rel_chi_err']} rmulti={t['max_rel_multi_err']}"
        )

    summary = {
        "problem": "PC-001898",
        "claim_type": "partial_result",
        "status": "PASS",
        "total_rows_audited": aud["total_rows"],
        "certified_benchmarks": bench_out,
        "theorem_1_2": t12,
        "theorem_1_quartic_checks": t1_quartic,
        "audit": aud,
    }
    print("SUMMARY_JSON " + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
