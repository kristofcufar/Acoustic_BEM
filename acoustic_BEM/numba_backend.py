"""
Numba building blocks for collocation BEM assembly (phase 2 backend).

Every function here is a 1:1 port of a NumPy routine in ``integrators.py``,
``quadrature.py`` or ``matrix_assembly.py``. The NumPy code stays the
reference implementation; ``tests/test_numba_backend.py`` checks each block
against it.

numba is an optional dependency. Import this module lazily and fall back to
the NumPy path when the import fails.

Conventions:
    - Operator bitmask: S=1, D=2, Kp=4, N=8, NReg=16 (see ``OP_BITS``).
    - Accumulator ``acc`` has shape (5, 3) complex128: one row per operator
      in the order of ``OP_ORDER``, one column per local P1 function.
      Building blocks *add* to ``acc``; callers zero it.
    - Quadrature work buffers (y, w, N, Telles tmp, edge table E) are
      passed in by the caller. maue_edge_near still allocates
      a few (3,)-sized arrays per call (candidate for tuning, step 7).
"""
import math

import numpy as np
from numba import njit, prange

OP_ORDER = ("S", "D", "Kp", "N", "NReg")
OP_BITS = {"S": 1, "D": 2, "Kp": 4, "N": 8, "NReg": 16}
M_S, M_D, M_KP, M_N, M_NREG = 1, 2, 4, 8, 16
I_S, I_D, I_KP, I_N, I_NREG = 0, 1, 2, 3, 4

FOUR_PI = 4.0 * math.pi

# error_model="numpy": division by zero gives inf/nan as in the NumPy path
# (no ZeroDivisionError), and numba can skip the per-division checks.
_jit = njit(cache=True, error_model="numpy", nogil=True)
# Row drivers: one row per prange iteration. Rows are independent and
# every row runs the same compiled row body, so the parallel result is
# bit-identical to the serial driver.
_jit_par = njit(cache=True, error_model="numpy", parallel=True,
                nogil=True)
_jit_inline = njit(cache=True, error_model="numpy", inline="always")


def ops_to_mask(ops) -> int:
    """Bitmask for an iterable of operator names."""
    mask = 0
    for op in ops:
        mask |= OP_BITS[op]
    return mask


# ---------------------------------------------------------------------------
# Kernel and per-element accumulation
# ---------------------------------------------------------------------------

@_jit_inline
def _green(r, inv_r, k):
    """
    G = exp(ikr)/(4πr) and dG/dr = G (ik - 1/r), with inv_r = 1/r.

    Complex values are only multiplied by real reciprocals: numba's complex
    division raises ZeroDivisionError even with error_model="numpy", while
    the NumPy path returns inf/nan. The caller computes 1/r once and the
    kernels multiply by it (one division per point; differs from the
    NumPy path by round-off only).
    """
    kr = k * r
    G = complex(math.cos(kr), math.sin(kr)) * (inv_r * (1.0 / FOUR_PI))
    return G, G * complex(-inv_r, k)


@_jit_inline
def _green_rem(r, k):
    """Port of ``analytic.green_remainder`` (scalar)."""
    z = k * r
    z2 = z * z
    if z < 0.02:
        h = complex(z2 * z / 24.0, 1.0 - z2 / 6.0 + z2 * z2 / 120.0)
        dh = complex(z2 / 8.0, -z / 3.0 + z2 * z / 30.0)
    else:
        iz = 1.0 / z
        cz = math.cos(z)
        sz = math.sin(z)
        h = complex((cz - 1.0 + 0.5 * z2) * iz, sz * iz)
        dh = complex((-cz - z * sz + 1.0 + 0.5 * z2) * iz * iz,
                     (z * cz - sz) * iz * iz)
    f = k / FOUR_PI
    return h * f, dh * (f * k)


@_jit_inline
def element_ops(mask, k, x, nx, y, w, N, ny, gradN, acc, rem=False):
    """
    All requested operators on one element; adds to ``acc`` (5, 3).

    Port of ``ElementIntegratorCollocation.fused_block`` for K = 1.

    Args:
        mask (int): Operator bitmask.
        k (float): Wavenumber.
        x, nx (ndarray): Collocation point and its normal, shape (3,).
        y (ndarray): Physical quadrature points, shape (Q, 3).
        w (ndarray): Physical weights, shape (Q,).
        N (ndarray): Shape functions at the points, shape (Q, 3).
        ny (ndarray): Element normal, shape (3,).
        gradN (ndarray): Surface gradients of the P1 functions, (3, 3).
        acc (ndarray): Accumulator, shape (5, 3) complex128.
        rem (bool): Use only the smooth remainder of G (not for N).
    """
    Q = y.shape[0]
    nxny = nx[0] * ny[0] + nx[1] * ny[1] + nx[2] * ny[2]
    k2 = k * k
    nx0, nx1, nx2 = nx[0], nx[1], nx[2]
    ny0, ny1, ny2 = ny[0], ny[1], ny[2]
    x0, x1, x2 = x[0], x[1], x[2]
    # real and imaginary sums in local variables: much faster than complex
    # updates of ``acc`` in the loop. S: ∫ G N_j, D, K: ∫ ∂G/∂n N_j,
    # I: -∫ dG/dr r_hat
    S0r = S0i = S1r = S1i = S2r = S2i = 0.0
    D0r = D0i = D1r = D1i = D2r = D2i = 0.0
    K0r = K0i = K1r = K1i = K2r = K2i = 0.0
    I0r = I0i = I1r = I1i = I2r = I2i = 0.0
    for q in range(Q):
        d0 = x0 - y[q, 0]
        d1 = x1 - y[q, 1]
        d2 = x2 - y[q, 2]
        r = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
        if r == 0.0:
            r = 1e-16
        inv_r = 1.0 / r
        if rem:
            G, dGr = _green_rem(r, k)
        else:
            G, dGr = _green(r, inv_r, k)
        wq = w[q]
        N0 = N[q, 0]
        N1 = N[q, 1]
        N2 = N[q, 2]
        a = G.real * wq
        b = G.imag * wq
        S0r += a * N0
        S0i += b * N0
        S1r += a * N1
        S1i += b * N1
        S2r += a * N2
        S2i += b * N2
        a = dGr.real * wq * inv_r
        b = dGr.imag * wq * inv_r
        I0r -= a * d0
        I0i -= b * d0
        I1r -= a * d1
        I1i -= b * d1
        I2r -= a * d2
        I2i -= b * d2
        dny = d0 * ny0 + d1 * ny1 + d2 * ny2
        dnx = d0 * nx0 + d1 * nx1 + d2 * nx2
        f = a * dny
        g = b * dny
        D0r -= f * N0
        D0i -= g * N0
        D1r -= f * N1
        D1i -= g * N1
        D2r -= f * N2
        D2i -= g * N2
        f = a * dnx
        g = b * dnx
        K0r += f * N0
        K0i += g * N0
        K1r += f * N1
        K1i += g * N1
        K2r += f * N2
        K2i += g * N2
        if mask & M_N:
            rnxy = dnx * dny * inv_r * inv_r
            d2Gr = complex(-k2 + 2.0 * inv_r * inv_r, -2.0 * k * inv_r) * G
            fN = (-d2Gr * rnxy - (dGr * inv_r) * (nxny - rnxy)) * wq
            acc[I_N, 0] += fN * N0
            acc[I_N, 1] += fN * N1
            acc[I_N, 2] += fN * N2
    if mask & M_S:
        acc[I_S, 0] += complex(S0r, S0i)
        acc[I_S, 1] += complex(S1r, S1i)
        acc[I_S, 2] += complex(S2r, S2i)
    if mask & M_D:
        acc[I_D, 0] += complex(D0r, D0i)
        acc[I_D, 1] += complex(D1r, D1i)
        acc[I_D, 2] += complex(D2r, D2i)
    if mask & M_KP:
        acc[I_KP, 0] += complex(K0r, K0i)
        acc[I_KP, 1] += complex(K1r, K1i)
        acc[I_KP, 2] += complex(K2r, K2i)
    if mask & M_NREG:
        I0 = complex(I0r, I0i)
        I1 = complex(I1r, I1i)
        I2 = complex(I2r, I2i)
        nyI = ny0 * I0 + ny1 * I1 + ny2 * I2
        GN = (complex(S0r, S0i), complex(S1r, S1i), complex(S2r, S2i))
        for j in range(3):
            gI = gradN[j, 0] * I0 + gradN[j, 1] * I1 + gradN[j, 2] * I2
            nxg = gradN[j, 0] * nx0 + gradN[j, 1] * nx1 + gradN[j, 2] * nx2
            acc[I_NREG, j] += k2 * nxny * GN[j] - nxny * gI + nxg * nyI


# ---------------------------------------------------------------------------
# Reference -> physical mapping
# ---------------------------------------------------------------------------

@_jit
def triangle_area2(e1, e2):
    """|e1 x e2| (twice the triangle area)."""
    c0 = e1[1] * e2[2] - e1[2] * e2[1]
    c1 = e1[2] * e2[0] - e1[0] * e2[2]
    c2 = e1[0] * e2[1] - e1[1] * e2[0]
    return math.sqrt(c0 * c0 + c1 * c1 + c2 * c2)


@_jit_inline
def map_rule(xi_eta, w_ref, v0, e1, e2, a2, y, w, N):
    """
    Map a reference rule to one physical triangle (writes y, w, N).

    Port of ``map_to_physical_batch_rules`` for K = 1.

    Args:
        xi_eta (ndarray): Reference points, shape (Q, 2).
        w_ref (ndarray): Reference weights, shape (Q,).
        v0, e1, e2 (ndarray): Triangle geometry, shape (3,).
        a2 (float): |e1 x e2|.
        y, w, N (ndarray): Outputs, shapes (Q, 3), (Q,), (Q, 3).
    """
    for q in range(xi_eta.shape[0]):
        xi = xi_eta[q, 0]
        eta = xi_eta[q, 1]
        for i in range(3):
            y[q, i] = v0[i] + xi * e1[i] + eta * e2[i]
        w[q] = w_ref[q] * a2
        N[q, 0] = 1.0 - xi - eta
        N[q, 1] = xi
        N[q, 2] = eta


# ---------------------------------------------------------------------------
# Near-singular rule: Telles
# ---------------------------------------------------------------------------

@_jit_inline
def bary_proj(x, v0, e1, e2):
    """
    Clamped reference coordinates (xi, eta) of the projection of x.

    Port of ``barycentric_projection_batch`` for K = 1.
    """
    b0 = x[0] - v0[0]
    b1 = x[1] - v0[1]
    b2 = x[2] - v0[2]
    g11 = e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]
    g12 = e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2]
    g22 = e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]
    det = g11 * g22 - g12 * g12
    if abs(det) < 1e-14:
        return 1.0 / 3.0, 1.0 / 3.0
    r1 = b0 * e1[0] + b1 * e1[1] + b2 * e1[2]
    r2 = b0 * e2[0] + b1 * e2[1] + b2 * e2[2]
    xi = (g22 * r1 - g12 * r2) / det
    eta = (-g12 * r1 + g11 * r2) / det
    xi = max(xi, 0.0)
    eta = max(eta, 0.0)
    s = xi + eta
    if s > 1.0:
        xi = xi / s
        eta = eta / s
    return xi, eta


@_jit
def _det3(a00, a01, a02, a10, a11, a12, a20, a21, a22):
    return (a00 * (a11 * a22 - a12 * a21)
            - a01 * (a10 * a22 - a12 * a20)
            + a02 * (a10 * a21 - a11 * a20))


@_jit_inline
def telles_1d(nodes, t0, s0, u_map, du):
    """
    Telles cubic map of the Gauss nodes on [0, 1] (writes u_map, du).

    Solves [[1, 1, 1], [s0³, s0², s0], [3s0², 2s0, 1]] (a, b, c) = (1, t0, 0)
    with Cramer's rule. Falls back to the identity map when the cubic is
    not monotone (any du <= 0), as ``_telles_cubic_batch`` does.
    """
    s2 = s0 * s0
    s3 = s2 * s0
    m10, m11, m12 = s3, s2, s0
    m20, m21, m22 = 3.0 * s2, 2.0 * s0, 1.0
    det = _det3(1.0, 1.0, 1.0, m10, m11, m12, m20, m21, m22)
    a = _det3(1.0, 1.0, 1.0, t0, m11, m12, 0.0, m21, m22) / det
    b = _det3(1.0, 1.0, 1.0, m10, t0, m12, m20, 0.0, m22) / det
    c = _det3(1.0, 1.0, 1.0, m10, m11, t0, m20, m21, 0.0) / det
    bad = False
    for i in range(nodes.shape[0]):
        u = nodes[i]
        u_map[i] = a * u * u * u + b * u * u + c * u
        du[i] = 3.0 * a * u * u + 2.0 * b * u + c
        if du[i] <= 0.0:
            bad = True
    if bad:
        for i in range(nodes.shape[0]):
            u_map[i] = nodes[i]
            du[i] = 1.0


@_jit_inline
def telles_rule(x, v0, e1, e2, a2, nodes, wg, tmp, y, w, N):
    """
    Telles rule on one triangle for the point x (writes y, w, N).

    Port of ``barycentric_projection_batch`` + ``telles_rule_batch`` +
    ``map_to_physical_batch_rules`` for K = 1. Point order: i*n + j.

    Args:
        x (ndarray): Collocation point, shape (3,).
        v0, e1, e2 (ndarray): Triangle geometry, shape (3,).
        a2 (float): |e1 x e2|.
        nodes, wg (ndarray): Gauss-Legendre rule on [0, 1], shape (n,).
        tmp (ndarray): Work buffer, shape (4, n).
        y, w, N (ndarray): Outputs, shapes (n², 3), (n²,), (n², 3).
    """
    n = nodes.shape[0]
    us, vs = bary_proj(x, v0, e1, e2)
    telles_1d(nodes, us, min(max(us, 0.1), 0.9), tmp[0], tmp[1])
    telles_1d(nodes, vs, min(max(vs, 0.1), 0.9), tmp[2], tmp[3])
    for i in range(n):
        um = tmp[0, i]
        wi = wg[i] * tmp[1, i] * um
        for j in range(n):
            vm = tmp[2, j]
            q = i * n + j
            xi = um * (1.0 - vm)
            eta = um * vm
            for c in range(3):
                y[q, c] = v0[c] + xi * e1[c] + eta * e2[c]
            w[q] = wi * wg[j] * tmp[3, j] * a2
            N[q, 0] = 1.0 - xi - eta
            N[q, 1] = xi
            N[q, 2] = eta


# ---------------------------------------------------------------------------
# Near elements: closed-form singular part + standard rule for the remainder
# ---------------------------------------------------------------------------

@_jit
def near_element(mask, k, x, nx, v0, e1, e2, ny, gradN, y, w, N, in_plane,
                 acc):
    """
    S, D, Kp and NReg on an element close to (or containing) x.

    Port of ``near_block`` / ``analytic.singular_part`` for K = 1 (see there
    for the formulas). The operator N is ignored.
    """
    mask = mask & ~M_N
    if mask == 0:
        return
    element_ops(mask, k, x, nx, y, w, N, ny, gradN, acc, True)

    h = 0.0
    if not in_plane:
        h = (ny[0] * (x[0] - v0[0]) + ny[1] * (x[1] - v0[1])
             + ny[2] * (x[2] - v0[2]))
    ah = abs(h)
    p0 = x[0] - h * ny[0]
    p1 = x[1] - h * ny[1]
    p2 = x[2] - h * ny[2]
    om = 0.0
    Km = 0.0
    K1 = 0.0
    # sums of m L over the edges (L = ∫ R^-1, R, R^3 dl)
    A0 = A1 = A2 = 0.0
    B0 = B1 = B2 = 0.0
    C0 = C1 = C2 = 0.0
    # K' tensors times n_x
    T0 = T1 = T2 = 0.0
    U0 = U1 = U2 = 0.0
    for a in range(3):
        if a == 0:
            q0, q1, q2 = v0[0], v0[1], v0[2]
            d0, d1, d2 = e1[0], e1[1], e1[2]
        elif a == 1:
            q0, q1, q2 = v0[0] + e1[0], v0[1] + e1[1], v0[2] + e1[2]
            d0, d1, d2 = e2[0] - e1[0], e2[1] - e1[1], e2[2] - e1[2]
        else:
            q0, q1, q2 = v0[0] + e2[0], v0[1] + e2[1], v0[2] + e2[2]
            d0, d1, d2 = -e2[0], -e2[1], -e2[2]
        L = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
        d0 /= L
        d1 /= L
        d2 /= L
        m0 = d1 * ny[2] - d2 * ny[1]
        m1 = d2 * ny[0] - d0 * ny[2]
        m2 = d0 * ny[1] - d1 * ny[0]
        q0 -= p0
        q1 -= p1
        q2 -= p2
        t0 = m0 * q0 + m1 * q1 + m2 * q2
        sa = d0 * q0 + d1 * q1 + d2 * q2
        sb = sa + L
        R02 = t0 * t0 + h * h
        Ra = math.sqrt(sa * sa + R02)
        Rb = math.sqrt(sb * sb + R02)
        if sa + sb >= 0.0:
            Lm = math.log((Rb + sb) / (Ra + sa))
        else:
            Lm = math.log((Ra - sa) / (Rb - sb))
        L1 = 0.5 * (sb * Rb - sa * Ra + R02 * Lm)
        Ra3 = Ra * Ra * Ra
        Rb3 = Rb * Rb * Rb
        L3 = 0.25 * (sb * Rb3 - sa * Ra3 + 3.0 * R02 * L1)
        om += (math.atan2(t0 * sb, R02 + ah * Rb)
               - math.atan2(t0 * sa, R02 + ah * Ra))
        Km += t0 * Lm
        K1 += t0 * L1
        A0 += m0 * Lm
        A1 += m1 * Lm
        A2 += m2 * Lm
        B0 += m0 * L1
        B1 += m1 * L1
        B2 += m2 * L1
        C0 += m0 * L3
        C1 += m1 * L3
        C2 += m2 * L3
        if mask & M_KP:
            mx = m0 * nx[0] + m1 * nx[1] + m2 * nx[2]
            f = t0 * Lm * mx
            g = (Rb - Ra) * mx
            T0 -= m0 * f + d0 * g
            T1 -= m1 * f + d1 * g
            T2 -= m2 * f + d2 * g
            f = t0 * L1 * mx
            g = (Rb3 - Ra3) / 3.0 * mx
            U0 += m0 * f + d0 * g
            U1 += m1 * f + d1 * g
            U2 += m2 * f + d2 * g
    if h == 0.0:
        om = 0.0
    elif h < 0.0:
        om = -om
    Km -= h * om
    K1 = (h * h * Km + K1) / 3.0
    T0 += Km * nx[0]
    T1 += Km * nx[1]
    T2 += Km * nx[2]
    U0 -= K1 * nx[0]
    U1 -= K1 * nx[1]
    U2 -= K1 * nx[2]

    c = 0.5 * k * k
    f = 1.0 / FOUR_PI
    nxny = nx[0] * ny[0] + nx[1] * ny[1] + nx[2] * ny[2]
    Ax = A0 * nx[0] + A1 * nx[1] + A2 * nx[2]
    Bx = B0 * nx[0] + B1 * nx[1] + B2 * nx[2]
    # I = ∫ ∇_y G (singular part)
    I0 = f * (A0 + om * ny[0] - c * (B0 - h * Km * ny[0]))
    I1 = f * (A1 + om * ny[1] - c * (B1 - h * Km * ny[1]))
    I2 = f * (A2 + om * ny[2] - c * (B2 - h * Km * ny[2]))
    nyI = ny[0] * I0 + ny[1] * I1 + ny[2] * I2
    for j in range(3):
        g0, g1, g2 = gradN[j, 0], gradN[j, 1], gradN[j, 2]
        Nj = g0 * (p0 - v0[0]) + g1 * (p1 - v0[1]) + g2 * (p2 - v0[2])
        if j == 0:
            Nj += 1.0
        S1 = Nj * Km + g0 * B0 + g1 * B1 + g2 * B2
        S = f * (S1 - c * (Nj * K1 + (g0 * C0 + g1 * C1 + g2 * C2) / 3.0))
        D3 = Nj * om - h * (g0 * A0 + g1 * A1 + g2 * A2)
        if mask & M_S:
            acc[I_S, j] += S
        if mask & M_D:
            acc[I_D, j] += f * (D3 + c * h * S1)
        if mask & M_KP:
            t3 = -Nj * Ax + g0 * T0 + g1 * T1 + g2 * T2 - nxny * D3
            t1 = Nj * Bx + g0 * U0 + g1 * U1 + g2 * U2 - nxny * h * S1
            acc[I_KP, j] += f * (t3 + c * t1)
        if mask & M_NREG:
            gI = g0 * I0 + g1 * I1 + g2 * I2
            nxg = g0 * nx[0] + g1 * nx[1] + g2 * nx[2]
            acc[I_NREG, j] += k * k * nxny * S - nxny * gI + nxg * nyI


@_jit
def maue_edge_near(k, x, nx, v0, e1, e2, g_s, g_w, out):
    """
    Edge integrals with rules graded around the foot of the perpendicular.

    Port of ``ElementIntegratorCollocation.maue_edge_terms(near=True)``.
    Adds to ``out`` (3,) complex128.
    """
    verts = np.empty((3, 3))
    for c in range(3):
        verts[0, c] = v0[c]
        verts[1, c] = v0[c] + e1[c]
        verts[2, c] = v0[c] + e2[c]
    dv = np.empty(3)
    t = np.empty(3)
    txn = np.empty(3)
    bps = np.empty(5)
    ng = g_s.shape[0]
    for a in range(3):
        b_ = (a + 1) % 3
        L = 0.0
        for c in range(3):
            dv[c] = verts[b_, c] - verts[a, c]
            L += dv[c] * dv[c]
        L = math.sqrt(L)
        for c in range(3):
            t[c] = dv[c] / L
        txn[0] = t[1] * nx[2] - t[2] * nx[1]
        txn[1] = t[2] * nx[0] - t[0] * nx[2]
        txn[2] = t[0] * nx[1] - t[1] * nx[0]
        s_star = 0.0
        for c in range(3):
            s_star += (x[c] - verts[a, c]) * t[c]
        s_star /= L
        delta = 0.0
        for c in range(3):
            delta += (x[c] - (verts[a, c] + s_star * L * t[c])) ** 2
        delta = math.sqrt(delta) / L
        bps[0] = 0.0
        bps[1] = s_star - delta
        bps[2] = s_star
        bps[3] = s_star + delta
        bps[4] = 1.0
        for i in range(5):
            bps[i] = min(max(bps[i], 0.0), 1.0)
        for m in range(4):
            lo = bps[m]
            ln = bps[m + 1] - lo
            for g in range(ng):
                s = lo + ln * g_s[g]
                ws = ln * g_w[g]
                d0 = x[0] - (verts[a, 0] + s * dv[0])
                d1 = x[1] - (verts[a, 1] + s * dv[1])
                d2 = x[2] - (verts[a, 2] + s * dv[2])
                r = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
                if r == 0.0:            # as kernels.r_vec
                    r = 1e-16
                inv_r = 1.0 / r
                G, dGr = _green(r, inv_r, k)
                proj = (d0 * txn[0] + d1 * txn[1] + d2 * txn[2]) * inv_r
                f = -dGr * proj * ws * L
                out[a] += f * (1.0 - s)
                out[b_] += f * s


@_jit
def edge_regular_row(k, x, nx, eu_t, eu_y, eu_c, eu_wL, eu_s, E):
    """
    Maue edge integrals for all unique edges (writes E, shape (Eu, 2)).

    Port of the first half of ``DiscontinuousAssembler._edge_regular_all``.
    Uses d·(t x n_x) = t·(n_x x x) - (y x t)·n_x with d = x - y.
    """
    nxx0 = nx[1] * x[2] - nx[2] * x[1]
    nxx1 = nx[2] * x[0] - nx[0] * x[2]
    nxx2 = nx[0] * x[1] - nx[1] * x[0]
    P = eu_s.shape[0]
    for e in range(eu_t.shape[0]):
        tp = eu_t[e, 0] * nxx0 + eu_t[e, 1] * nxx1 + eu_t[e, 2] * nxx2
        E0 = 0j
        E1 = 0j
        for p in range(P):
            d0 = x[0] - eu_y[e, p, 0]
            d1 = x[1] - eu_y[e, p, 1]
            d2 = x[2] - eu_y[e, p, 2]
            r = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
            inv_r = 1.0 / r
            G, dGr = _green(r, inv_r, k)
            proj = tp - (eu_c[e, p, 0] * nx[0] + eu_c[e, p, 1] * nx[1]
                         + eu_c[e, p, 2] * nx[2])
            f = -dGr * (proj * eu_wL[e, p] * inv_r)
            E0 += f * (1.0 - eu_s[p])
            E1 += f * eu_s[p]
        E[e, 0] = E0
        E[e, 1] = E1


@_jit_inline
def edge_scatter(E, edge_id, edge_sign, edge_first, el, out):
    """
    Add the unique-edge results of element ``el`` to ``out`` (3,).

    Port of the second half of ``_edge_regular_all``: edge a runs from local
    node a to node a+1; its orientation sign and endpoint order are applied.
    """
    for a in range(3):
        eid = edge_id[el, a]
        sg = edge_sign[el, a]
        f = edge_first[el, a]
        out[a] += sg * E[eid, f]
        out[(a + 1) % 3] += sg * E[eid, 1 - f]


# ---------------------------------------------------------------------------
# Discontinuous P1: row kernel and packed data
# ---------------------------------------------------------------------------

@_jit
def _dc_buffers(nt, n_eu):
    """Per-row work buffers of the discontinuous row body."""
    Qt = nt * nt
    return (np.zeros((5, 3), dtype=np.complex128), np.empty((Qt, 3)),
            np.empty(Qt), np.empty((Qt, 3)), np.empty((4, nt)),
            np.zeros(3, dtype=np.complex128),
            np.empty((n_eu, 2), dtype=np.complex128))


@_jit
def _dc_row(row, mask, k, do_edges, X, NX, own_of, thr,
            centroids, v0, e1, e2, a2, n_hat, grad_N,
            y_reg, w_reg, N_reg, tel_n, tel_w,
            edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
            edge_id, edge_sign, edge_first, slot, out,
            acc, ty, tw, tN, tmp, eout, E):
    """One collocation row of :func:`assemble_dc_rows` (writes out[:, row])."""
    Ne = v0.shape[0]
    mask_n = mask & M_N                 # near elements: N via Telles
    x = X[row]
    nx = NX[row]
    own = own_of[row]
    if do_edges:
        edge_regular_row(k, x, nx, eu_t, eu_y, eu_c, eu_wL, eu_s, E)
    for e in range(Ne):
        acc[:, :] = 0.0
        dc0 = centroids[e, 0] - x[0]
        dc1 = centroids[e, 1] - x[1]
        dc2 = centroids[e, 2] - x[2]
        near = math.sqrt(dc0 * dc0 + dc1 * dc1 + dc2 * dc2) < thr[e]
        if near or e == own:
            near = True
            near_element(mask, k, x, nx, v0[e], e1[e], e2[e], n_hat[e],
                         grad_N[e], y_reg[e], w_reg[e], N_reg, e == own, acc)
            if mask_n:
                telles_rule(x, v0[e], e1[e], e2[e], a2[e], tel_n, tel_w,
                            tmp, ty, tw, tN)
                element_ops(mask_n, k, x, nx, ty, tw, tN, n_hat[e],
                            grad_N[e], acc)
        else:
            element_ops(mask, k, x, nx, y_reg[e], w_reg[e], N_reg,
                        n_hat[e], grad_N[e], acc)
        if do_edges:
            eout[:] = 0.0
            if near:
                maue_edge_near(k, x, nx, v0[e], e1[e], e2[e], edg_n,
                               edg_w, eout)
            else:
                edge_scatter(E, edge_id, edge_sign, edge_first, e, eout)
            for j in range(3):
                acc[I_NREG, j] += eout[j]
        for i in range(5):
            s = slot[i]
            if s >= 0:
                for j in range(3):
                    out[s, row, 3 * e + j] = acc[i, j]


@_jit
def assemble_dc_rows(row0, row1, mask, k, edges, X, NX, own_of, thr,
                     centroids, v0, e1, e2, a2, n_hat, grad_N,
                     y_reg, w_reg, N_reg, tel_n, tel_w,
                     edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                     edge_id, edge_sign, edge_first, slot, out, done):
    """
    Collocation rows ``row0 .. row1-1`` of the discontinuous P1 operators
    (serial driver; :func:`assemble_dc_rows_par` is the parallel one).

    Same element treatment as ``DiscontinuousAssembler.assemble_many``:
        - near elements (centroid distance < thr[e]) and the own element
          ``own_of[row]``: closed-form rule, N with the Telles rule;
        - regular elements: shared rule ``y_reg, w_reg, N_reg``;
        - NReg with ``edges``: graded edge rule on near elements (own
          included), unique-edge table on regular elements.

    Args:
        mask (int): Operator bitmask.
        edges (bool): Add the Maue edge terms to NReg.
        slot (ndarray): (5,) int, position of each operator in ``out``
            (-1 if not requested), in the order of ``OP_ORDER``.
        out (ndarray): (n_ops, R, 3*Ne) complex128; rows are overwritten.
        done (ndarray): (R,) uint8; set to 1 when a row is finished (read
            by the progress bar while the kernel runs).
    """
    do_edges = edges and (mask & M_NREG) != 0
    n_eu = eu_t.shape[0] if do_edges else 0
    acc, ty, tw, tN, tmp, eout, E = _dc_buffers(tel_n.shape[0], n_eu)
    for row in range(row0, row1):
        _dc_row(row, mask, k, do_edges, X, NX, own_of, thr,
                centroids, v0, e1, e2, a2, n_hat, grad_N,
                y_reg, w_reg, N_reg, tel_n, tel_w,
                edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                edge_id, edge_sign, edge_first, slot, out,
                acc, ty, tw, tN, tmp, eout, E)
        done[row] = 1


@_jit_par
def assemble_dc_rows_par(row0, row1, mask, k, edges, X, NX, own_of, thr,
                     centroids, v0, e1, e2, a2, n_hat, grad_N,
                     y_reg, w_reg, N_reg, tel_n, tel_w,
                     edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                     edge_id, edge_sign, edge_first, slot, out, done):
    """Parallel driver of :func:`assemble_dc_rows` (prange over rows)."""
    do_edges = edges and (mask & M_NREG) != 0
    n_eu = eu_t.shape[0] if do_edges else 0
    nt = tel_n.shape[0]
    for row in prange(row0, row1):
        acc, ty, tw, tN, tmp, eout, E = _dc_buffers(nt, n_eu)
        _dc_row(row, mask, k, do_edges, X, NX, own_of, thr,
                centroids, v0, e1, e2, a2, n_hat, grad_N,
                y_reg, w_reg, N_reg, tel_n, tel_w,
                edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                edge_id, edge_sign, edge_first, slot, out,
                acc, ty, tw, tN, tmp, eout, E)
        done[row] = 1


def pack_dc(assembler) -> dict:
    """
    Contiguous arrays for :func:`assemble_dc_rows` from a
    ``DiscontinuousAssembler``. k-independent; build once and reuse.
    """
    from acoustic_BEM.quadrature import gauss_legendre_1d

    m = assembler.mesh
    em = assembler.element_mesh
    R = assembler.num_collocation
    own_of = np.arange(R, dtype=np.int64) // 3   # element containing x
    c = np.ascontiguousarray
    f64 = np.float64
    tel_n, tel_w = gauss_legendre_1d(10)
    edg_n, edg_w = gauss_legendre_1d(10)
    if assembler.maue_edge_terms:
        eu = dict(eu_t=c(assembler._eu_t, f64), eu_y=c(assembler._eu_y, f64),
                  eu_c=c(assembler._eu_c, f64),
                  eu_wL=c(assembler._eu_wL, f64),
                  eu_s=c(assembler._eu_s, f64),
                  edge_id=c(assembler._edge_id, np.int64),
                  edge_sign=c(assembler._edge_sign, f64),
                  edge_first=c(assembler._edge_first, np.int64))
    else:
        eu = dict(eu_t=np.zeros((0, 3)), eu_y=np.zeros((0, 1, 3)),
                  eu_c=np.zeros((0, 1, 3)), eu_wL=np.zeros((0, 1)),
                  eu_s=np.zeros(1), edge_id=np.zeros((0, 3), np.int64),
                  edge_sign=np.zeros((0, 3)),
                  edge_first=np.zeros((0, 3), np.int64))
    return dict(
        X=c(em.collocation_points, f64), NX=c(em.collocation_normals, f64),
        own_of=own_of,
        thr=c(np.broadcast_to(assembler.near_threshold * m.char_length,
                              (m.num_elements,)), f64),
        centroids=c(m.centroids, f64), v0=c(m.v0, f64), e1=c(m.e1, f64),
        e2=c(m.e2, f64),
        a2=c(np.linalg.norm(np.cross(m.e1, m.e2), axis=1), f64),
        n_hat=c(m.n_hat, f64), grad_N=c(assembler._grad_N, f64),
        y_reg=c(assembler._y_reg, f64), w_reg=c(assembler._w_reg_phys, f64),
        N_reg=c(assembler.N_reg, f64),
        tel_n=tel_n, tel_w=tel_w,
        edg_n=edg_n, edg_w=edg_w, **eu)


_DC_ARGS = ("X", "NX", "own_of", "thr", "centroids", "v0", "e1", "e2", "a2",
            "n_hat", "grad_N", "y_reg", "w_reg", "N_reg", "tel_n", "tel_w",
            "edg_n", "edg_w", "eu_t", "eu_y", "eu_c",
            "eu_wL", "eu_s", "edge_id", "edge_sign", "edge_first")


def assemble_dc(assembler, ops, pack=None, row0=0, row1=None,
                out=None, parallel=True, done=None) -> dict:
    """
    Assemble discontinuous P1 operators with the numba row kernel.

    Args:
        assembler: ``DiscontinuousAssembler`` (geometry, k, options).
        ops (tuple[str, ...]): Operators, subset of ``OP_ORDER``.
        pack (dict | None): Result of :func:`pack_dc` (built if None).
        row0, row1 (int): Row range (default: all rows).
        out (ndarray | None): Preallocated (len(ops), R, 3*Ne) complex128.
        parallel (bool): prange driver (default) or the serial one.
        done (ndarray | None): (rows,) uint8 progress flags, set to 1 per
            finished row (allocated if None).

    Returns:
        dict[str, ndarray]: Operator -> (R, 3*Ne) view into ``out``.
    """
    if pack is None:
        pack = pack_dc(assembler)
    R = assembler.num_collocation
    row1 = R if row1 is None else row1
    if out is None:
        out = np.zeros((len(ops), R, assembler.num_dofs),
                       dtype=np.complex128)
    slot = np.full(5, -1, dtype=np.int64)
    for i, op in enumerate(ops):
        slot[OP_ORDER.index(op)] = i
    if done is None:
        done = np.zeros(R, dtype=np.uint8)
    kernel = assemble_dc_rows_par if parallel else assemble_dc_rows
    kernel(row0, row1, ops_to_mask(ops),
                     float(assembler.integrator.k),
                     bool(assembler.maue_edge_terms),
                     *(pack[a] for a in _DC_ARGS), slot, out, done)
    return {op: out[i] for i, op in enumerate(ops)}


# ---------------------------------------------------------------------------
# Continuous P1: row kernel and packed data
# ---------------------------------------------------------------------------

@_jit
def _c_buffers(nt, Qd):
    """Per-row work buffers of the continuous row body."""
    Qb = max(nt * nt, Qd)
    return (np.zeros((5, 3), dtype=np.complex128), np.empty((Qb, 3)),
            np.empty(Qb), np.empty((Qb, 3)), np.empty((4, nt)))


@_jit
def _c_row(row, mask, k, X, NX, conn, thr, centroids,
           v0, e1, e2, a2, n_hat, grad_N, y_reg, w_reg, N_reg,
           tel_n, tel_w, duf_xi, duf_w, slot, out, acc, ty, tw, tN, tmp):
    """One collocation row of :func:`assemble_c_rows` (writes out[:, row])."""
    Ne = v0.shape[0]
    Nn = out.shape[2]
    nt = tel_n.shape[0]
    Qt = nt * nt
    Qd = duf_w.shape[1]
    mask_sing = mask & ~M_KP
    x = X[row]
    nx = NX[row]
    for i in range(5):
        s = slot[i]
        if s >= 0:
            for c in range(Nn):
                out[s, row, c] = 0.0
    for e in range(Ne):
        acc[:, :] = 0.0
        loc = -1
        for j in range(3):
            if conn[e, j] == row:
                loc = j
        if loc >= 0:
            if mask_sing == 0:
                continue
            map_rule(duf_xi[loc], duf_w[loc], v0[e], e1[e], e2[e], a2[e],
                     ty[:Qd], tw[:Qd], tN[:Qd])
            element_ops(mask_sing, k, x, nx, ty[:Qd], tw[:Qd], tN[:Qd],
                        n_hat[e], grad_N[e], acc)
        else:
            dc0 = centroids[e, 0] - x[0]
            dc1 = centroids[e, 1] - x[1]
            dc2 = centroids[e, 2] - x[2]
            if math.sqrt(dc0 * dc0 + dc1 * dc1 + dc2 * dc2) < thr[e]:
                near_element(mask, k, x, nx, v0[e], e1[e], e2[e], n_hat[e],
                             grad_N[e], y_reg[e], w_reg[e], N_reg, False, acc)
                if mask & M_N:
                    telles_rule(x, v0[e], e1[e], e2[e], a2[e], tel_n, tel_w,
                                tmp, ty[:Qt], tw[:Qt], tN[:Qt])
                    element_ops(M_N, k, x, nx, ty[:Qt], tw[:Qt], tN[:Qt],
                                n_hat[e], grad_N[e], acc)
            else:
                element_ops(mask, k, x, nx, y_reg[e], w_reg[e], N_reg,
                            n_hat[e], grad_N[e], acc)
        for i in range(5):
            s = slot[i]
            if s >= 0:
                for j in range(3):
                    out[s, row, conn[e, j]] += acc[i, j]


@_jit
def assemble_c_rows(row0, row1, mask, k, X, NX, conn, thr, centroids,
                    v0, e1, e2, a2, n_hat, grad_N, y_reg, w_reg, N_reg,
                    tel_n, tel_w, duf_xi, duf_w, slot, out, done):
    """
    Collocation rows ``row0 .. row1-1`` of the continuous P1 operators
    (serial driver; :func:`assemble_c_rows_par` is the parallel one).

    Same element treatment as ``ContinuousAssembler.assemble_many``:
        - singular elements (``row`` is one of their nodes): Duffy rule
          for the local vertex of the node; Kp is skipped (zero with the
          facet normal);
        - near elements (centroid distance < thr[e]): closed-form rule,
          N with the Telles rule;
        - regular elements: shared rule ``y_reg, w_reg, N_reg``.
    Element results are added to the global columns ``conn[e, j]`` in
    element order (as ``np.bincount`` over the flat connectivity).

    Args:
        mask (int): Operator bitmask.
        X, NX (ndarray): Nodes and nodal normals, shape (Nn, 3).
        conn (ndarray): Connectivity, shape (Ne, 3) int64.
        duf_xi, duf_w (ndarray): Duffy reference rules for the three
            singular vertices, shapes (3, Qd, 2) and (3, Qd).
        slot (ndarray): (5,) int, position of each operator in ``out``
            (-1 if not requested), in the order of ``OP_ORDER``.
        out (ndarray): (n_ops, Nn, Nn) complex128; rows are overwritten.
        done (ndarray): (Nn,) uint8; set to 1 when a row is finished.
    """
    acc, ty, tw, tN, tmp = _c_buffers(tel_n.shape[0], duf_w.shape[1])
    for row in range(row0, row1):
        _c_row(row, mask, k, X, NX, conn, thr, centroids,
               v0, e1, e2, a2, n_hat, grad_N, y_reg, w_reg, N_reg,
               tel_n, tel_w, duf_xi, duf_w, slot, out, acc, ty, tw, tN, tmp)
        done[row] = 1


@_jit_par
def assemble_c_rows_par(row0, row1, mask, k, X, NX, conn, thr, centroids,
                    v0, e1, e2, a2, n_hat, grad_N, y_reg, w_reg, N_reg,
                    tel_n, tel_w, duf_xi, duf_w, slot, out, done):
    """Parallel driver of :func:`assemble_c_rows` (prange over rows)."""
    nt = tel_n.shape[0]
    Qd = duf_w.shape[1]
    for row in prange(row0, row1):
        acc, ty, tw, tN, tmp = _c_buffers(nt, Qd)
        _c_row(row, mask, k, X, NX, conn, thr, centroids,
               v0, e1, e2, a2, n_hat, grad_N, y_reg, w_reg, N_reg,
               tel_n, tel_w, duf_xi, duf_w, slot, out, acc, ty, tw, tN, tmp)
        done[row] = 1


def pack_c(assembler) -> dict:
    """
    Contiguous arrays for :func:`assemble_c_rows` from a
    ``ContinuousAssembler``. k-independent; build once and reuse.
    """
    from acoustic_BEM.quadrature import gauss_legendre_1d, duffy_rule

    m = assembler.mesh
    cache = assembler.cache
    c = np.ascontiguousarray
    f64 = np.float64
    tel_n, tel_w = gauss_legendre_1d(10)
    duffy_ref = [duffy_rule(n_leg=10, sing_vert_int=loc) for loc in range(3)]
    return dict(
        X=c(m.mesh_nodes, f64), NX=c(m.node_n_hat, f64),
        conn=c(m.mesh_elements, np.int64),
        thr=c(np.broadcast_to(assembler.near_threshold * m.char_length,
                              (m.num_elements,)), f64),
        centroids=c(m.centroids, f64), v0=c(m.v0, f64), e1=c(m.e1, f64),
        e2=c(m.e2, f64),
        a2=c(np.linalg.norm(np.cross(m.e1, m.e2), axis=1), f64),
        n_hat=c(m.n_hat, f64), grad_N=c(assembler._grad_N, f64),
        y_reg=c(cache._y_reg, f64), w_reg=c(cache._w_reg_phys, f64),
        N_reg=c(cache.N_reg, f64), tel_n=tel_n, tel_w=tel_w,
        duf_xi=c(np.stack([d[0] for d in duffy_ref]), f64),
        duf_w=c(np.stack([d[1] for d in duffy_ref]), f64))


_C_ARGS = ("X", "NX", "conn", "thr", "centroids", "v0", "e1", "e2", "a2",
           "n_hat", "grad_N", "y_reg", "w_reg", "N_reg", "tel_n", "tel_w",
           "duf_xi", "duf_w")


def assemble_c(assembler, ops, pack=None, row0=0, row1=None,
               out=None, parallel=True, done=None) -> dict:
    """
    Assemble continuous P1 operators with the numba row kernel.

    Args:
        assembler: ``ContinuousAssembler`` (geometry, k, options).
        ops (tuple[str, ...]): Operators, subset of ``OP_ORDER``.
        pack (dict | None): Result of :func:`pack_c` (built if None).
        row0, row1 (int): Row range (default: all rows).
        out (ndarray | None): Preallocated (len(ops), Nn, Nn) complex128.
        parallel (bool): prange driver (default) or the serial one.
        done (ndarray | None): (rows,) uint8 progress flags, set to 1 per
            finished row (allocated if None).

    Returns:
        dict[str, ndarray]: Operator -> (Nn, Nn) view into ``out``.
    """
    if pack is None:
        pack = pack_c(assembler)
    Nn = assembler.Nn
    row1 = Nn if row1 is None else row1
    if out is None:
        out = np.zeros((len(ops), Nn, Nn), dtype=np.complex128)
    slot = np.full(5, -1, dtype=np.int64)
    for i, op in enumerate(ops):
        slot[OP_ORDER.index(op)] = i
    if done is None:
        done = np.zeros(Nn, dtype=np.uint8)
    kernel = assemble_c_rows_par if parallel else assemble_c_rows
    kernel(row0, row1, ops_to_mask(ops),
                    float(assembler.integrator.k),
                    *(pack[a] for a in _C_ARGS), slot, out, done)
    return {op: out[i] for i, op in enumerate(ops)}


# ---------------------------------------------------------------------------
# Continuous P1 with off-node collocation: DC rows averaged per node
# ---------------------------------------------------------------------------

@_jit
def _off_node_row(node, pts, ptr, conn, nops, mask, k, X, NX, own_of, thr,
                  centroids, v0, e1, e2, a2, n_hat, grad_N,
                  y_reg, w_reg, N_reg, tel_n, tel_w,
                  edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                  edge_id, edge_sign, edge_first, slot, out,
                  buf, acc, ty, tw, tN, tmp, eout, E):
    """Row ``node``: mean of the DC rows of its interior points."""
    Ne = v0.shape[0]
    out[:, node, :] = 0.0
    weight = 1.0 / (ptr[node + 1] - ptr[node])
    for i in range(ptr[node], ptr[node + 1]):
        p = pts[i]
        _dc_row(0, mask, k, False, X[p:p + 1], NX[p:p + 1], own_of[p:p + 1],
                thr, centroids, v0, e1, e2, a2, n_hat, grad_N,
                y_reg, w_reg, N_reg, tel_n, tel_w,
                edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                edge_id, edge_sign, edge_first, slot, buf,
                acc, ty, tw, tN, tmp, eout, E)
        for s in range(nops):
            for e in range(Ne):
                for j in range(3):
                    out[s, node, conn[e, j]] += weight * buf[s, 0, 3 * e + j]


@_jit
def assemble_off_node_rows(row0, row1, pts, ptr, conn, mask, k, X, NX, own_of,
                           thr, centroids, v0, e1, e2, a2, n_hat, grad_N,
                           y_reg, w_reg, N_reg, tel_n, tel_w,
                           edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                           edge_id, edge_sign, edge_first, slot, out, done):
    """
    Rows ``row0 .. row1-1`` of the continuous P1 operators with off-node
    collocation (serial driver).

    Args:
        pts, ptr (ndarray): Interior collocation points of node i are
            ``pts[ptr[i]:ptr[i + 1]]``.
        conn (ndarray): Connectivity, shape (Ne, 3) int64.
        Others: see :func:`assemble_dc_rows`; ``out`` is (n_ops, Nn, Nn).
    """
    nops = out.shape[0]
    for node in range(row0, row1):
        acc, ty, tw, tN, tmp, eout, E = _dc_buffers(tel_n.shape[0], 0)
        buf = np.empty((nops, 1, 3 * v0.shape[0]), dtype=np.complex128)
        _off_node_row(node, pts, ptr, conn, nops, mask, k, X, NX, own_of,
                      thr, centroids, v0, e1, e2, a2, n_hat, grad_N,
                      y_reg, w_reg, N_reg, tel_n, tel_w,
                      edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                      edge_id, edge_sign, edge_first, slot, out,
                      buf, acc, ty, tw, tN, tmp, eout, E)
        done[node] = 1


@_jit_par
def assemble_off_node_rows_par(row0, row1, pts, ptr, conn, mask, k, X, NX,
                               own_of, thr, centroids, v0, e1, e2, a2, n_hat,
                               grad_N, y_reg, w_reg, N_reg, tel_n, tel_w,
                                edg_n, edg_w, eu_t, eu_y, eu_c,
                               eu_wL, eu_s, edge_id, edge_sign, edge_first,
                               slot, out, done):
    """Parallel driver of :func:`assemble_off_node_rows`."""
    nops = out.shape[0]
    for node in prange(row0, row1):
        acc, ty, tw, tN, tmp, eout, E = _dc_buffers(tel_n.shape[0], 0)
        buf = np.empty((nops, 1, 3 * v0.shape[0]), dtype=np.complex128)
        _off_node_row(node, pts, ptr, conn, nops, mask, k, X, NX, own_of,
                      thr, centroids, v0, e1, e2, a2, n_hat, grad_N,
                      y_reg, w_reg, N_reg, tel_n, tel_w,
                      edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                      edge_id, edge_sign, edge_first, slot, out,
                      buf, acc, ty, tw, tN, tmp, eout, E)
        done[node] = 1


def pack_off_node(assembler) -> dict:
    """:func:`pack_dc` data plus the node -> interior point lists."""
    conn = np.ascontiguousarray(assembler.mesh.mesh_elements, np.int64)
    flat = conn.ravel()
    counts = np.bincount(flat, minlength=assembler.Nn)
    return dict(pack_dc(assembler._off_node), conn=conn,
                pts=np.argsort(flat, kind="stable").astype(np.int64),
                ptr=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))


def assemble_off_node(assembler, ops, pack=None, row0=0, row1=None,
                      out=None, parallel=True, done=None) -> dict:
    """
    Assemble continuous P1 operators with off-node collocation. Arguments
    and return value as in :func:`assemble_c`.
    """
    if pack is None:
        pack = pack_off_node(assembler)
    Nn = assembler.Nn
    row1 = Nn if row1 is None else row1
    if out is None:
        out = np.zeros((len(ops), Nn, Nn), dtype=np.complex128)
    slot = np.full(5, -1, dtype=np.int64)
    for i, op in enumerate(ops):
        slot[OP_ORDER.index(op)] = i
    if done is None:
        done = np.zeros(Nn, dtype=np.uint8)
    kernel = assemble_off_node_rows_par if parallel else assemble_off_node_rows
    kernel(row0, row1, pack["pts"], pack["ptr"], pack["conn"],
           ops_to_mask(ops), float(assembler.integrator.k),
           *(pack[a] for a in _DC_ARGS), slot, out, done)
    return {op: out[i] for i, op in enumerate(ops)}
