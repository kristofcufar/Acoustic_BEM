"""
Closed-form near-singular integrals on flat P1 triangles.

The Helmholtz kernel is split as

    G = (1/R - k² R/2) / 4π + G_rem,    R = |x - y|,

where the first part holds the singular and the first non-smooth term. It is
integrated exactly here (recursions of Ylä-Oijala & Taskinen, 2003). G_rem is
smooth enough for the standard triangle rule, for any distance of x from the
element, including x inside the element.
"""
import numpy as np


def green_remainder(r: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    """
    G_rem = (exp(ikr) - 1 + k²r²/2) / (4πr) and its derivative in r.

    Uses the power series for small kr, where the formula loses digits.
    """
    z = k * r
    small = z < 0.02
    zs = np.where(small, 1.0, z)
    ez = np.exp(1j * zs)
    h = np.where(small, 1j - 1j * z**2 / 6 + z**3 / 24 + 1j * z**4 / 120,
                 (ez - 1.0 + zs**2 / 2) / zs)
    dh = np.where(small, -1j * z / 3 + z**2 / 8 + 1j * z**3 / 30,
                  (ez * (1j * zs - 1.0) + 1.0 + zs**2 / 2) / zs**2)
    return k * h / (4 * np.pi), k**2 * dh / (4 * np.pi)


def singular_part(x: np.ndarray, n_x: np.ndarray, v0: np.ndarray,
                  e1: np.ndarray, e2: np.ndarray, n_y: np.ndarray,
                  grad_N: np.ndarray, k: float,
                  in_plane: np.ndarray | bool = False
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact integrals of the singular part of G on K triangles.

    Args:
        x (np.ndarray): Field points, shape (K, 3) or (3,).
        n_x (np.ndarray): Normal at x, shape (3,).
        v0, e1, e2, n_y (np.ndarray): Triangle geometry, shape (K, 3).
        grad_N (np.ndarray): P1 surface gradients, shape (K, 3, 3).
        k (float): Wavenumber.
        in_plane (bool | np.ndarray): x lies inside the element; its height
            above the plane is set to exactly zero (principal values).

    Returns:
        S, D, Kp (K, 3): ∫ G N_j, ∫ ∂G/∂n_y N_j, ∫ ∂G/∂n_x N_j.
        I (K, 3): the vector ∫ ∇_y G.
    """
    x = np.broadcast_to(x, v0.shape)
    va = np.stack([v0, v0 + e1, v0 + e2], axis=1)              # (K,3,3)
    d = np.roll(va, -1, axis=1) - va
    t = d / np.linalg.norm(d, axis=2, keepdims=True)
    m = np.cross(t, n_y[:, None, :])                           # outward
    w = np.where(in_plane, 0.0, np.einsum("ki,ki->k", n_y, x - v0))
    rho = x - w[:, None] * n_y
    a = va - rho[:, None, :]
    t0 = np.einsum("kei,kei->ke", m, a)
    sa = np.einsum("kei,kei->ke", t, a)
    sb = sa + np.einsum("kei,kei->ke", t, d)
    R02 = t0**2 + w[:, None]**2
    Ra, Rb = np.sqrt(sa**2 + R02), np.sqrt(sb**2 + R02)

    # edge integrals of R^-1, R, R^3 (stable for either sign of s)
    fwd = sa + sb >= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        Lm = np.log(np.where(fwd, Rb + sb, Ra - sa)
                    / np.where(fwd, Ra + sa, Rb - sb))
    Lm = np.where(np.isfinite(Lm), Lm, 0.0)     # x on the edge: limit of S, D
    L1 = 0.5 * (sb * Rb - sa * Ra + R02 * Lm)
    L3 = 0.25 * (sb * Rb**3 - sa * Ra**3 + 3 * R02 * L1)
    mLm, mL1, mL3 = (np.einsum("kei,ke->ki", m, L) for L in (Lm, L1, L3))

    # surface integrals: om = w ∫ R^-3, Km = ∫ R^-1, K1 = ∫ R
    aw = np.abs(w)[:, None]
    om = np.sign(w) * np.sum(np.arctan2(t0 * sb, R02 + aw * Rb)
                             - np.arctan2(t0 * sa, R02 + aw * Ra), axis=1)
    Km = np.sum(t0 * Lm, axis=1) - w * om
    K1 = (w**2 * Km + np.sum(t0 * L1, axis=1)) / 3.0

    N0 = np.einsum("kji,ki->kj", grad_N, rho - v0)
    N0[:, 0] += 1.0                                            # N_j(rho)

    def dot(v):
        return np.einsum("kji,ki->kj", grad_N, v)

    c = k * k / 2.0
    f = 1.0 / (4.0 * np.pi)
    S1 = N0 * Km[:, None] + dot(mL1)
    S = f * (S1 - c * (N0 * K1[:, None] + dot(mL3) / 3.0))
    D3 = N0 * om[:, None] - w[:, None] * dot(mLm)
    D = f * (D3 + c * w[:, None] * S1)
    I = f * (mLm + om[:, None] * n_y
             - c * (mL1 - (w * Km)[:, None] * n_y))

    # K': ∫ n_x·(y - x) N_j R^q for q = -3 and -1
    mx = m @ n_x
    tx = np.einsum("kei,ke,ke->ki", m, t0 * Lm, mx)
    M3 = (Km[:, None] * n_x - tx
          - np.einsum("kei,ke,ke->ki", t, Rb - Ra, mx))
    M1 = (np.einsum("kei,ke,ke->ki", m, t0 * L1, mx)
          + np.einsum("kei,ke,ke->ki", t, (Rb**3 - Ra**3) / 3.0, mx)
          - K1[:, None] * n_x)
    nxy = (n_y @ n_x)[:, None]
    T3 = -N0 * (mLm @ n_x)[:, None] + dot(M3) - nxy * D3
    T1 = N0 * (mL1 @ n_x)[:, None] + dot(M1) - nxy * w[:, None] * S1
    Kp = f * (T3 + c * T1)
    return S, D, Kp, I
