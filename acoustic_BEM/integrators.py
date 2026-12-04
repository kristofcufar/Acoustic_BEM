import numpy as np

from acoustic_BEM.analytic import green_remainder, singular_part
from acoustic_BEM.kernels import G, d2G_dr2, dG_dr, r_vec
from acoustic_BEM.quadrature import gauss_legendre_1d

OPERATORS = ("S", "D", "Kp", "N", "NReg")


def p1_gradients(v0: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    """
    Surface gradients of the three P1 shape functions on flat triangles.

    Args:
        v0, e1, e2 (np.ndarray): Triangle geometry, shape (K, 3).

    Returns:
        np.ndarray: Gradients, shape (K, 3, 3) [element, function, xyz].
    """
    G11 = np.einsum("ki,ki->k", e1, e1)
    G12 = np.einsum("ki,ki->k", e1, e2)
    G22 = np.einsum("ki,ki->k", e2, e2)
    det = G11 * G22 - G12 * G12
    # Guard for degenerate triangles; relative, so independent of the units
    det = np.maximum(det, 1e-14 * G11 * G22 + 1e-300)
    g1 = (G22 / det)[:, None] * e1 - (G12 / det)[:, None] * e2
    g2 = -(G12 / det)[:, None] * e1 + (G11 / det)[:, None] * e2
    dN_ref = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    return (dN_ref[None, :, 0, None] * g1[:, None, :]
            + dN_ref[None, :, 1, None] * g2[:, None, :])


class ElementIntegratorCollocation:
    """
    Boundary integrals over blocks of flat P1 elements for one collocation
    point x, with the Helmholtz kernel G:

        S    : ∫ G N_j dS                  (single layer)
        D    : ∫ ∂G/∂n_y N_j dS            (double layer)
        Kp   : ∫ ∂G/∂n_x N_j dS            (adjoint double layer)
        N    : ∫ ∂²G/(∂n_x ∂n_y) N_j dS    (hypersingular)
        NReg : N in the regularised form of Maue,
               ∫ k² (n_x·n_y) G N_j - (n_x × ∇_y G)·(n_y × ∇_Γ N_j) dS
    """

    def __init__(self, k: float):
        """
        Initialize the element integrator.

        Args:
            k: Wavenumber for Helmholtz kernel.
        """
        self.k = k

    def maue_edge_terms(self,
                        x: np.ndarray,
                        x_normal: np.ndarray,
                        y_v0: np.ndarray,
                        y_e1: np.ndarray,
                        y_e2: np.ndarray,
                        near: bool = False,
                        n_gauss: int = 6) -> np.ndarray:
        """
        Edge line integrals of the Maue (Stokes) regularisation of N.

        Integrating by parts on a single flat element T gives
            ∫_T φ (n_y × ∇_y)·W dS = ∮_∂T φ W·t dl - ∫_T W·(n_y × ∇_Γ φ) dS,
        with W = n_x × ∇_y G. For continuous φ the line integrals cancel
        between neighbouring elements. For discontinuous elements they do
        not, and this function returns them:
            E_j = ∮_∂T N_j(y) ∇_y G(x, y)·(t × n_x) dl,
        where t is the edge tangent, counter-clockwise about n_y
        (v0 → v1 → v2).

        Args:
            x (np.ndarray): Collocation point, shape (3,).
            x_normal (np.ndarray): Normal at x, shape (3,).
            y_v0, y_e1, y_e2 (np.ndarray): Element geometry, shape (K, 3).
            near (bool): If True, each edge is split around the foot of the
                perpendicular from x, with Gauss rules graded to the
                distance. Use for elements close to x.
            n_gauss (int): Gauss points per (sub)interval.

        Returns:
            np.ndarray: Edge contributions, shape (K, 3).
        """
        K = len(y_v0)
        verts = np.stack([y_v0, y_v0 + y_e1, y_v0 + y_e2], axis=1)  # (K,3,3)
        va = verts                                   # edge a: a -> a+1
        vb = np.roll(verts, -1, axis=1)
        d = vb - va                                  # (K,3,3)
        L = np.linalg.norm(d, axis=2)                # (K,3)
        t = d / L[:, :, None]

        g_s, g_w = gauss_legendre_1d(n_gauss)
        if not near:
            s = np.broadcast_to(g_s, (K, 3, n_gauss))
            ws = np.broadcast_to(g_w, (K, 3, n_gauss))
        else:
            # breakpoints {0, s*-δ, s*, s*+δ, 1} clipped to [0, 1]
            s_star = np.einsum("kei,kei->ke", x - va, t) / L
            foot = va + (s_star * L)[:, :, None] * t
            delta = np.linalg.norm(x - foot, axis=2) / L
            bps = np.clip(np.stack([np.zeros_like(s_star), s_star - delta,
                                    s_star, s_star + delta,
                                    np.ones_like(s_star)], axis=-1),
                          0.0, 1.0)                           # (K,3,5)
            a_, b_ = bps[..., :-1], bps[..., 1:]               # (K,3,4)
            # empty (clipped) subintervals get zero weight
            s = (a_[..., None] + (b_ - a_)[..., None] * g_s).reshape(K, 3, -1)
            ws = ((b_ - a_)[..., None] * g_w).reshape(K, 3, -1)

        y = va[:, :, None, :] + s[..., None] * d[:, :, None, :]   # (K,3,P,3)
        r_norm, r_hat = r_vec(x[None, None, None, :], y)[1:]
        Gv = G(r_norm, self.k)
        dGr = dG_dr(r_norm, Gv, self.k)
        grad_y_G = -dGr[..., None] * r_hat                           # (K,3,P,3)
        t_x_nx = np.cross(t, x_normal[None, None, :])                # (K,3,3)
        f = np.einsum("kepi,kei->kep", grad_y_G, t_x_nx) * ws * L[:, :, None]

        out = np.zeros((K, 3), dtype=np.complex128)
        for e_ in range(3):
            out[:, e_] += np.sum(f[:, e_, :] * (1.0 - s[:, e_, :]), axis=1)
            out[:, (e_ + 1) % 3] += np.sum(f[:, e_, :] * s[:, e_, :], axis=1)
        return out

    def fused_block(self,
                    ops: tuple[str, ...],
                    x: np.ndarray,
                    n_x: np.ndarray,
                    y: np.ndarray,
                    w: np.ndarray,
                    N: np.ndarray,
                    n_y: np.ndarray,
                    grad_N: np.ndarray | None = None,
                    remainder: bool = False) -> dict[str, np.ndarray]:
        """
        Several boundary operators on a block of K elements in one pass.

        r, G and dG/dr are computed once and shared.

        Args:
            ops: Any subset of {"S", "D", "Kp", "N", "NReg"}.
            x (np.ndarray): Collocation point, shape (3,).
            n_x (np.ndarray): Normal at x, shape (3,).
            y (np.ndarray): Physical quadrature points, shape (K, Q, 3).
            w (np.ndarray): Physical weights, shape (K, Q).
            N (np.ndarray): Shape functions, shape (Q, 3) (shared rule) or
                (K, Q, 3) (per-element rule).
            n_y (np.ndarray): Element normals, shape (K, 3).
            grad_N (np.ndarray | None): Surface gradients of the P1 shape
                functions, shape (K, 3, 3) [element, function, xyz].
                Required for "NReg".
            remainder (bool): Use only the smooth part of G (see
                ``near_block``). Not available for "N".

        Returns:
            dict[str, np.ndarray]: Operator -> local rows, shape (K, 3).
        """
        k = self.k
        d = x[None, None, :] - y
        r = np.sqrt(np.einsum("kqi,kqi->kq", d, d))
        r = np.where(r == 0, 1e-16, r)
        r_hat = d / r[..., None]
        if remainder:
            Gv, dGr = green_remainder(r, k)
        else:
            Gv = G(r, k)
            dGr = dG_dr(r, Gv, k)

        if N.ndim == 2:
            def integ(f):
                return (f * w) @ N
        else:
            def integ(f):
                return np.einsum("kq,kqj->kj", f * w, N)

        out = {}
        rn_x = r_hat @ n_x if ("Kp" in ops or "N" in ops) else None
        rn_y = (np.einsum("kqi,ki->kq", r_hat, n_y)
                if ("D" in ops or "N" in ops) else None)
        GN = integ(Gv) if ("S" in ops or "NReg" in ops) else None

        for op in ops:
            if op == "S":
                out[op] = GN
            elif op == "D":
                out[op] = integ(-dGr * rn_y)
            elif op == "Kp":
                out[op] = integ(dGr * rn_x)
            elif op == "N":
                nxny = (n_y @ n_x)[:, None]
                f = (-d2G_dr2(r, Gv, k) * rn_x * rn_y
                     - (dGr / r) * (nxny - rn_x * rn_y))
                out[op] = integ(f)
            elif op == "NReg":
                if grad_N is None:
                    raise ValueError("grad_N is required for NReg")
                nxny = n_y @ n_x                                  # (K,)
                part1 = (k**2) * nxny[:, None] * GN
                # I = ∫ ∇_y G dS per element, ∇_y G = -dG/dr r̂
                I = -np.einsum("kq,kqi->ki", dGr * w, r_hat)       # (K,3)
                gradN_I = np.einsum("kji,ki->kj", grad_N, I)
                nx_gradN = grad_N @ n_x                            # (K,3)
                ny_I = np.einsum("ki,ki->k", n_y, I)
                part2 = -nxny[:, None] * gradN_I + nx_gradN * ny_I[:, None]
                out[op] = part1 + part2
            else:
                raise ValueError(f"Unsupported operator: {op}")
        return out

    def near_block(self,
                   ops: tuple[str, ...],
                   x: np.ndarray,
                   n_x: np.ndarray,
                   y: np.ndarray,
                   w: np.ndarray,
                   N: np.ndarray,
                   v0: np.ndarray,
                   e1: np.ndarray,
                   e2: np.ndarray,
                   n_y: np.ndarray,
                   grad_N: np.ndarray,
                   in_plane: np.ndarray | bool = False
                   ) -> dict[str, np.ndarray]:
        """
        Operators S, D, Kp, NReg on K elements close to (or containing) x.

        The singular part of G is integrated exactly (``analytic.py``), the
        smooth remainder with the standard rule ``y, w, N``.

        Args:
            in_plane (bool | np.ndarray): True for the element that contains
                x in its interior, shape (K,).
            Others: see :meth:`fused_block`.

        Returns:
            dict[str, np.ndarray]: Operator -> local rows, shape (K, 3).
        """
        out = self.fused_block(ops, x, n_x, y, w, N, n_y, grad_N,
                               remainder=True)
        S, D, Kp, I = singular_part(x, n_x, v0, e1, e2, n_y, grad_N, self.k,
                                    in_plane)
        nxny = n_y @ n_x
        NReg = (self.k**2 * nxny[:, None] * S
                - nxny[:, None] * np.einsum("kji,ki->kj", grad_N, I)
                + (grad_N @ n_x) * np.einsum("ki,ki->k", n_y, I)[:, None])
        part = {"S": S, "D": D, "Kp": Kp, "NReg": NReg}
        return {op: out[op] + part[op] for op in ops}
