import numpy as np
from acoustic_BEM.kernels import (r_vec, G, dG_dr, 
                                  dG_dn_y, dG_dn_x, 
                                  d2G_dn_x_dn_y,)
from acoustic_BEM.quadrature import (map_to_physical_triangle_batch,
                               shape_functions_P1,
                               polar_triangle_quad,
                               gauss_legendre_1d)

from acoustic_BEM.mesh import Mesh
from acoustic_BEM.analytic import green_remainder, singular_part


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
    det = np.where(np.abs(det) < 1e-14, 1e-14, det)
    g1 = (G22 / det)[:, None] * e1 - (G12 / det)[:, None] * e2
    g2 = -(G12 / det)[:, None] * e1 + (G11 / det)[:, None] * e2
    dN_ref = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    return (dN_ref[None, :, 0, None] * g1[:, None, :]
            + dN_ref[None, :, 1, None] * g2[:, None, :])


class ElementIntegratorCollocation:
    """
    Element-wise integrator for acoustic boundary element method.
    
    Provides efficient vectorized integration methods for single layer, double 
    layer, adjoint double layer, and hypersingular boundary integrals.
    """
    
    def __init__(self, 
                 k: float):
        """
        Initialize the element integrator.

        Args:
            k: Wavenumber for Helmholtz kernel.
        """
        self.k = k
        self._dtype = np.complex128

    def single_layer(self, 
                     x: np.ndarray, 
                     y_phys: np.ndarray, 
                     w_phys: np.ndarray, 
                     N: np.ndarray) -> np.ndarray:
        """
        Compute single layer potential integral:
        ∫_T G(x,y) N_j(y) dS_y

        Args:
            x: Observation point, shape (3,).
            y_phys: Physical quadrature points on the source triangle, shape 
                (Q, 3).
            w_phys: Quadrature weights on the source triangle, shape (Q,).
            N: Shape function values at quadrature points, shape (Q, 3).

        Returns:
            Local vector for the triangle, shape (3,).
        """
        r = r_vec(x[None, None, :], y_phys)[1]
        Gv = G(r, self.k)
        acc =  np.sum((w_phys[:, :, None] * Gv[:, :, None]) * N[None, :, :], 
                      axis=1)
            
        return acc

    def double_layer(self, 
                     x: np.ndarray, 
                     y_phys: np.ndarray, 
                     w_phys: np.ndarray, 
                     N: np.ndarray, 
                     n_y: np.ndarray) -> np.ndarray:
        """
        Compute double layer potential integral:
        ∫_T ∂G(x,y)/∂n_y N_j(y) dS_y

        Args:
            x: Observation point, shape (3,).
            y_phys: Physical quadrature points on the source triangle, shape 
                (Q, 3).
            w_phys: Quadrature weights on the source triangle, shape (Q,).
            N: Shape function values at quadrature points, shape (Q, 3).
            n_y: Normal vector at source triangle, shape (3,).

        Returns:
            Local vector for the triangle, shape (3,).
        """

        r, rhat = r_vec(x[None, None, :], y_phys)[1:]
        Gv = G(r, self.k)
        dGr = dG_dr(r, Gv, self.k)
        dGdnY = dG_dn_y(rhat, dGr, n_y[:, None, :])
        acc =  np.sum((w_phys[:, :, None] * dGdnY[:, :, None]) * N[None, :, :], 
                      axis=1)
            
        return acc

    def adjoint_double_layer(self, 
                             x: np.ndarray, 
                             x_normal: np.ndarray, 
                             y_phys: np.ndarray, 
                             w_phys: np.ndarray, 
                             N: np.ndarray) -> np.ndarray:
        """
        Compute adjoint double layer potential integral:
        ∫_T ∂G(x,y)/∂n_x N_j(y) dS_y

        Args:
            x: Observation point, shape (3,).
            x_normal: Normal vector at observation point, shape (3,).
            y_phys: Physical quadrature points on the source triangle, shape
                (Q, 3).
            w_phys: Quadrature weights on the source triangle, shape (Q,).
            N: Shape function values at quadrature points, shape (Q, 3).

        Returns:
            Local vector for the triangle, shape (3,).
        """
        r, rhat = r_vec(x[None, None, :], y_phys)[1:]
        Gv = G(r, self.k)
        dGr = dG_dr(r, Gv, self.k)
        nx = np.broadcast_to(x_normal[None, None, :], y_phys.shape)
        dGdnX = dG_dn_x(rhat, dGr, nx)
        acc =  np.sum((w_phys[:, :, None] * dGdnX[:, :, None]) * N[None, :, :], 
                      axis=1)
            
        return acc

    def hypersingular_layer(self, 
                            x: np.ndarray, 
                            x_normal: np.ndarray, 
                            y_phys: np.ndarray, 
                            w_phys: np.ndarray, 
                            N: np.ndarray, 
                            n_y: np.ndarray) -> np.ndarray:
        """
        Compute adjoint double layer potential integral:
        ∫_T ∂²G(x,y)/(∂n_x∂n_y) N_j(y) dS_y
        Args:
            x: Observation point, shape (3,).
            x_normal: Normal vector at observation point, shape (3,).
            y_phys: Physical quadrature points on the source triangle, shape
                (Q, 3).
            w_phys: Quadrature weights on the source triangle, shape (Q,).
            N: Shape function values at quadrature points, shape (Q, 3).
            n_y: Normal vector at source triangle, shape (3,).

        Returns:
            Local vector for the triangle, shape (3,).
        """

        r, rhat = r_vec(x[None, None, :], y_phys)[1:]
        Gv = G(r, self.k)
        d2 = d2G_dn_x_dn_y(r_hat=rhat, 
                           r=r, 
                           n_x=np.broadcast_to(x_normal[None, None, :], 
                                               y_phys.shape),
                           n_y=n_y[:, None, :], G_vals=Gv, k=self.k)
        acc = np.sum((w_phys[:, :, None] * d2[:, :, None]) * N[None, :, :], 
                      axis=1)
            
        return acc
    
    def hypersingular_layer_reg(self,
                                x: np.ndarray,
                                x_normal: np.ndarray,
                                y_v0: np.ndarray,
                                y_e1: np.ndarray,
                                y_e2: np.ndarray,
                                y_normals: np.ndarray,
                                xi_eta: np.ndarray,
                                w: np.ndarray,) -> np.ndarray:
        """
        Compute hypersingular integrals (regularised).
        
        Uses the identity:
        ∫_T ∂²G/(∂n_x∂n_y) N_j dS = 
            k² ∫_T (n_x·n_y) G N_j dS + ∫_T ∇_y G · ∇_Γ N_j dS

        Args:
            x: Observation point, shape (3,).
            x_normal: Normal vector at observation point, shape (3,).
            y_v0: First vertices of source triangles, shape (K, 3).
            y_e1: First edge vectors of source triangles, shape (K, 3).
            y_e2: Second edge vectors of source triangles, shape (K, 3).
            y_normals: Normal vectors of source triangles, shape (K, 3).
            xi_eta: Quadrature points in reference triangle, shape (Q, 2).
            w: Quadrature weights, shape (Q,).

        Returns:
            Local vectors for each triangle, shape (K, 3).
        """
        K = len(y_v0)
        y_phys, a2 = map_to_physical_triangle_batch(xi_eta, y_v0, y_e1, y_e2)
        w_phys = w[None, :] * a2[:, None]
        N_vals = shape_functions_P1(xi_eta)
        
        nx_dot_ny = np.einsum("i,ki->k", x_normal, y_normals)
        r_norm, r_hat = r_vec(x[None, None, :], y_phys)[1:]
        G_vals = G(r_norm, self.k)
        
        dG_dr_vals = dG_dr(r_norm, G_vals, self.k)
        grad_y_G = -dG_dr_vals[:, :, None] * r_hat

        part1 = np.einsum("kq,k,qj,kq->kj", 
                          G_vals, nx_dot_ny, N_vals, w_phys) * (self.k**2)
        
        dN_ref = np.array([[-1.0, -1.0],
                          [ 1.0,  0.0],
                          [ 0.0,  1.0]], dtype=np.float64)
        
        G11 = np.einsum("ki,ki->k", y_e1, y_e1)
        G12 = np.einsum("ki,ki->k", y_e1, y_e2)
        G22 = np.einsum("ki,ki->k", y_e2, y_e2)
        
        det_G = G11 * G22 - G12 * G12
        det_G = np.where(np.abs(det_G) < 1e-14, 1e-14, det_G)
        
        Ginv = np.zeros((K, 2, 2))
        Ginv[:, 0, 0] = G22 / det_G
        Ginv[:, 0, 1] = -G12 / det_G
        Ginv[:, 1, 0] = -G12 / det_G
        Ginv[:, 1, 1] = G11 / det_G
        
        g1 = Ginv[:, 0, 0, None] * y_e1 + Ginv[:, 0, 1, None] * y_e2
        g2 = Ginv[:, 1, 0, None] * y_e1 + Ginv[:, 1, 1, None] * y_e2 
        g = np.stack([g1, g2], axis=1)
        
        grad_N = np.einsum("kao,ja->kjo", g, dN_ref)
        
        # Maue term: -(n_x × ∇_y G)·(n_y × ∇_Γ N_j)
        #   = -(n_x·n_y)(∇_y G·∇_Γ N_j) + (n_x·∇_Γ N_j)(n_y·∇_y G)
        gradG_dot_gradN = np.einsum("kqo,kjo->kjq", grad_y_G, grad_N)
        nx_dot_gradN = np.einsum("o,kjo->kj", x_normal, grad_N)
        ny_dot_gradG = np.einsum("kqo,ko->kq", grad_y_G, y_normals)
        integrand = (-nx_dot_ny[:, None, None] * gradG_dot_gradN
                     + nx_dot_gradN[:, :, None] * ny_dot_gradG[:, None, :])
        part2 = np.einsum("kjq,kq->kj", integrand, w_phys)

        return part1 + part2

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

        out = np.zeros((K, 3), dtype=self._dtype)
        for e_ in range(3):
            out[:, e_] += np.sum(f[:, e_, :] * (1.0 - s[:, e_, :]), axis=1)
            out[:, (e_ + 1) % 3] += np.sum(f[:, e_, :] * s[:, e_, :], axis=1)
        return out

    def own_element(self,
                    operator: str,
                    x: np.ndarray,
                    v0: np.ndarray,
                    e1: np.ndarray,
                    e2: np.ndarray,
                    n_theta: int = 12,
                    n_r: int = 12) -> np.ndarray:
        """
        Integrals over the flat element that contains the collocation point x
        in its interior (discontinuous elements).

        On a flat element r̂·n = 0, so D and K' vanish identically. S is
        weakly singular and is integrated with polar quadrature around x.
        For NReg (n_x = n_y), the Maue term reduces to
            -∇_Γ N_j · PV ∫_T ∇_y G dS,
        where ∇_y G = dG/dr ê. The 1/ρ² part -ê/(4πρ²) is integrated
        analytically along each ray, PV ∫ = -(1/4π) ∫_θ ê(θ) ln R(θ) dθ,
        and the bounded remainder is integrated numerically.

        Args:
            operator (str): One of "S", "D", "Kp", "NReg".
            x (np.ndarray): Collocation point inside the element, shape (3,).
            v0, e1, e2 (np.ndarray): Element vertex and edges, shape (3,).
            n_theta, n_r (int): Polar quadrature orders.

        Returns:
            np.ndarray: Local row for the 3 element shape functions, shape
                (1, 3).
        """
        return self.own_element_ops((operator,), x, v0, e1, e2,
                                    n_theta=n_theta, n_r=n_r)[operator]

    def own_element_ops(self,
                        ops: tuple[str, ...],
                        x: np.ndarray,
                        v0: np.ndarray,
                        e1: np.ndarray,
                        e2: np.ndarray,
                        n_theta: int = 12,
                        n_r: int = 12) -> dict[str, np.ndarray]:
        """
        Several operators of :meth:`own_element` from one polar rule.

        Returns:
            dict[str, np.ndarray]: Operator -> local row, shape (1, 3).
        """
        out = {}
        for op in ops:
            if op in {"D", "Kp"}:
                out[op] = np.zeros((1, 3), dtype=self._dtype)
            elif op not in {"S", "NReg"}:
                raise ValueError(f"own_element does not support {op}")
        need = [op for op in ops if op in {"S", "NReg"}]
        if not need:
            return out

        q = polar_triangle_quad(x, v0, e1, e2, n_theta=n_theta, n_r=n_r)
        rho, w = q["rho"], q["w"]
        N_vals = shape_functions_P1(q["xi_eta"])
        k = self.k
        Gv = np.exp(1j * k * rho) / (4.0 * np.pi * rho)
        GN = np.einsum("q,qj,q->j", Gv, N_vals, w)

        if "S" in need:
            out["S"] = GN[None, :]
        if "NReg" in need:
            part1 = k**2 * GN
            reg = ((1j * k * rho - 1.0) * np.exp(1j * k * rho) + 1.0)                 / (4.0 * np.pi * rho**2)
            V = np.einsum("q,qi->i", reg * w, q["e_hat"])
            V -= np.einsum("t,ti->i", q["theta_w"] * np.log(q["theta_R"]),
                           q["theta_e"]) / (4.0 * np.pi)
            grad_N = p1_gradients(v0[None], e1[None], e2[None])[0]
            part2 = -grad_N @ V
            out["NReg"] = (part1 + part2)[None, :]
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

        r, G and dG/dr are computed once and shared. The quadrature is
        identical to the single-operator methods (single_layer,
        double_layer, adjoint_double_layer, hypersingular_layer,
        hypersingular_layer_reg), so the results agree to round-off.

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
        Gv = np.exp(1j * k * r) / (4.0 * np.pi * r)
        dGr = Gv * (1j * k - 1.0 / r)
        if remainder:
            Gv, dGr = green_remainder(r, k)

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
                r_s = np.where(r == 0, np.finfo(float).eps, r)
                d2Gr = ((-k**2) - (2j * k) / r_s + 2.0 / r_s**2) * Gv
                nxny = (n_y @ n_x)[:, None]
                f = (-d2Gr * rn_x * rn_y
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
