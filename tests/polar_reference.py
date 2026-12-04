"""Independent reference for the integrals over the element that contains x.

Polar quadrature with an analytic principal value (S and NReg).
"""
import numpy as np

from acoustic_BEM.integrators import p1_gradients
from acoustic_BEM.quadrature import gauss_legendre_1d, shape_functions_P1


def polar_triangle_quad(x: np.ndarray,
                        v0: np.ndarray,
                        e1: np.ndarray,
                        e2: np.ndarray,
                        n_theta: int = 12,
                        n_r: int = 12) -> dict:
    """Polar quadrature on a flat triangle around an interior point x.

    The triangle is split into three sub-triangles (x, v_a, v_b), one per edge.
    Each is parametrised by the angle θ (measured from the foot of the
    perpendicular from x to the edge) and the radius ρ from 0 to R(θ) = h / cos
    θ. The area element ρ dρ dθ removes a 1/r singularity at x. The angular
    data are returned as well, so that the Cauchy principal value of 1/r²
    kernels can be evaluated analytically along each ray.

    Parameters
    ----------
    x : ndarray, shape (3,)
        Point inside the triangle (on its plane).
    v0, e1, e2 : ndarray, shape (3,)
        First vertex and edge vectors of the triangle.
    n_theta : int, default 12
        Gauss points in θ per sub-triangle.
    n_r : int, default 12
        Gauss points in ρ per ray.

    Returns
    -------
    dict of str to ndarray
        Quadrature data::

            "y"       (Q, 3)  physical quadrature points
            "w"       (Q,)    weights including the Jacobian ρ
            "rho"     (Q,)    distance between x and y
            "e_hat"   (Q, 3)  unit vector from x to y
            "xi_eta"  (Q, 2)  reference coordinates of y
            "theta_e" (T, 3)  ray directions ê(θ) for the angular rule
            "theta_R" (T,)    ray lengths R(θ)
            "theta_w" (T,)    angular weights (sum 2π)
    """
    verts = np.array([v0, v0 + e1, v0 + e2])
    t_nodes, t_w = gauss_legendre_1d(n_theta)
    r_nodes, r_w = gauss_legendre_1d(n_r)

    ys, ws, rhos, es = [], [], [], []
    th_e, th_R, th_w = [], [], []
    for a in range(3):
        va, vb = verts[a], verts[(a + 1) % 3]
        d = vb - va
        L = np.linalg.norm(d)
        t = d / L
        p = va + np.dot(x - va, t) * t
        h = np.linalg.norm(p - x)
        if h < 1e-14 * L:
            continue  # x lies on this edge: sub-triangle has zero area
        u = (p - x) / h
        alpha_a = np.arctan2(np.dot(va - p, t), h)
        alpha_b = np.arctan2(np.dot(vb - p, t), h)
        span = alpha_b - alpha_a
        theta = alpha_a + span * t_nodes
        wt = abs(span) * t_w
        e_theta = (np.cos(theta)[:, None] * u[None, :]
                   + np.sin(theta)[:, None] * t[None, :])
        R = h / np.cos(theta)

        rho = R[:, None] * r_nodes[None, :]
        w = (wt * R)[:, None] * r_w[None, :] * rho
        y = x[None, None, :] + rho[:, :, None] * e_theta[:, None, :]

        ys.append(y.reshape(-1, 3))
        ws.append(w.ravel())
        rhos.append(rho.ravel())
        es.append(np.repeat(e_theta, n_r, axis=0))
        th_e.append(e_theta)
        th_R.append(R)
        th_w.append(wt)

    y = np.concatenate(ys)
    # reference coordinates of y in (v0, e1, e2)
    g11, g12, g22 = np.dot(e1, e1), np.dot(e1, e2), np.dot(e2, e2)
    det = g11 * g22 - g12 * g12
    b = y - v0
    r1, r2 = b @ e1, b @ e2
    xi_eta = np.stack([(g22 * r1 - g12 * r2) / det,
                       (-g12 * r1 + g11 * r2) / det], axis=1)

    return {"y": y,
            "w": np.concatenate(ws),
            "rho": np.concatenate(rhos),
            "e_hat": np.concatenate(es),
            "xi_eta": xi_eta,
            "theta_e": np.concatenate(th_e),
            "theta_R": np.concatenate(th_R),
            "theta_w": np.concatenate(th_w)}


def own_element_reference(k, x, v0, e1, e2, n_theta=12, n_r=12):
    """S and NReg (n_x = n_y) on the flat element that contains x.

    The gradient term reduces to -∇_Γ N_j · PV ∫_T ∇_y G dS, with ∇_y G = dG/dr ê.
    The 1/ρ² part is integrated analytically along each ray,
    PV ∫ = -(1/4π) ∫_θ ê(θ) ln R(θ) dθ, the bounded remainder numerically.

    Parameters
    ----------
    k : float
        Wavenumber.
    x, v0, e1, e2, n_theta, n_r
        See ``polar_triangle_quad``.

    Returns
    -------
    dict of str to ndarray, shape (1, 3)
        Element contributions of each operator.
    """
    q = polar_triangle_quad(x, v0, e1, e2, n_theta=n_theta, n_r=n_r)
    rho, w = q["rho"], q["w"]
    ekr = np.exp(1j * k * rho)
    GN = (ekr / (4.0 * np.pi * rho) * w) @ shape_functions_P1(q["xi_eta"])
    reg = ((1j * k * rho - 1.0) * ekr + 1.0) / (4.0 * np.pi * rho**2)
    V = (reg * w) @ q["e_hat"]
    V -= ((q["theta_w"] * np.log(q["theta_R"])) @ q["theta_e"]) / (4.0 * np.pi)
    grad_N = p1_gradients(v0[None], e1[None], e2[None])[0]
    return {"S": GN[None, :], "NReg": (k**2 * GN - grad_N @ V)[None, :]}
