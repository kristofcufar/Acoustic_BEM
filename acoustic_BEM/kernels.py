"""Green's function of the Helmholtz equation in 3D and its derivatives."""
import numpy as np

def r_vec(x: np.ndarray, 
          y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vector from y to x, its length and its direction.

    Parameters
    ----------
    x : ndarray, shape (..., 3)
        Field points.
    y : ndarray, shape (..., 3)
        Source points.

    Returns
    -------
    r_vec : ndarray, shape (..., 3)
        Vectors x - y.
    r_norm : ndarray, shape (...)
        Lengths of the vectors. Zero is replaced by 1e-16.
    r_hat : ndarray, shape (..., 3)
        Unit vectors from y to x.
    """
    r_vec_ = x - y
    r_norm = np.linalg.norm(r_vec_, axis=-1)
    r_norm = np.where(r_norm == 0, 1e-16, r_norm)  # Avoid division by zero
    r_hat = r_vec_ / r_norm[..., np.newaxis]
    return r_vec_, r_norm, r_hat

def G(r_norm: np.ndarray, 
      k: float) -> np.ndarray:
    """Green's function G(r) = exp(ikr) / (4πr).

    Parameters
    ----------
    r_norm : ndarray, shape (...)
        Distance between source and field points.
    k : float
        Wavenumber.

    Returns
    -------
    ndarray, shape (...)
        Values of G.
    """
    return np.exp(1j * k * r_norm) / (4 * np.pi * r_norm)

def dG_dr(r_norm: np.ndarray, 
          G: np.ndarray,
          k: float) -> np.ndarray:
    """Derivative of the Green's function in r: dG/dr = (ik - 1/r) G.

    Parameters
    ----------
    r_norm : ndarray, shape (...)
        Distance between source and field points.
    G : ndarray, shape (...)
        Green's function at ``r_norm``.
    k : float
        Wavenumber.

    Returns
    -------
    ndarray, shape (...)
        Values of dG/dr.
    """
    return G * (1j * k - 1 / r_norm)

def dG_dn_y(r_hat: np.ndarray,
            dG_dr: np.ndarray,
            n_y: np.ndarray) -> np.ndarray:
    """Normal derivative at the source point: ∂G/∂n_y = -dG/dr (r_hat·n_y).

    Parameters
    ----------
    r_hat : ndarray, shape (..., 3)
        Unit vectors from y to x.
    dG_dr : ndarray, shape (...)
        Derivative of the Green's function in r.
    n_y : ndarray, shape (..., 3)
        Unit normals at y.

    Returns
    -------
    ndarray, shape (...)
        Values of ∂G/∂n_y.
    """
    return -dG_dr * np.einsum('...i,...i->...', r_hat, n_y)
