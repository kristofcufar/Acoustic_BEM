import numpy as np
from tqdm.auto import tqdm

from acoustic_BEM.analytic import green_remainder, singular_part
from acoustic_BEM.kernels import G, dG_dn_y, dG_dr, r_vec
from acoustic_BEM.matrix_assembly import (ContinuousAssembler,
                                          DiscontinuousAssembler)
from acoustic_BEM.quadrature import (map_to_physical_triangle_batch,
                                     shape_functions_P1,
                                     standard_triangle_quad)


class BEMSolver:
    """
    Boundary Element Method solver for acoustic problems.

    Handles matrix assembly, application of boundary conditions, and
    solution of the linear system for both continuous and discontinuous
    element formulations.

    Attributes:
        assembler (ContinuousAssembler | DiscontinuousAssembler): Assembler
            object for building matrices.
        interior_collocation (bool): True if the collocation points lie
            inside the elements.
    """

    def __init__(self, assembler: ContinuousAssembler | DiscontinuousAssembler):
        """Initialize the solver.

        Args:
            assembler (ContinuousAssembler | DiscontinuousAssembler):
                Collocation assembler for either continuous or discontinuous
                elements.
        """
        self.assembler = assembler
        self.element_mesh = assembler.element_mesh
        self.mesh = assembler.mesh

        # Collocation points inside flat elements (not at the DOF nodes)
        self.interior_collocation = assembler.kind != "c"

    def assemble_matrices(self,
                          ops: tuple[str, ...] = ("S","D","Kp","N", "NReg"),
                          verbose: bool = True,
                          ) -> dict[str, np.ndarray]:
        """
        Assemble selected operator matrices.

        Args:
            ops (tuple[str, ...]): Any subset of {"S","D","Kp","N", "NReg"}.
            verbose (bool): Show progress bars if True.

        Returns:
            dict[str, np.ndarray]: Assembled matrices.
        """
        # One fused pass over all operators (shared kernel evaluations).
        return self.assembler.assemble_many(tuple(ops), verbose=verbose)

    def solve_direct(self,
                     matrices: dict[str, np.ndarray] | None = None,
                     jump_coeff: np.ndarray | None = None,
                     verbose: bool = True) -> np.ndarray:
        """
        Solve equation:

            (D - C) φ = S q

        for the unknown boundary quantity. For exterior problems:

        - bc_type="Dirichlet": given φ on Γ, solve for q = ∂φ/∂n on Γ
        - bc_type="Neumann": given q = ∂φ/∂n on Γ, solve for φ on Γ

        Args:
            matrices (dict[str, np.ndarray] | None): Pre-assembled operator
                matrices {"S","D"}. If None, assembles them.
            jump_coeff (np.ndarray | None): Jump coefficients at collocation
                points. None uses the mesh's jump_coefficients at nodes and
                0.5 at interior points.
            verbose (bool): Show progress information.

        Returns:
            np.ndarray: Solution vector for the unknown boundary quantity
                at DOF nodes.
        """
        if matrices is None:
            matrices = self.assemble_matrices(ops=("S","D"), verbose=verbose)

        C = self._build_jump_matrix(jump_coeff)
        return self._solve(matrices["D"] - C, matrices["S"])

    def solve_burton_miller(self,
                            matrices: dict[str, np.ndarray] | None = None,
                            jump_coeff: np.ndarray | None = None,
                            alpha: complex | str = "regularized",
                            verbose: bool = True,
                            hbie_jump: float | np.ndarray = 0.5,
                            ) -> np.ndarray:
        """
        Solve the BIE via the Burton–Miller combined formulation.

        This method forms a linear combination of the standard boundary equation
        and its normal-derivative equation to remove spurious resonances.

        The combined equation is taken (for exterior problems) in the form:
            (D - C) φ + α N φ = S q + α (C_h + K') q,
            [(D - C) + α N] φ = [S + α (C_h + K')] q

        where C is the double-layer (CBIE) jump term and C_h the jump term of
        the hypersingular equation (HBIE). On smooth surfaces both are 0.5.
        For continuous elements collocated at mesh vertices, C follows the
        solid angle of the faceted mesh, while K' is evaluated with the facet
        normal on the elements adjacent to x (zero contribution), which is
        consistent with C_h = 0.5.

        The default coupling is α = ik/(k² + μ) (see ``regularized_alpha``);
        open meshes need an explicit α, e.g. i/k.
            S  : single layer (G)
            D  : double layer (∂G/∂n_y)
            K' : adjoint double layer (∂G/∂n_x)
            N  : hypersingular (∂²G/∂n_x∂n_y)

        Given boundary data, the method solves for the complementary unknown:
        - bc_type="Neumann": given q = ∂φ/∂n, solve for φ on Γ
        - bc_type="Dirichlet": given φ on Γ, solve for q = ∂φ/∂n on Γ

        Args:
            matrices (dict[str, np.ndarray] | None): Pre-assembled operator
                matrices {"S","D","Kp","NReg"}. If None, assembles them.
            jump_coeff (np.ndarray | None): Jump coefficients at collocation
                points. None uses the mesh's jump_coefficients at nodes and
                0.5 at interior points.
            alpha (complex | str): Coupling parameter α, or "regularized"
                (default; closed meshes only).
            verbose (bool): Show progress information.
            hbie_jump (float | np.ndarray): Jump term C_h of the HBIE.
                Defaults to 0.5.

        Returns:
            np.ndarray: Solution vector (φ for Neumann input,
                or q for Dirichlet input).
        """
        if isinstance(alpha, str):
            if alpha != "regularized":
                raise ValueError(f"alpha must be a number or 'regularized', "
                                 f"got {alpha!r}")
            alpha = self.regularized_alpha()

        if matrices is None:
            matrices = self.assemble_matrices(ops=("S","D","Kp","NReg"),
                                             verbose=verbose)

        C = self._build_jump_matrix(jump_coeff)
        Ch = self._free_term(hbie_jump)
        return self._solve(matrices["D"] - C + alpha * matrices["NReg"],
                           matrices["S"] + alpha * (Ch + matrices["Kp"]))

    def _solve(self, A_phi: np.ndarray, A_q: np.ndarray) -> np.ndarray:
        """
        Solve A_phi φ = A_q q for the quantity that is not prescribed on the
        mesh. Stores both as ``potential_BC`` (φ) and ``velocity_BC`` (q).
        """
        to_dofs = self.element_mesh.map_bc_from_geometric
        if self.mesh.Dirichlet_BC is not None:
            phi = to_dofs(self.mesh.Dirichlet_BC)
            solution = q = np.linalg.solve(A_q, A_phi @ phi)
        elif self.mesh.Neumann_BC is not None:
            q = to_dofs(self.mesh.Neumann_BC)
            solution = phi = np.linalg.solve(A_phi, A_q @ q)
        else:
            raise ValueError("No boundary condition values provided.")
        self.potential_BC = phi
        self.velocity_BC = q
        return solution

    def regularized_alpha(self) -> complex:
        """
        Burton-Miller coupling α = ik / (k² + μ) (Langrenne et al., 2015).

        α = i/k grows without bound as k -> 0, and the error of the
        hypersingular equation then dominates. Here α -> 0 instead (direct
        CBIE), and α -> i/k at high k. μ = (π/a)² with a the radius of the
        sphere of equal volume: π/a is a lower bound for the first
        fictitious wavenumber of any body (Faber-Krahn inequality), so α is
        at least half of i/k where fictitious resonances can occur.

        Returns:
            complex: Coupling parameter for the current wavenumber.

        Raises:
            ValueError: The mesh is not closed or not consistently oriented.
        """
        m = self.mesh
        area_vec = 0.5 * np.cross(m.e1, m.e2)
        area = np.linalg.norm(area_vec, axis=1).sum()
        volume = abs(np.einsum("ei,ei->", m.v0 - m.v0.mean(axis=0),
                               area_vec)) / 3.0
        if (np.linalg.norm(area_vec.sum(axis=0)) > 1e-6 * area
                or volume < 1e-9 * area**1.5):
            raise ValueError("alpha='regularized' needs a closed mesh with "
                             "consistently oriented triangles; pass a number "
                             "instead")
        mu = np.pi**2 * (4.0 * np.pi / (3.0 * volume)) ** (2.0 / 3.0)
        return 1j * m.k / (m.k**2 + mu)

    def evaluate_field(self,
                       field_points: np.ndarray,
                       phi: np.ndarray | None = None,
                       q: np.ndarray | None = None,
                       quad_order: int = 3,
                       verbose: bool = True,
                       batch_size: int = 2000,
                       near_threshold: float = 2.0) -> np.ndarray:
        """
        Evaluate the potential at domain points using boundary solution.

        For discontinuous elements, the solution at DOFs is automatically
        interpolated within each element using P1 shape functions.

        Field points are processed in batches of ``batch_size`` to bound peak
        memory to approximately ``batch_size * num_elements * num_quad * 80``
        bytes.  The default of 2000 keeps peak usage below ~1.2 GB for the
        typical mesh size.

        Args:
            field_points (np.ndarray): Array of M points, shape (M,3).
            phi (np.ndarray | None): Boundary potential at DOF nodes,
                shape (num_dofs,), or None.
            q (np.ndarray | None): Boundary normal derivative at DOF nodes,
                shape (num_dofs,), or None.
            quad_order (int, optional): Triangle quadrature order.
                Defaults to 3.
            verbose (bool): Show progress bar.
            batch_size (int): Number of field points per batch. Reduce if
                memory is tight; increase for faster evaluation on machines
                with abundant RAM.
            near_threshold (float): Elements whose centroid is closer to the
                field point than ``near_threshold`` times the element size
                are integrated with closed-form singular integrals. Without
                them the field close to the surface is wrong. 0 disables it.

        Returns:
            np.ndarray: Complex potential at field points, shape (M,).
        """
        if phi is None:
            try:
                phi = self.potential_BC
            except AttributeError:
                raise ValueError("Boundary potential not found. Provide as "
                "Dirichlet BC or run solve_direct to compute from Neumann "
                "boundary conditions.")

        if q is None:
            try:
                q = self.velocity_BC
            except AttributeError:
                raise ValueError("Boundary normal derivative not found. "
                "Provide as Neumann BC or run solve_direct to compute from "
                "Dirichlet boundary conditions.")

        # Set up quadrature
        xi_eta, w = standard_triangle_quad(quad_order)
        Nq = shape_functions_P1(xi_eta)
        yq, a2 = map_to_physical_triangle_batch(xi_eta,
                                               self.mesh.v0,
                                               self.mesh.e1,
                                               self.mesh.e2)
        # w_phys: (E, Q)
        w_phys = (w[None, :, None] * a2[:, None, None])[:, :, 0]

        # Pre-compute weighted DOF values at quadrature points for all elements.
        # phi_wq[e, q] = (Nq @ phi_elem)[q] * w_phys[e, q]  (complex)
        # q_wq  [e, q] = (Nq @ q_elem)  [q] * w_phys[e, q]  (complex)
        phi_el = phi[self.element_mesh.element_to_dof]      # (E, 3)
        q_el   = q[self.element_mesh.element_to_dof]
        phi_wq = (phi_el @ Nq.T) * w_phys
        q_wq   = (q_el @ Nq.T) * w_phys

        # Normal vectors: (E, 1, 3) for broadcasting with (B, E, Q, 3)
        ny_b = self.mesh.n_hat[:, None, :]   # (E, 1, 3)
        centroids = self.mesh.centroids
        thr2 = (near_threshold * self.mesh.char_length) ** 2

        M = field_points.shape[0]
        u = np.zeros(M, dtype=complex)

        n_batches = (M + batch_size - 1) // batch_size
        for i in tqdm(range(n_batches),
                      desc="Evaluating field",
                      disable=not verbose):
            start = i * batch_size
            end   = min(start + batch_size, M)
            fp    = field_points[start:end]          # (B, 3)

            # Kernels: (B, E, Q) — vectorised over all elements at once
            r_norm, r_hat = r_vec(fp[:, None, None, :],
                                  yq[None, :, :, :])[1:]

            Gvals = G(r_norm, self.mesh.k)
            dGr   = dG_dr(r_norm, Gvals, self.mesh.k)
            dGdnY = dG_dn_y(r_hat, dGr, ny_b[None, :, :, :])

            # Near (point, element) pairs: left out here, added below
            d2 = (np.sum(fp**2, axis=1)[:, None] + np.sum(centroids**2, axis=1)
                  - 2.0 * fp @ centroids.T)                 # (B, E)
            pts, els = np.nonzero(d2 < thr2)
            Gvals[pts, els] = 0.0
            dGdnY[pts, els] = 0.0

            # Sum over all elements and quadrature points in one step
            u[start:end] = (  np.einsum('beq,eq->b', dGdnY, phi_wq)
                            - np.einsum('beq,eq->b', Gvals,  q_wq))
            for j in range(0, len(pts), 10000):
                p, e = pts[j:j + 10000], els[j:j + 10000]
                np.add.at(u, start + p,
                          self._near_field(fp[p], e, phi_el[e], q_el[e],
                                           yq[e], phi_wq[e], q_wq[e]))

        return u

    def _near_field(self, x: np.ndarray, elems: np.ndarray,
                    phi_el: np.ndarray, q_el: np.ndarray, y: np.ndarray,
                    phi_wq: np.ndarray, q_wq: np.ndarray) -> np.ndarray:
        """
        Field contribution of element ``elems[i]`` at point ``x[i]``, for
        points close to the element (see ``analytic.py``).

        Args:
            x (np.ndarray): Field points, shape (K, 3).
            elems (np.ndarray): Element indices, shape (K,).
            phi_el, q_el (np.ndarray): Nodal element values, shape (K, 3).
            y (np.ndarray): Standard-rule points, shape (K, Q, 3).
            phi_wq, q_wq (np.ndarray): Weighted values there, shape (K, Q).

        Returns:
            np.ndarray: Contributions, shape (K,).
        """
        m = self.mesh
        n_y = m.n_hat[elems]
        S, D, _, _ = singular_part(x, np.zeros(3), m.v0[elems], m.e1[elems],
                                   m.e2[elems], n_y,
                                   self.assembler._grad_N[elems], m.k)
        r, r_hat = r_vec(x[:, None, :], y)[1:]
        g, dg = green_remainder(r, m.k)
        return (np.sum(D * phi_el - S * q_el, axis=1)
                + np.sum(dG_dn_y(r_hat, dg, n_y[:, None, :]) * phi_wq
                         - g * q_wq, axis=1))

    def get_solution_at_geometric_nodes(self,
                                       solution_type: str = "potential"
                                       ) -> np.ndarray:
        """
        Get the solution mapped to geometric mesh nodes.

        For continuous elements, this is identity.
        For discontinuous elements, averages DOF values at shared vertices.

        Args:
            solution_type (str): Either "potential" or "velocity"

        Returns:
            np.ndarray: Solution at geometric nodes, shape (N,)
        """
        if solution_type == "potential":
            try:
                dof_solution = self.potential_BC
            except AttributeError:
                raise ValueError("No potential solution available")
        elif solution_type == "velocity":
            try:
                dof_solution = self.velocity_BC
            except AttributeError:
                raise ValueError("No velocity solution available")
        else:
            raise ValueError("solution_type must be 'potential' or 'velocity'")

        return self.element_mesh.map_dof_to_geometric(dof_solution)

    def _build_jump_matrix(self, jump_coeff: np.ndarray | None) -> np.ndarray:
        """
        Free-term matrix C of the CBIE. Default coefficients: 0.5 at interior
        collocation points, the solid-angle values of the mesh at its nodes.
        """
        if jump_coeff is None:
            jump_coeff = (0.5 if self.interior_collocation
                          else self.mesh.jump_coefficients)
        return self._free_term(jump_coeff)

    def _free_term(self, coeff: float | np.ndarray) -> np.ndarray:
        """
        Free-term matrix c(x_i) φ(x_i) at the collocation points.

        Continuous elements collocated at the DOF nodes: diag(c).
        Discontinuous elements and off-node collocation: diag(c) P, with P
        the interpolation of the DOF values to the interior collocation
        points (averaged per node for off-node collocation).

        Args:
            coeff (float | np.ndarray): Scalar or one value per collocation
                point.

        Returns:
            np.ndarray: Matrix of shape (num_collocation, num_dofs).
        """
        if self.interior_collocation:
            if not hasattr(self, "_P_interp"):
                self._P_interp = \
                    self.element_mesh.collocation_interpolation_matrix()
            P = self._P_interp
            c = np.broadcast_to(np.asarray(coeff, dtype=complex),
                                (P.shape[0],))
            return c[:, None] * P
        num_dofs = self.element_mesh.num_dofs
        c = np.asarray(coeff, dtype=complex)
        if c.ndim and c.shape[0] != num_dofs:
            raise ValueError(f"jump coefficient size {c.shape[0]} does not "
                             f"match num_dofs {num_dofs}")
        return np.diag(np.broadcast_to(c, (num_dofs,)))

    def __repr__(self) -> str:
        return (f"BEMSolver(kind='{self.assembler.kind}', "
                f"num_elements={self.mesh.num_elements}, "
                f"num_dofs={self.element_mesh.num_dofs})")
