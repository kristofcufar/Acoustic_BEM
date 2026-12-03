import threading

import numpy as np
from tqdm.notebook import tqdm

from acoustic_BEM.quadrature import (standard_triangle_quad, 
                               duffy_rule, 
                               telles_rule,
                               barycentric_projection,
                               shape_functions_P1,
                               map_to_physical_triangle_batch,
                               barycentric_projection_batch,
                               telles_rule_batch,
                               map_to_physical_batch_rules,
                               gauss_legendre_1d)

from acoustic_BEM.mesh import Mesh
from acoustic_BEM.elements import ContinuousP1Mesh, DiscontinuousP1Mesh
from acoustic_BEM.integrators import ElementIntegratorCollocation, p1_gradients

OPERATORS = ("S", "D", "Kp", "N", "NReg")


def _check_ops(ops) -> tuple[str, ...]:
    ops = tuple(dict.fromkeys(ops))
    bad = [op for op in ops if op not in OPERATORS]
    if bad:
        raise ValueError(f"Unknown operator(s) {bad}")
    return ops


def _set_k(assembler, k: float) -> None:
    """Change the wavenumber; all geometry and quadrature data are reused."""
    assembler.integrator.k = k
    assembler.mesh.k = k
    assembler.mesh.frequency = k * assembler.mesh.c0 / (2.0 * np.pi)


BACKENDS = ("auto", "numba", "numpy")


def _resolve_backend(backend: str) -> str:
    """
    "auto" -> "numba" if numba can be imported, else "numpy".

    Raises:
        ValueError: Unknown backend name.
        ImportError: backend="numba" but numba is not installed.
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend == "numpy":
        return "numpy"
    try:
        from acoustic_BEM import numba_backend  # noqa: F401
    except ImportError:
        if backend == "numba":
            raise ImportError("backend='numba' needs numba: "
                              "pip install acoustic-BEM[fast]") from None
        return "numpy"
    return "numba"


def _assemble_numba(assembler, ops, verbose, kind) -> dict[str, np.ndarray]:
    """
    Run the numba row kernel of ``kind`` ("dc" or "c") for ``assembler``.

    The packed arrays are built once and cached on the assembler (they do
    not depend on k). With ``verbose`` the kernel (compiled with
    ``nogil=True``) runs in a worker thread over all rows at once, and this
    thread polls the per-row ``done`` flags to drive tqdm. Splitting the
    rows into chunks instead would add a thread barrier per chunk
    (≈ 4 ms each on a hybrid P/E-core CPU).
    """
    import numba
    from acoustic_BEM import numba_backend as nb

    if kind == "dc":
        pack_fn, run = nb.pack_dc, nb.assemble_dc
        nrows, ncols = assembler.num_collocation, assembler.num_dofs
        desc = f"Assembling {'/'.join(ops)} (discontinuous, numba)"
    elif kind == "off_node":
        pack_fn, run = nb.pack_off_node, nb.assemble_off_node
        nrows = ncols = assembler.Nn
        desc = f"Assembling {'/'.join(ops)} (off-node, numba)"
    else:
        pack_fn, run = nb.pack_c, nb.assemble_c
        nrows = ncols = assembler.Nn
        desc = f"Assembling {'/'.join(ops)} (numba)"
    if assembler._pack is None:
        assembler._pack = pack_fn(assembler)
    out = np.zeros((len(ops), nrows, ncols), dtype=np.complex128)

    old_threads = numba.get_num_threads()
    if assembler.n_threads is not None:
        numba.set_num_threads(min(int(assembler.n_threads),
                                  numba.config.NUMBA_NUM_THREADS))
    try:
        if verbose:
            done = np.zeros(nrows, dtype=np.uint8)
            n_threads = numba.get_num_threads()
            err = []

            def work():
                # numba's thread count is thread-local: set it here too.
                numba.set_num_threads(n_threads)
                try:
                    run(assembler, ops, assembler._pack, 0, nrows, out,
                        done=done)
                except BaseException as exc:      # re-raised below
                    err.append(exc)

            worker = threading.Thread(target=work, daemon=True)
            with tqdm(total=nrows, desc=desc) as bar:
                worker.start()
                shown = 0
                while worker.is_alive():
                    worker.join(0.1)
                    n = int(np.count_nonzero(done))
                    bar.update(n - shown)
                    shown = n
                bar.update(nrows - shown if not err else 0)
            if err:
                raise err[0]
        else:
            run(assembler, ops, assembler._pack, 0, nrows, out)
    finally:
        numba.set_num_threads(old_threads)
    return {op: out[i] for i, op in enumerate(ops)}


class _CollocationCache:
    """
    Geometry + quadrature cache for Collocation. Useful for k-sweeping.
    Caches quadrature points mapped to physical elements for:
      - regular elements (all elements at once)
      - Telles rule (per node-element pair)
      - Duffy rule (per node-element pair)
    """
    def __init__(self, 
                 mesh: Mesh, 
                 quad_order: int):
        self.m = mesh
        self.quad_order = quad_order

        self.xi_eta_reg, self.w_reg = standard_triangle_quad(self.quad_order)

        self.N_reg = shape_functions_P1(self.xi_eta_reg) 

        xi = self.xi_eta_reg; w = self.w_reg
        yq, a2 = map_to_physical_triangle_batch(
            xi, self.m.v0, self.m.e1, self.m.e2
        )
        self._y_reg = yq
        self._w_reg_phys = (w[None, :] * a2[:, None])

        self._telles = {}
        self._duffy  = {}

    def get_regular(self, 
                    elem_idx: np.ndarray):

        return (self._y_reg[elem_idx], 
                self._w_reg_phys[elem_idx], 
                self.N_reg)

    def get_telles(self, 
                   node_idx: int, 
                   elem: int):
        key = (node_idx, elem)
        if key not in self._telles:
            x = self.m.mesh_nodes[node_idx]
            xi_star, eta_star = barycentric_projection(x, 
                                                       self.m.v0[elem], 
                                                       self.m.e1[elem], 
                                                       self.m.e2[elem])
            xi_eta, w = telles_rule(u_star=xi_star, v_star=eta_star, n_leg=10)
            yq, a2 = map_to_physical_triangle_batch(xi_eta,
                                                    self.m.v0[elem:elem+1],
                                                    self.m.e1[elem:elem+1],
                                                    self.m.e2[elem:elem+1])
            Nq = shape_functions_P1(xi_eta)
            self._telles[key] = (yq[0], w * a2[0], Nq)
        return self._telles[key]

    def get_duffy(self, node_idx: int, elem: int):
        key = (node_idx, elem)
        if key not in self._duffy:

            conn = self.m.mesh_elements[elem]
            loc = int(np.where(conn == node_idx)[0][0])
            xi_eta, w = duffy_rule(n_leg=10, sing_vert_int=loc)
            yq, a2 = map_to_physical_triangle_batch(xi_eta,
                                                    self.m.v0[elem:elem+1],
                                                    self.m.e1[elem:elem+1],
                                                    self.m.e2[elem:elem+1])
            Nq = shape_functions_P1(xi_eta)
            self._duffy[key] = (yq[0], w * a2[0], Nq)
        return self._duffy[key]


class ContinuousAssembler:
    """
    Collocation BEM assembler for continuous P1 elements.

    This class computes collocation matrices for:

    - Single-layer potential (``S``)
    - Double-layer potential (``D``)
    - Adjoint double-layer (``Kp``)
    - Hypersingular operator (``N``)
    - Regularized hypersingular operator (``NReg``)

    The assembler holds the mesh and integrator so that expensive data
    (geometry, connectivity, etc.) is reused across operators.
    
    This is your original CollocationAssembler, renamed for clarity.
    """

    def __init__(self,
                 mesh: ContinuousP1Mesh | Mesh,
                 integrator: ElementIntegratorCollocation,
                 quad_order: int = 3,
                 near_threshold: float = 2.0,
                 backend: str = "auto",
                 n_threads: int | None = None):
        """
        Initialize the continuous collocation assembler.

        Args:
            mesh (ContinuousP1Mesh | Mesh): Geometry and discretization data.
                Can accept either the new wrapper or legacy Mesh object.
            integrator (ElementIntegratorCollocation): Local integration engine.
            quad_order (int, optional): Order of standard triangle quadrature.
                Defaults to 3.
            near_threshold (float, optional): Distance factor for near-singular
                detection. Defaults to 2.0.
            backend (str, optional): "auto" (default), "numba" or "numpy".
                "auto" uses the compiled multi-core numba kernels when numba
                is installed (extra ``acoustic-BEM[fast]``) and the NumPy
                reference path otherwise.
            n_threads (int | None, optional): Number of threads for the
                numba backend. None (default) uses numba's setting (all
                cores).
        """
        # Handle both legacy Mesh and new ContinuousP1Mesh
        if isinstance(mesh, ContinuousP1Mesh):
            self.element_mesh = mesh
            self.mesh = mesh.mesh
        else:
            # Legacy support: wrap bare Mesh object
            self.element_mesh = ContinuousP1Mesh(mesh)
            self.mesh = mesh
            
        self.integrator = integrator
        self.quad_order = quad_order
        self.near_threshold = near_threshold

        self.Nn = self.mesh.num_nodes
        self.Ne = self.mesh.num_elements

        self.cache = _CollocationCache(self.mesh, quad_order)
        self._grad_N = p1_gradients(self.mesh.v0, self.mesh.e1, self.mesh.e2)
        self.backend = _resolve_backend(backend)
        self.n_threads = n_threads
        self._pack = None                # numba packed arrays (lazy)

        # Off-node collocation uses the discontinuous row assembly. The Maue
        # edge terms cancel between elements for a continuous field.
        self._off_node = None
        if self.element_mesh.off_node_mesh is not None:
            self._off_node = DiscontinuousAssembler(
                self.element_mesh.off_node_mesh, integrator,
                quad_order=quad_order, near_threshold=near_threshold,
                maue_edge_terms=False, backend="numpy")

    def set_k(self, k: float) -> None:
        """Set a new wavenumber (frequency sweeps). Geometry is reused."""
        _set_k(self, k)

    def set_frequency(self, frequency: float) -> None:
        """Set a new frequency in Hz (frequency sweeps)."""
        _set_k(self, 2.0 * np.pi * frequency / self.mesh.c0)

    def assemble(self, operator: str, verbose: bool = True) -> np.ndarray:
        """
        Assemble the collocation matrix for one boundary operator.

        Args:
            operator (str): One of ``{"S", "D", "Kp", "N", "NReg"}``.
            verbose (bool): Show progress bar if True.

        Returns:
            np.ndarray: Dense matrix of shape (num_nodes, num_nodes).
        """
        return self.assemble_many((operator,), verbose=verbose)[operator]

    def assemble_many(self,
                      ops: tuple[str, ...] = ("S", "D", "Kp", "NReg"),
                      verbose: bool = True) -> dict[str, np.ndarray]:
        """
        Assemble several operator matrices in one pass.

        Per collocation node, r, G and dG/dr are evaluated once for all
        requested operators. Near-singular (Telles) and singular (Duffy)
        rules are built for all affected elements of the row at once, and
        element contributions are scattered to the nodes with bincount.

        Args:
            ops (tuple[str, ...]): Subset of {"S", "D", "Kp", "N", "NReg"}.
            verbose (bool): Show progress bar if True.

        Returns:
            dict[str, np.ndarray]: Operator -> (num_nodes, num_nodes) matrix.
        """
        ops = _check_ops(ops)
        if self.backend == "numba":
            kind = "c" if self._off_node is None else "off_node"
            return _assemble_numba(self, ops, verbose, kind)
        if self._off_node is not None:
            return self._assemble_off_node(ops, verbose)
        m = self.mesh
        Nn, Ne = self.Nn, self.Ne
        A = {op: np.zeros((Nn, Nn), dtype=np.complex128) for op in ops}
        conn = m.mesh_elements
        conn_flat = conn.ravel()
        thr = self.near_threshold * m.char_length
        grad_N = self._grad_N
        y_reg = self.cache._y_reg
        w_reg = self.cache._w_reg_phys
        N_reg = self.cache.N_reg
        duffy_ref = [duffy_rule(n_leg=10, sing_vert_int=loc)
                     for loc in range(3)]
        duffy_xi = np.stack([d[0] for d in duffy_ref])     # (3, Q, 2)
        duffy_w = np.stack([d[1] for d in duffy_ref])      # (3, Q)
        # K' on elements through x: zero with the facet normal (r_hat.n = 0);
        # the averaged nodal normal would give a log-divergent integral.
        ops_sing = tuple(op for op in ops if op != "Kp")
        local = {op: np.zeros((Ne, 3), dtype=np.complex128) for op in ops}

        for node_idx in tqdm(range(Nn), desc=f"Assembling {'/'.join(ops)}",
                             disable=not verbose):
            x = m.mesh_nodes[node_idx]
            n_x = m.node_n_hat[node_idx]
            sing = m.node_in_el[node_idx]
            d = np.linalg.norm(m.centroids - x, axis=1)
            near_mask = d < thr
            near_mask[sing] = False
            reg_mask = ~near_mask
            reg_mask[sing] = False
            near = np.flatnonzero(near_mask)
            reg = np.flatnonzero(reg_mask)
            for op in ops:
                local[op][:] = 0.0

            if reg.size:
                res = self.integrator.fused_block(ops, x, n_x, y_reg[reg],
                                                  w_reg[reg], N_reg,
                                                  m.n_hat[reg], grad_N[reg])
                for op in ops:
                    local[op][reg] = res[op]

            if near.size:
                xs, es = barycentric_projection_batch(x, m.v0[near],
                                                      m.e1[near], m.e2[near])
                xi_eta, w = telles_rule_batch(xs, es, n_leg=10)
                y, wp, Nq = map_to_physical_batch_rules(
                    xi_eta, m.v0[near], m.e1[near], m.e2[near], w)
                res = self.integrator.fused_block(ops, x, n_x, y, wp, Nq,
                                                  m.n_hat[near], grad_N[near])
                for op in ops:
                    local[op][near] += res[op]

            if sing.size and ops_sing:
                locs = np.argmax(conn[sing] == node_idx, axis=1)
                y, wp, Nq = map_to_physical_batch_rules(
                    duffy_xi[locs], m.v0[sing], m.e1[sing], m.e2[sing],
                    duffy_w[locs])
                res = self.integrator.fused_block(ops_sing, x, n_x, y, wp, Nq,
                                                  m.n_hat[sing], grad_N[sing])
                for op in ops_sing:
                    local[op][sing] += res[op]

            for op in ops:
                vals = local[op].ravel()
                A[op][node_idx] = (np.bincount(conn_flat, vals.real, Nn)
                                   + 1j * np.bincount(conn_flat, vals.imag, Nn))
        return A

    def _assemble_off_node(self, ops, verbose) -> dict[str, np.ndarray]:
        """Off-node rows: mean over the interior points around each node."""
        Nn = self.Nn
        conn = self.mesh.mesh_elements.ravel()
        weight = 1.0 / np.bincount(conn, minlength=Nn)
        A = {op: np.zeros((Nn, Nn), dtype=np.complex128) for op in ops}
        for row, local in self._off_node.iter_rows(ops, verbose):
            node = conn[row]
            for op in ops:
                vals = local[op].ravel() * weight[node]
                A[op][node] += (np.bincount(conn, vals.real, Nn)
                                + 1j * np.bincount(conn, vals.imag, Nn))
        return A

    def call_integrator(self,
                        operator: str,
                        x: np.ndarray,
                        n_x: np.ndarray | None,
                        elem_idx: np.ndarray | None,
                        xi_eta: np.ndarray,
                        w: np.ndarray,
                        Nq: np.ndarray | None,
                        n_y: np.ndarray | None = None) -> np.ndarray:
        """
        Dispatch to the correct integrator method.
        Args:
            operator (str): Operator key (``S``, ``D``, ``Kp``, ``N`` or 
                "NReg").
            x (np.ndarray): Collocation point, shape (3,).
            n_x (np.ndarray): Outward normal at the collocation point, shape 
                (3,).
            elem_idx (np.ndarray): Indices of source elements.
            xi_eta (np.ndarray): Quadrature points, shape (K, Q, 3).
            w (np.ndarray): Quadrature weights, shape (K, Q).
            Nq (np.ndarray): Shape functions at quadrature points, shape (Q, 3).
            n_y (np.ndarray | None): Outward normals at source elements, 
                shape (len(elem_idx), 3). Required for ``D``, ``N`` and 
                ``NReg``.

        Returns:
            np.ndarray: Local element contributions, shape (len(elem_idx), 3).
        """
        
        if operator == "S":
            return self.integrator.single_layer(x = x,
                                                y_phys = xi_eta,
                                                w_phys = w,
                                                N = Nq)
        if operator == "D":
            if n_y is None:
                raise ValueError("n_y must be provided for double-layer \
                                 operator")
            return self.integrator.double_layer(x = x,
                                               y_phys = xi_eta,
                                               w_phys = w,
                                               N = Nq,
                                               n_y = n_y)
        if operator == "Kp":
            return self.integrator.adjoint_double_layer(x = x,
                                                       x_normal = n_x,
                                                       y_phys = xi_eta,
                                                       w_phys = w,
                                                       N = Nq)     
        if operator == "N":
            if n_y is None:
                raise ValueError("n_y must be provided for hypersingular \
                                 operator")
            return self.integrator.hypersingular_layer(x = x,
                                                      x_normal = n_x,
                                                      y_phys = xi_eta,
                                                      w_phys = w,
                                                      N = Nq,
                                                      n_y = n_y)
        if operator == "NReg":
            return self.integrator.hypersingular_layer_reg(x = x,
                                        x_normal = n_x,
                                        y_v0 = self.mesh.v0[elem_idx],
                                        y_e1 = self.mesh.e1[elem_idx],
                                        y_e2 = self.mesh.e2[elem_idx],
                                        y_normals= self.mesh.n_hat[elem_idx],
                                        xi_eta = xi_eta,
                                        w = w,)
        raise ValueError(f"Unsupported operator: {operator}")

    def classify_elements(self, 
                          x: np.ndarray, 
                          node_idx: int) -> tuple[np.ndarray, 
                                                  np.ndarray, 
                                                  np.ndarray]:
        """
        Classify elements relative to a collocation node.

        Args:
            x (np.ndarray): Coordinates of the collocation node, shape (3,).
            node_idx (int): Index of the node in the mesh.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Arrays of element indices
            corresponding to singular, near-singular, and regular categories.
        """
        singular = self.mesh.node_in_el[node_idx]
        d = np.linalg.norm(self.mesh.centroids - x, axis=1)
        near = np.where(d < self.near_threshold * self.mesh.char_length)[0]
        near = np.setdiff1d(near, singular)
        regular = np.setdiff1d(np.arange(self.Ne), np.union1d(singular, near))
        return singular, near, regular


# For backward compatibility, keep old name as alias
CollocationAssembler = ContinuousAssembler


class DiscontinuousAssembler:
    """
    Collocation BEM assembler for discontinuous P1 elements.
    
    Key differences from continuous assembler:
    - Collocation points are interior to elements (no singular integrals)
    - System size is 3M × 3M (M = num_elements)
    - No need for Duffy quadrature (collocation points avoid vertices)
    - Telles quadrature still used for near-singular integrals
    
    Supports the same operators: S, D, Kp, N, NReg
    """
    
    def __init__(self,
                 mesh: DiscontinuousP1Mesh,
                 integrator: ElementIntegratorCollocation,
                 quad_order: int = 3,
                 near_threshold: float = 2.0,
                 precompute_telles: bool = True,
                 maue_edge_terms: bool = True,
                 backend: str = "auto",
                 n_threads: int | None = None):
        """
        Initialize the discontinuous collocation assembler.
        
        Args:
            mesh (DiscontinuousP1Mesh): Discontinuous element mesh.
            integrator (ElementIntegratorCollocation): Local integration engine.
            quad_order (int): Order of standard triangle quadrature. Default 3.
            near_threshold (float): Distance factor for near-singular detection.
                Default 2.0.
            precompute_telles (bool): Deprecated, has no effect. Telles rules
                are built per collocation row in one vectorised call, which
                is faster than the former per-pair cache and needs no memory.
            maue_edge_terms (bool): Add the element-edge line integrals of
                the Maue regularisation to NReg. They do not cancel between
                elements for discontinuous fields. Default True.
            backend (str, optional): "auto" (default), "numba" or "numpy".
                "auto" uses the compiled multi-core numba kernels when numba
                is installed (extra ``acoustic-BEM[fast]``) and the NumPy
                reference path otherwise.
            n_threads (int | None, optional): Number of threads for the
                numba backend. None (default) uses numba's setting (all
                cores).
        """
        self.element_mesh = mesh
        self.mesh = mesh.mesh  # Base geometric mesh
        self.integrator = integrator
        self.quad_order = quad_order
        self.near_threshold = near_threshold
        self.maue_edge_terms = maue_edge_terms
        
        self.num_dofs = mesh.num_dofs
        self.num_elements = mesh.num_elements
        self.num_collocation = mesh.get_num_collocation_points()
        
        # Pre-compute quadrature on all elements (CRITICAL OPTIMIZATION)
        self.xi_eta_reg, self.w_reg = standard_triangle_quad(quad_order)
        self.N_reg = shape_functions_P1(self.xi_eta_reg)
        
        # Pre-compute physical quadrature points for ALL elements
        # This saves ~20s per assembly by avoiding redundant computation!
        yq, a2 = map_to_physical_triangle_batch(
            self.xi_eta_reg, self.mesh.v0, self.mesh.e1, self.mesh.e2
        )
        self._y_reg = yq  # (M, Q, 3) - physical quad points
        self._w_reg_phys = self.w_reg[None, :] * a2[:, None]  # (M, Q) - physical weights
        
        self._grad_N = p1_gradients(self.mesh.v0, self.mesh.e1, self.mesh.e2)
        if maue_edge_terms:
            self._build_edge_table()
        # Kept for the legacy helpers _get_telles_quad/_get_telles_quad_ref.
        self._telles_cache = {}
        self.backend = _resolve_backend(backend)
        self.n_threads = n_threads
        self._pack = None                # numba packed arrays (lazy)

    def _precompute_telles_cache(self):
        """
        Pre-compute Telles quadrature for all near-singular element pairs.
        
        This can significantly speed up assembly by avoiding on-the-fly
        computation during the main assembly loop.
        """
        print("Pre-computing Telles quadrature cache...")
        
        collocation_points = self.element_mesh.collocation_points
            
        # Build cache
        for coll_idx in range(len(collocation_points)):
            x = collocation_points[coll_idx]
            near, _ = self._classify_elements_discontinuous(x)
            
            for elem in near:
                # This populates the cache
                _ = self._get_telles_quad(x, elem)
                
        print(f"Cached {len(self._telles_cache)} Telles quadrature rules.")
        
    def set_k(self, k: float) -> None:
        """Set a new wavenumber (frequency sweeps). Geometry is reused."""
        _set_k(self, k)

    def set_frequency(self, frequency: float) -> None:
        """Set a new frequency in Hz (frequency sweeps)."""
        _set_k(self, 2.0 * np.pi * frequency / self.mesh.c0)

    def assemble(self, operator: str, verbose: bool = True) -> np.ndarray:
        """
        Assemble the collocation matrix for one boundary operator.

        Args:
            operator (str): One of {"S", "D", "Kp", "N", "NReg"}
            verbose (bool): Show progress bar if True

        Returns:
            np.ndarray: Dense matrix of shape (3M, 3M).
        """
        return self.assemble_many((operator,), verbose=verbose)[operator]

    def assemble_many(self,
                      ops: tuple[str, ...] = ("S", "D", "Kp", "NReg"),
                      verbose: bool = True) -> dict[str, np.ndarray]:
        """
        Assemble several operator matrices in one pass.

        Per collocation point, r, G and dG/dr are evaluated once for all
        requested operators, all near-singular Telles rules of the row are
        built in one vectorised call, and the element rows are written
        directly (DOF = 3*element + local node).

        Element treatment per collocation point x:
            - element containing x: polar
              quadrature with analytic principal value (S, D, Kp, NReg);
            - near elements: Telles quadrature;
            - regular elements: standard triangle quadrature;
            - NReg: Maue edge line integrals on all elements.

        Args:
            ops (tuple[str, ...]): Subset of {"S", "D", "Kp", "N", "NReg"}.
            verbose (bool): Show progress bar if True.

        Returns:
            dict[str, np.ndarray]: Operator -> (num_collocation, num_dofs).
        """
        ops = _check_ops(ops)
        if self.backend == "numba":
            return _assemble_numba(self, ops, verbose, "dc")
        A = {op: np.zeros((self.num_collocation, self.num_dofs),
                          dtype=np.complex128) for op in ops}
        for row, local in self.iter_rows(ops, verbose):
            for op in ops:
                A[op][row] = local[op].ravel()
        return A

    def iter_rows(self, ops: tuple[str, ...], verbose: bool = True):
        """
        Yield (row, local) per collocation point (NumPy path), with
        local[op] the element contributions, shape (Ne, 3). The arrays are
        reused: consume them before the next iteration.
        """
        m = self.mesh
        em = self.element_mesh
        Ne = self.num_elements
        thr = self.near_threshold * m.char_length
        grad_N = self._grad_N
        ops_own = tuple(op for op in ops if op in {"S", "D", "Kp", "NReg"})
        local = {op: np.zeros((Ne, 3), dtype=np.complex128) for op in ops}
        edges = "NReg" in ops and self.maue_edge_terms

        for row in tqdm(range(self.num_collocation),
                        desc=f"Assembling {'/'.join(ops)} (discontinuous)",
                        disable=not verbose):
            x = em.collocation_points[row]
            n_x = em.collocation_normals[row]
            own = row // 3              # element containing x

            d = np.linalg.norm(m.centroids - x, axis=1)
            near_mask = d < thr
            near_mask[own] = True  # own element always handled as near
            reg = np.flatnonzero(~near_mask)
            near_all = np.flatnonzero(near_mask)
            for op in ops:
                local[op][:] = 0.0

            # element containing x: polar quadrature
            if ops_own:
                res = self.integrator.own_element_ops(
                    ops_own, x, m.v0[own], m.e1[own], m.e2[own])
                for op in ops_own:
                    local[op][own] += res[op][0]
            tel = near_all[near_all != own]

            # near elements: Telles (also the own element for "N")
            if tel.size:
                self._telles_block(local, ops, x, n_x, tel)
            if "N" in ops:
                self._telles_block(local, ("N",), x, n_x, np.array([own]))

            # regular elements
            if reg.size:
                res = self.integrator.fused_block(ops, x, n_x,
                                                  self._y_reg[reg],
                                                  self._w_reg_phys[reg],
                                                  self.N_reg, m.n_hat[reg],
                                                  grad_N[reg])
                for op in ops:
                    local[op][reg] = res[op]

            # Maue edge terms (NReg)
            if edges:
                if near_all.size:
                    local["NReg"][near_all] += self._edge(x, n_x, near_all,
                                                          near=True)
                if reg.size:
                    local["NReg"][reg] += self._edge_regular_all(x, n_x)[reg]

            yield row, local

    def _telles_block(self, local, ops, x, n_x, elems):
        """Telles quadrature on a batch of near elements; adds to local."""
        m = self.mesh
        xs, es = barycentric_projection_batch(x, m.v0[elems], m.e1[elems],
                                              m.e2[elems])
        xi_eta, w = telles_rule_batch(xs, es, n_leg=10)
        y, wp, Nq = map_to_physical_batch_rules(xi_eta, m.v0[elems],
                                                m.e1[elems], m.e2[elems], w)
        res = self.integrator.fused_block(ops, x, n_x, y, wp, Nq,
                                          m.n_hat[elems], self._grad_N[elems])
        for op in ops:
            local[op][elems] += res[op]

    def _build_edge_table(self, n_gauss: int = 6) -> None:
        """
        Unique-edge data for the Maue edge integrals on regular elements.

        Each interior edge is shared by two elements, which traverse it in
        opposite directions. The line integral is computed once per unique
        edge (canonical direction: lower -> higher node index) and the
        orientation is applied when it is scattered to the elements.
        """
        m = self.mesh
        conn = m.mesh_elements
        start = conn
        end = np.roll(conn, -1, axis=1)
        lo = np.minimum(start, end)
        hi = np.maximum(start, end)
        keys = lo.astype(np.int64) * (m.num_nodes + 1) + hi
        uniq, edge_id = np.unique(keys.ravel(), return_inverse=True)
        self._edge_id = edge_id.reshape(conn.shape)            # (Ne, 3)
        canon = start == lo                                     # (Ne, 3)
        self._edge_sign = np.where(canon, 1.0, -1.0)
        # canonical: (E0 -> start node, E1 -> end node);
        # reversed:  (-E1 -> start node, -E0 -> end node)
        self._edge_first = np.where(canon, 0, 1)

        va = m.mesh_nodes[uniq // (m.num_nodes + 1)]
        vb = m.mesh_nodes[uniq % (m.num_nodes + 1)]
        dv = vb - va
        L = np.linalg.norm(dv, axis=1)
        t = dv / L[:, None]
        g_s, g_w = gauss_legendre_1d(n_gauss)
        y = va[:, None, :] + g_s[None, :, None] * dv[:, None, :]   # (Eu,P,3)
        self._eu_t = t
        self._eu_y = y
        self._eu_c = np.cross(y, t[:, None, :])                    # y x t
        self._eu_wL = g_w[None, :] * L[:, None]
        self._eu_s = g_s

    def _edge_regular_all(self, x: np.ndarray, n_x: np.ndarray) -> np.ndarray:
        """
        Maue edge integrals with the regular Gauss rule for all elements.

        Uses d·(t x n_x) = t·(n_x x x) - (y x t)·n_x with d = x - y.

        Returns:
            np.ndarray: Element contributions, shape (Ne, 3).
        """
        k = self.integrator.k
        d = x[None, None, :] - self._eu_y
        r = np.sqrt(np.einsum("epi,epi->ep", d, d))
        Gv = np.exp(1j * k * r) / (4.0 * np.pi * r)
        dGr = Gv * (1j * k - 1.0 / r)
        proj = (self._eu_t @ np.cross(n_x, x))[:, None] - self._eu_c @ n_x
        f = -dGr / r * proj * self._eu_wL                         # (Eu, P)
        E = np.stack([f @ (1.0 - self._eu_s), f @ self._eu_s], axis=1)
        sign = self._edge_sign
        first = self._edge_first
        ca = sign * E[self._edge_id, first]                       # (Ne, 3)
        cb = sign * E[self._edge_id, 1 - first]
        out = ca.astype(np.complex128)
        out += np.roll(cb, 1, axis=1)   # end node of edge a is node a+1
        return out

    def _edge(self, x: np.ndarray, n_x: np.ndarray, elems: np.ndarray,
              near: bool) -> np.ndarray:
        """Maue edge line integrals for NReg, shape (len(elems), 3)."""
        return self.integrator.maue_edge_terms(x, n_x,
                                               self.mesh.v0[elems],
                                               self.mesh.e1[elems],
                                               self.mesh.e2[elems],
                                               near=near,
                                               n_gauss=10 if near else 6)

    def _classify_elements_discontinuous(self, 
                                        x: np.ndarray) -> tuple[np.ndarray, 
                                                                np.ndarray]:
        """
        Classify elements as near or regular (no singular elements).
        
        Args:
            x (np.ndarray): Collocation point, shape (3,)
            
        Returns:
            tuple: (near_elements, regular_elements)
        """
        d = np.linalg.norm(self.mesh.centroids - x, axis=1)
        near = np.where(d < self.near_threshold * self.mesh.char_length)[0]
        regular = np.setdiff1d(np.arange(self.num_elements), near)
        return near, regular
    
    def _get_telles_quad(self, 
                        x: np.ndarray, 
                        elem: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get or compute Telles quadrature for near-singular element.
        
        Now returns (y_phys, w_phys, N_vals) - fully pre-computed physical quadrature.
        
        Args:
            x (np.ndarray): Collocation point
            elem (int): Element index
            
        Returns:
            tuple: (y_phys, w_phys, N_vals)
                y_phys: Physical quad points, shape (Q, 3)
                w_phys: Physical weights, shape (Q,)
                N_vals: Shape function values, shape (Q, 3)
        """
        # Create cache key from position and element
        key = (tuple(np.round(x, 8)), elem)  # Round to avoid float precision issues
        
        if key not in self._telles_cache:
            # Compute Telles transformation in reference space
            xi_star, eta_star = barycentric_projection(
                x, self.mesh.v0[elem], self.mesh.e1[elem], self.mesh.e2[elem]
            )
            xi_eta, w = telles_rule(u_star=xi_star, v_star=eta_star, n_leg=10)
            
            # Map to physical space ONCE
            yq, a2 = map_to_physical_triangle_batch(
                xi_eta,
                self.mesh.v0[elem:elem+1],
                self.mesh.e1[elem:elem+1],
                self.mesh.e2[elem:elem+1]
            )
            w_phys = w * a2[0]
            N_vals = shape_functions_P1(xi_eta)
            
            # Cache physical quantities AND reference quadrature (for NReg)
            self._telles_cache[key] = (yq[0], w_phys, N_vals, xi_eta, w)
            
        result = self._telles_cache[key]
        return result[0], result[1], result[2]  # y_phys, w_phys, N_vals
    
    def _get_telles_quad_ref(self, x: np.ndarray, elem: int) -> tuple[np.ndarray, np.ndarray]:
        """Get reference Telles quadrature (for NReg operator)."""
        key = (tuple(np.round(x, 8)), elem)
        if key in self._telles_cache:
            result = self._telles_cache[key]
            return result[3], result[4]  # xi_eta, w
        
        # Compute if not cached
        xi_star, eta_star = barycentric_projection(
            x, self.mesh.v0[elem], self.mesh.e1[elem], self.mesh.e2[elem]
        )
        return telles_rule(u_star=xi_star, v_star=eta_star, n_leg=10)
    
    def _call_integrator(self,
                        operator: str,
                        x: np.ndarray,
                        n_x: np.ndarray | None,
                        elem_idx: np.ndarray,
                        xi_eta: np.ndarray,
                        w: np.ndarray,
                        Nq: np.ndarray | None,
                        n_y: np.ndarray | None = None) -> np.ndarray:
        """
        Dispatch to the correct integrator method.
        
        Same signature as ContinuousAssembler.call_integrator
        """
        if operator == "S":
            return self.integrator.single_layer(x=x, y_phys=xi_eta,
                                               w_phys=w, N=Nq)
        if operator == "D":
            if n_y is None:
                raise ValueError("n_y required for double-layer operator")
            return self.integrator.double_layer(x=x, y_phys=xi_eta,
                                               w_phys=w, N=Nq, n_y=n_y)
        if operator == "Kp":
            return self.integrator.adjoint_double_layer(x=x, x_normal=n_x,
                                                       y_phys=xi_eta,
                                                       w_phys=w, N=Nq)
        if operator == "N":
            if n_y is None:
                raise ValueError("n_y required for hypersingular operator")
            return self.integrator.hypersingular_layer(x=x, x_normal=n_x,
                                                      y_phys=xi_eta,
                                                      w_phys=w, N=Nq, n_y=n_y)
        if operator == "NReg":
            return self.integrator.hypersingular_layer_reg(
                x=x, x_normal=n_x,
                y_v0=self.mesh.v0[elem_idx],
                y_e1=self.mesh.e1[elem_idx],
                y_e2=self.mesh.e2[elem_idx],
                y_normals=self.mesh.n_hat[elem_idx],
                xi_eta=xi_eta, w=w
            )
        raise ValueError(f"Unsupported operator: {operator}")