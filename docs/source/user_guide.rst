User guide
==========

A calculation has four steps:

1. Describe the bodies, the medium and the boundary conditions.
2. Choose the elements and create an assembler.
3. Solve for the unknown quantity on the surface.
4. Evaluate the sound field.

The code on this page is one continuous example.

Surface mesh
------------

A body is a surface of flat triangles, given by node coordinates and by three
node indices per triangle. ``box_mesh`` creates a simple one:

.. code-block:: python

    import numpy as np
    from acoustic_BEM import (BEMSolver, Body, ContinuousAssembler,
                              ContinuousP1Mesh, DiscontinuousAssembler,
                              DiscontinuousP1Mesh, ElementIntegratorCollocation,
                              Field, Mesh, box_mesh)

    nodes, elements = box_mesh(center=(0, 0, 0), size=(1, 1, 1), divisions=4)

For meshes from other programs, check that:

- The normals point out of the body: the nodes of each triangle are ordered
  counter-clockwise, seen from the medium.
- Triangles that share a vertex share the node. Raw STL files do not: merge
  their nodes first.
- The elements are small enough. Use at least six per wavelength.

Boundary conditions and medium
------------------------------

Each node gets one of two values:

- ``Neumann_BC``: normal derivative of the pressure. The solver finds the
  pressure.
- ``Dirichlet_BC``: pressure. The solver finds its normal derivative.

A surface that vibrates with the normal velocity :math:`v_n` has the normal
derivative :math:`q = i \omega \rho_0 v_n`:

.. code-block:: python

    field = Field(rho0=1.225, c0=343.0)         # air
    frequency = 100.0
    v_n = np.full(len(nodes), 1e-3)             # m/s
    q = 2j * np.pi * frequency * field.rho0 * v_n

    body = Body(nodes, elements, Neumann_BC=q, Dirichlet_BC=None,
                frequency=frequency)
    mesh = Mesh(body, None, field)

An array of shape ``(N, 3)`` is also possible for ``Neumann_BC``. It is
projected onto the node normals.

Pass more bodies as a list in the second argument of ``Mesh``. Bodies without a
boundary condition are rigid. Neumann and Dirichlet data cannot be mixed.

See :doc:`notebooks/02_mesh_and_bc`.

Elements
--------

The pressure is linear on each triangle. There are three variants:

.. list-table::
   :header-rows: 1
   :widths: 34 20 46

   * - Elements
     - Unknowns
     - Use
   * - ``DiscontinuousP1Mesh(mesh)``
     - 3 per triangle
     - Safe default. Allows jumps at edges and corners.
   * - ``ContinuousP1Mesh(mesh, "off_node")``
     - 1 per node
     - Smooth bodies and large meshes: about six times fewer unknowns.
   * - ``ContinuousP1Mesh(mesh)``
     - 1 per node
     - Only with the direct formulation. Burton-Miller is less accurate.

.. code-block:: python

    integrator = ElementIntegratorCollocation(mesh.k)
    assembler = DiscontinuousAssembler(DiscontinuousP1Mesh(mesh), integrator)

    # Alternative with fewer unknowns
    small = ContinuousAssembler(ContinuousP1Mesh(mesh, "off_node"), integrator)

Keep the default ``shift_factor=0.4``. Burton-Miller loses accuracy with other
values.

See :doc:`notebooks/03_elements` and :doc:`notebooks/10_mesh_convergence`.

Solution
--------

.. code-block:: python

    solver = BEMSolver(assembler)
    solver.solve_burton_miller()
    surface_pressure = solver.get_solution_at_geometric_nodes("phi")

``solve_burton_miller`` works at all frequencies. Its default coupling
parameter needs a closed mesh. For open meshes, pass a number such as
``alpha=1j / mesh.k``.

``solve_direct`` needs only two of the four matrices, but fails near the
fictitious resonances. Use it only well below the first one. For a sphere with
radius :math:`a`, that is :math:`ka = \pi`.

See :doc:`notebooks/11_burton_miller`.

Sound field
-----------

.. code-block:: python

    points = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]])
    pressure = solver.evaluate_field(points)
    level = 20 * np.log10(np.abs(pressure) / np.sqrt(2) / 20e-6)    # dB

The points must be outside the bodies. They may be close to the surface.

Incident waves
--------------

The solver computes only the radiated or scattered field. For a rigid body in
an incident wave :math:`p_\text{inc}`:

1. Set ``Neumann_BC`` to :math:`-\partial p_\text{inc} / \partial n`.
2. Solve.
3. Add :math:`p_\text{inc}` to the result.

See :doc:`notebooks/08_scattering`.

Frequency sweeps
----------------

``set_frequency`` keeps the geometry. Boundary values that depend on the
frequency must be updated:

.. code-block:: python

    for f in (50.0, 100.0, 150.0):
        assembler.set_frequency(f)
        mesh.Neumann_BC = 2j * np.pi * f * field.rho0 * v_n
        solver.solve_burton_miller(verbose=False)
        print(f, abs(solver.evaluate_field(points, verbose=False)))

See :doc:`notebooks/09_frequency_sweep`.

Speed and memory
----------------

- Install numba (``fast`` extra). The assemblers then use compiled code on all
  cores. ``n_threads`` limits the number of threads.
- The matrices are dense. Burton-Miller stores four of them, which takes
  :math:`64 N^2` bytes for :math:`N` unknowns: 6.4 GB for 10 000 unknowns. The
  solution step needs additional memory.
- Reduce ``batch_size`` in ``evaluate_field`` if memory is tight.

The quadrature defaults are accurate enough for normal use. See
:doc:`notebooks/13_quadrature_settings`.

Limitations
-----------

Not supported:

- interior problems
- impedance (absorbing) boundary conditions
- ground or symmetry planes
- flow, absorption in the medium, or more than one medium
