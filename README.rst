Acoustic_BEM
============

Boundary element method for exterior acoustic problems (Helmholtz equation in
3D), with collocation on flat triangles.

- Continuous and discontinuous P1 elements
- Direct formulation, and Burton-Miller to avoid fictitious resonances
- NumPy reference path, and an optional compiled multi-core path (numba)

.. docs-start

Installation
------------

From the repository root:

.. code-block:: console

    $ python -m pip install -e .[fast]

``fast`` installs numba. Other extras: ``demo`` (packages for notebooks) and
``dev`` (tests and documentation).

Example
-------

Sound radiated by a vibrating box:

.. code-block:: python

    import numpy as np
    from acoustic_BEM import (BEMSolver, Body, DiscontinuousAssembler,
                              DiscontinuousP1Mesh, ElementIntegratorCollocation,
                              Field, Mesh, box_mesh)

    nodes, elements = box_mesh(center=(0, 0, 0), size=(1, 1, 1), divisions=4)
    q = np.ones(len(nodes))           # normal derivative of the pressure
    body = Body(nodes, elements, Neumann_BC=q, Dirichlet_BC=None, frequency=100)
    mesh = Mesh(body, None, Field())

    assembler = DiscontinuousAssembler(DiscontinuousP1Mesh(mesh),
                                       ElementIntegratorCollocation(mesh.k))
    solver = BEMSolver(assembler)
    solver.solve_burton_miller()
    phi = solver.evaluate_field(np.array([[0.0, 0.0, 2.0]]))

Use ``assembler.set_frequency(f)`` for frequency sweeps: the geometry is reused.

The `example notebooks
<https://github.com/kristofcufar/Acoustic_BEM/tree/master/examples>`__ show
radiation, scattering, frequency sweeps and the accuracy of the method.

Development
-----------

Run the tests and build the documentation:

.. code-block:: console

    $ python -m pip install -e .[fast,dev]
    $ python -m pytest tests
    $ python -m sphinx -b html docs/source docs/build/html

Citation
--------

If you use this package in your research, please cite it, with the version you
used:

.. code-block:: bibtex

    @software{acoustic_bem,
      author = {Čufar, Krištof},
      title  = {Acoustic\_BEM: Boundary element method for exterior acoustic problems},
      year   = {2026},
      url    = {https://github.com/kristofcufar/Acoustic_BEM}
    }

License
-------

MIT
