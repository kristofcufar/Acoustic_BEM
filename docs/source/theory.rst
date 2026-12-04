Theory
======

Problem and conventions
-----------------------

The sound pressure at time :math:`t` is
:math:`\mathrm{Re}(\varphi \, e^{-i \omega t})`. Its complex amplitude
:math:`\varphi` satisfies the Helmholtz equation outside the bodies,

.. math::

   \nabla^2 \varphi + k^2 \varphi = 0, \qquad k = \omega / c_0 ,

and consists of outgoing waves far away. The normal :math:`n` points out of the
body, into the medium. The normal derivative follows from the normal velocity
:math:`v_n` of the surface:

.. math::

   q = \frac{\partial \varphi}{\partial n} = i \omega \rho_0 v_n

Boundary integral equation
--------------------------

With the Green's function

.. math::

   G(x, y) = \frac{e^{ikr}}{4 \pi r}, \qquad r = |x - y| ,

the pressure at a point :math:`x` in the medium depends only on the values on
the surface :math:`\Gamma`:

.. math::

   \varphi(x) = \int_\Gamma \left( \frac{\partial G}{\partial n_y} \varphi
                - G q \right) dS_y

``evaluate_field`` uses this formula. On the surface it becomes an equation for
the unknown quantity:

.. math::

   (D - C) \, \varphi = S q

``solve_direct`` solves this equation. :math:`C` is 1/2 where the surface is
smooth. At a node of the mesh, :math:`C = 1 - \Omega / 4\pi`, with the solid
angle :math:`\Omega` of the body at the node [1]_. The operators are:

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Operator
     - Name in code
     - Kernel
   * - :math:`S`
     - ``"S"``
     - :math:`G`
   * - :math:`D`
     - ``"D"``
     - :math:`\partial G / \partial n_y`

Burton-Miller formulation
-------------------------

The equation above has no unique solution at the resonance frequencies of the
interior of the body. These fictitious resonances have no physical meaning
outside. Burton and Miller [2]_ add the normal derivative of the equation,

.. math::

   N \varphi = (C_h + K') \, q, \qquad C_h = \tfrac{1}{2} ,

which needs two more operators:

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Operator
     - Name in code
     - Kernel
   * - :math:`K'`
     - ``"Kp"``
     - :math:`\partial G / \partial n_x`
   * - :math:`N`
     - ``"NReg"``
     - :math:`\partial^2 G / \partial n_x \partial n_y`

This second equation is multiplied by a coupling parameter :math:`\alpha` and
added to the first:

.. math::

   (D - C + \alpha N) \, \varphi = \left( S + \alpha (C_h + K') \right) q

The combined equation has a unique solution at all frequencies if
:math:`\alpha` has a nonzero imaginary part. The classic choice is
:math:`\alpha = i/k`. It grows without bound at low frequency, so the default
is [3]_

.. math::

   \alpha = \frac{ik}{k^2 + \mu}, \qquad \mu = (\pi / a)^2 ,

with the radius :math:`a` of the sphere of equal volume.

Discretization
--------------

:math:`\varphi` and :math:`q` are linear on each flat triangle. The equation is
enforced at collocation points, which gives a dense system of linear equations.

Collocation at the nodes is a problem for :math:`N`, because the surface has
kinks there. The points of the other element types lie inside the triangles.
With these, the error of Burton-Miller falls with the square of the element
size (:doc:`notebooks/10_mesh_convergence`).

Integration
-----------

The kernel of :math:`N` is hypersingular. Integration by parts moves one
derivative from :math:`G` to :math:`\varphi`, which leaves a weaker singularity
[4]_. With the surface gradient :math:`\nabla_\Gamma`:

.. math::

   N \varphi = \int_\Gamma k^2 (n_x \cdot n_y) \, G \varphi
               - (n_x \times \nabla_y G) \cdot (n_y \times \nabla_\Gamma \varphi)
               \, dS_y

For discontinuous elements, integrals along the edges of the triangles are
added.

The rule for each triangle depends on its distance from the collocation point:

- **Far:** standard rule with 1, 3 or 7 points.
- **Near, or with the point inside:** the singular part of :math:`G` is
  integrated exactly [5]_, the smooth remainder with the standard rule.
- **Point at a corner:** Duffy rule for corner singularities [6]_.

References
----------

.. [1] A. Van Oosterom, J. Strackee, The solid angle of a plane triangle, IEEE
   Trans. Biomed. Eng. BME-30 (1983) 125-126.
   `doi:10.1109/TBME.1983.325207 <https://doi.org/10.1109/TBME.1983.325207>`__
.. [2] A. J. Burton, G. F. Miller, The application of integral equation methods
   to the numerical solution of some exterior boundary-value problems, Proc. R.
   Soc. Lond. A 323 (1971) 201-210.
   `doi:10.1098/rspa.1971.0097 <https://doi.org/10.1098/rspa.1971.0097>`__
.. [3] C. Langrenne, A. Garcia, M. Bonnet, Solving the hypersingular boundary
   integral equation for the Burton and Miller formulation, J. Acoust. Soc. Am.
   138 (2015) 3332-3340.
   `doi:10.1121/1.4935134 <https://doi.org/10.1121/1.4935134>`__
.. [4] A.-W. Maue, Zur Formulierung eines allgemeinen Beugungsproblems durch
   eine Integralgleichung, Z. Phys. 126 (1949) 601-618.
   `doi:10.1007/BF01328780 <https://doi.org/10.1007/BF01328780>`__
.. [5] P. Ylä-Oijala, M. Taskinen, Calculation of CFIE impedance matrix elements
   with RWG and n×RWG functions, IEEE Trans. Antennas Propag. 51 (2003)
   1837-1846.
   `doi:10.1109/TAP.2003.814745 <https://doi.org/10.1109/TAP.2003.814745>`__
.. [6] M. G. Duffy, Quadrature over a pyramid or cube of integrands with a
   singularity at a vertex, SIAM J. Numer. Anal. 19 (1982) 1260-1262.
   `doi:10.1137/0719090 <https://doi.org/10.1137/0719090>`__
