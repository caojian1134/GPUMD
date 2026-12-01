.. _kw_compute_ws:
.. index::
   single: compute_ws (keyword in run.in)

:attr:`compute_ws`
==================

This keyword performs on-the-fly Wigner-Seitz (WS) lattice site assignment, site-to-site hop tracking, residence-time confirmation, and point-defect recovery statistics during classical :term:`MD` simulations across constant-volume (`nve`, `nvt_*`) and constant-pressure (`npt_*`, `nph_*`) ensembles.

Syntax
------

This keyword is used as follows::

  compute_ws <interval> <ref_xyz> [dwell_steps <K>] [events <0|1>] [sites <0|1>] [affine <0|1>]

Parameters
----------

* :attr:`interval` is the sampling interval in :term:`MD` steps. It must be a positive integer not exceeding the number of steps in the current :ref:`run <kw_run>`.
* :attr:`ref_xyz` is the path to an aligned, defect-free reference lattice file in extended XYZ format containing ``Lattice="..."`` and ``Properties=species:S:1:pos:R:3...``. Its periodic boundary flags must match the active simulation box, and each periodic direction must have a box thickness greater than :math:`2.0\,\text{\AA}` (non-periodic directions have no minimum thickness restriction).
* :attr:`dwell_steps` (optional, default ``5``) sets the number of consecutive sampled frames :math:`K \ge 1` required to confirm an atom's hop to a candidate lattice site or to confirm whole-system topological recovery (:math:`N_v^{\mathrm{raw}} = N_i^{\mathrm{raw}} = 0`).
* :attr:`events` (optional, default ``1``) controls whether transition, back-jump, recovery, and right-censored event records are written to ``ws_events.out`` (``1`` = enabled, ``0`` = disabled).
* :attr:`sites` (optional, default ``0``) controls whether sparse anomalous lattice sites (:math:`n_s \neq 1` or changed occupant species) are written to ``ws_sites.out`` (``1`` = enabled, ``0`` = disabled).
* :attr:`affine` (optional, default ``1``) controls whether instantaneous atomic coordinates are affinely mapped from the current simulation cell :math:`\mathbf{H}(t)` into the reference cell :math:`\mathbf{H}_{\mathrm{ref}}` via :math:`\tilde{\mathbf{r}}_i(t) = \mathbf{H}_{\mathrm{ref}}\mathbf{H}(t)^{-1}\mathbf{r}_i(t)` before nearest-site assignment (``1`` = enabled for ``npt_*`` / thermally expanded cells up to 25% strain; ``0`` = strict fixed-box mode requiring :math:`\mathbf{H}(t) = \mathbf{H}_{\mathrm{ref}}`).

Specify ``compute_ws`` before each :ref:`run <kw_run>` that should produce output.

Output
------

The results are written to :ref:`ws.out <ws_out>`, and optionally ``ws_events.out`` and ``ws_sites.out``.

Examples
--------

::

   compute_ws 10 ref.xyz
   compute_ws 10 ref.xyz dwell_steps 5 events 1 sites 1
   compute_ws 10 ref_0K.xyz dwell_steps 5 affine 1

Notes
-----

Method
^^^^^^

Given :math:`N_{\mathrm{sites}}` static reference lattice positions :math:`\mathbf{R}_s` in reference cell :math:`\mathbf{H}_{\mathrm{ref}}`, each atom :math:`i` (at wrapped position :math:`\mathbf{r}_i(t)`, or affinely pulled back to :math:`\tilde{\mathbf{r}}_i(t) = \mathbf{H}_{\mathrm{ref}}\mathbf{H}(t)^{-1}\mathbf{r}_i(t)` when ``affine 1`` is active) is mapped under the minimum-image convention to its nearest reference site :math:`s_i^{\mathrm{raw}}(t)` (ties within :math:`10^{-12}\,\text{\AA}^2` in squared distance break toward the smaller ``site_id``) together with its unwrapped periodic box image vector :math:`\mathbf{m}_i(t) \in \mathbb{Z}^3`. Path-integral (:term:`PIMD`), shock-wave (``msst``/``nphug``/``wall_*``), and thermodynamic-integration (``ti_*``) ensembles are not supported.

Both the instantaneous raw assignment :math:`s_i^{\mathrm{raw}}(t)` and the residence-confirmed assignment :math:`s_i^{\mathrm{conf}}(t)` (confirmed after :math:`K` consecutive samples at the same candidate site and periodic image) are maintained separately. From each site occupancy histogram :math:`n_s(t)`, vacancy and excess interstitial counts are evaluated as

.. math::

   N_v(t) = \sum_{s=0}^{N_{\mathrm{sites}}-1} \mathbb{I}\!\left(n_s(t) = 0\right), \qquad
   N_i(t) = \sum_{s=0}^{N_{\mathrm{sites}}-1} \max\!\left(n_s(t) - 1, 0\right),

satisfying :math:`N_i(t) - N_v(t) = N_{\mathrm{atoms}} - N_{\mathrm{sites}}`. Whole-system topological defect recovery is independently evaluated from simultaneous raw occupancy (:math:`N_v^{\mathrm{raw}}(t) = N_i^{\mathrm{raw}}(t) = 0` sustained for :math:`K` consecutive sampled frames), recording the net lattice site squared rearrangement :math:`Q_e = \sum_i |\mathbf{R}_i^{\mathrm{unwrap}}(t_{\mathrm{after}}) - \mathbf{R}_i^{\mathrm{unwrap}}(t_{\mathrm{before}})|^2` measured in the reference lattice metric. Unconfirmed candidates and unrecovered defects at the end of a ``run`` are explicitly emitted as right-censored records.
