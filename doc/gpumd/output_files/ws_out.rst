.. _ws_out:
.. index::
   single: ws.out (output file)

``ws.out``
==========

This file contains the time-resolved Wigner-Seitz lattice occupancy, defect count, species site-change (antisite), hop count, recovery status, and cumulative lattice rearrangement summary.
It is generated when invoking the :ref:`compute_ws keyword <kw_compute_ws>`, accompanied optionally by ``ws_events.out`` and ``ws_sites.out``.

File format
-----------

At the start of each ``run``, ``ws.out`` writes two ``#`` header lines recording the active command parameters (``# compute_ws <interval> <ref_xyz> dwell_steps <K> events <0|1> sites <0|1> affine <0|1>``) and the column names, followed by whitespace-separated numeric rows:

* column 1: ``run`` index (starting from 0 within each GPUMD execution)
* column 2: :term:`MD` ``step`` within the current ``run``
* column 3: cumulative physical time ``time_ps`` (in ps)
* column 4: ``N_atoms``
* column 5: ``N_sites``
* columns 6--7: ``Nv_raw`` and ``Ni_raw`` from instantaneous nearest-site occupancy
* columns 8--9: ``Nv_conf`` and ``Ni_conf`` from residence-confirmed occupancy
* columns 10--11: ``N_type_changed_raw`` and ``N_type_changed_conf`` (count of singly occupied sites whose occupant atom type differs from the reference site species)
* columns 12--13: ``n_hops_raw`` and ``n_hops_conf`` at the sampled step
* columns 14--15: ``is_recovered_raw`` and ``is_recovered_conf`` (``1`` if defect-free under the respective criterion, ``0`` otherwise)
* column 16: ``Q_total_raw`` (cumulative net unwrapped lattice-site squared displacement :math:`\sum_i |\mathbf{R}_i^{\mathrm{raw}}(t) - \mathbf{R}_i^{\mathrm{raw}}(0)|^2` in :math:`\text{\AA}^2`)

When ``events 1`` (default) is active, ``ws_events.out`` records transitions and recovery intervals with columns ``run event_code step_start step_confirm time_start_ps time_confirm_ps atom_id atom_type from_site to_site img_dx img_dy img_dz N_disp Q_event_A2``, where ``event_code`` is ``0`` (``HOP_RAW``), ``1`` (``HOP_CONF``), ``2`` (``BACKJUMP``), ``3`` (``RECOVERY``), or ``4`` (``CENSORED``).

When ``sites 1`` is active, ``ws_sites.out`` records sparse anomalous sites with columns ``run step time_ps site_id ref_type occ_raw occ_conf first_atom_id first_atom_type second_atom_id second_atom_type``.
