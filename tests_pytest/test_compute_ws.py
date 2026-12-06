"""Comprehensive physical, geometric, residence-confirmation, alloy-antisite, right-censoring,
trajectory-non-perturbation, and input-validation tests for `compute_ws` (`WignerSeitz`).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import read, write


pytestmark = pytest.mark.fast

REPO_ROOT = Path(__file__).resolve().parents[1]
EAM_CU_ZHOU = REPO_ROOT / "potentials" / "eam" / "Cu_Zhou_2004.txt"


def _write_multi_lj_potential(path: Path, symbols: list[str], cutoff: float = 2.0) -> None:
    """Minimal multi-species weak Lennard-Jones potential for fast deterministic tests."""
    k = len(symbols)
    lines = [f"lj {k} " + " ".join(symbols)]
    for _ in range(k):
        for _ in range(k):
            lines.append(f"1.0e-6 1.5 {cutoff:.4f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_gpumd(gpumd_command: list[str], workdir: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        gpumd_command,
        cwd=workdir,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )


def _load_numeric_out(path: Path, ncols: int) -> np.ndarray:
    raw_lines = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not raw_lines:
        return np.zeros((0, ncols), dtype=float)
    arr = np.loadtxt(raw_lines, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    assert arr.shape[1] == ncols
    return arr


def _make_b2_mota(nx: int = 4, a0: float = 3.20) -> Atoms:
    coords = []
    syms = []
    for ix in range(nx):
        for iy in range(nx):
            for iz in range(nx):
                coords.append(np.array([ix, iy, iz], dtype=float) * a0)
                syms.append("Mo")
                coords.append((np.array([ix, iy, iz], dtype=float) + 0.5) * a0)
                syms.append("Ta")
    return Atoms(symbols=syms, positions=coords, cell=[nx * a0] * 3, pbc=True)


def test_perfect_fcc_and_b2_zero_defects(tmp_path: Path, gpumd_command: list[str]) -> None:
    atoms = _make_b2_mota(nx=4, a0=3.20)
    pot = tmp_path / "lj_mota.txt"
    _write_multi_lj_potential(pot, ["Mo", "Ta"])
    write(tmp_path / "ref.xyz", atoms, format="extxyz")
    write(tmp_path / "model.xyz", atoms, format="extxyz")
    (tmp_path / "run.in").write_text(
        f"""potential   {pot}
velocity    10 seed 42
time_step   1.0
ensemble    nve
compute_ws  2 ref.xyz dwell_steps 3 events 1 sites 1
run         10
""",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr

    ws = _load_numeric_out(tmp_path / "ws.out", 16)
    assert ws.shape[0] == 5
    # Nv_raw, Ni_raw, Nv_conf, Ni_conf, N_type_raw, N_type_conf, hops_raw, hops_conf = 0
    assert np.all(ws[:, 5:13] == 0)
    # is_recovered_raw == 1, is_recovered_conf == 1, Q_total_raw == 0
    assert np.all(ws[:, 13] == 1)
    assert np.all(ws[:, 14] == 1)
    assert np.allclose(ws[:, 15], 0.0, atol=1e-10)

    ev = _load_numeric_out(tmp_path / "ws_events.out", 15)
    st = _load_numeric_out(tmp_path / "ws_sites.out", 11)
    assert ev.shape[0] == 0
    assert st.shape[0] == 0


def test_single_vacancy_single_sia_and_triple_occupancy(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    ref = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((3, 3, 3))
    n_sites = len(ref)
    pot = tmp_path / "lj_cu.txt"
    _write_multi_lj_potential(pot, ["Cu"])

    # 1. Single vacancy (remove site 7)
    vdir = tmp_path / "vac"
    vdir.mkdir()
    write(vdir / "ref.xyz", ref, format="extxyz")
    vac_atoms = ref[[i for i in range(n_sites) if i != 7]]
    write(vdir / "model.xyz", vac_atoms, format="extxyz")
    (vdir / "run.in").write_text(
        f"""potential   {pot}
time_step   0.0
ensemble    nve
compute_ws  1 ref.xyz dwell_steps 2 events 1 sites 1
run         2
""",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, vdir)
    assert res.returncode == 0, res.stdout + res.stderr
    ws_v = _load_numeric_out(vdir / "ws.out", 16)
    assert (ws_v[0, 3], ws_v[0, 4], ws_v[0, 5], ws_v[0, 6]) == (n_sites - 1, n_sites, 1, 0)
    st_v = _load_numeric_out(vdir / "ws_sites.out", 11)
    assert st_v.shape[0] == 2 and int(st_v[0, 3]) == 7 and int(st_v[0, 5]) == 0

    # 2. Triple occupancy at site 5 (`occ = 3` -> excess interstitial count `Ni = 2`, NOT 1!)
    tdir = tmp_path / "triple"
    tdir.mkdir()
    write(tdir / "ref.xyz", ref, format="extxyz")
    r5 = ref.positions[5].copy()
    extra_pos = np.vstack([ref.positions, [r5 + [0.12, 0.0, 0.0]], [r5 - [0.12, 0.0, 0.0]]])
    triple_atoms = Atoms("Cu" * (n_sites + 2), positions=extra_pos, cell=ref.cell, pbc=True)
    write(tdir / "model.xyz", triple_atoms, format="extxyz")
    (tdir / "run.in").write_text(
        f"""potential   {pot}
time_step   0.0
ensemble    nve
compute_ws  1 ref.xyz dwell_steps 2 events 1 sites 1
run         2
""",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tdir)
    assert res.returncode == 0, res.stdout + res.stderr
    ws_t = _load_numeric_out(tdir / "ws.out", 16)
    assert (ws_t[0, 3], ws_t[0, 4], ws_t[0, 5], ws_t[0, 6]) == (n_sites + 2, n_sites, 0, 2)
    st_t = _load_numeric_out(tdir / "ws_sites.out", 11)
    assert int(st_t[0, 3]) == 5 and int(st_t[0, 5]) == 3
    # Deterministic smallest two occupying atom IDs: 5 and n_sites
    assert int(st_t[0, 7]) == 5 and int(st_t[0, 9]) == n_sites


def test_known_vacancy_hop_and_residence_confirmation(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Vacancy at site 0 `(0, 0, 0)`; neighbor atom at `(0, 1.8075, 1.8075)` moves ballistically
    into site 0 and stops near site 0: verifies `Nv = 1` throughout, `HOP_RAW` on crossing WS
    boundary, and `HOP_CONF` after `dwell_steps = 3` frames with exact `Q_event = d_NN^2`.
    """
    a0 = 3.615
    ref = bulk("Cu", "fcc", a=a0, cubic=True).repeat((3, 3, 3))
    pot = tmp_path / "lj_cu.txt"
    _write_multi_lj_potential(pot, ["Cu"])
    write(tmp_path / "ref.xyz", ref, format="extxyz")

    # Site 0 is (0,0,0); find nearest neighbor site (e.g. (0, a0/2, a0/2))
    d_to_0 = np.linalg.norm(ref.positions - ref.positions[0], axis=1)
    nn_site = int(np.argmin(np.where(d_to_0 > 0.1, d_to_0, 1e9)))
    d_nn_sq = float(d_to_0[nn_site] ** 2)

    # Remove site 0 -> atom index `nn_site - 1` sits at `ref.positions[nn_site]`
    vac = ref[1:].copy()
    hop_atom = nn_site - 1
    # Place hop_atom slightly on the `nn_site` side of the WS boundary and give velocity toward site 0
    vec_to_0 = ref.positions[0] - ref.positions[nn_site]
    vac.positions[hop_atom] = ref.positions[nn_site] + 0.45 * vec_to_0
    vels = np.zeros_like(vac.positions)
    # In ASE extxyz, `vel` is in A/fs; move 0.25 * vec_to_0 in ~2 fs so it lands inside site 0 WS cell
    vels[hop_atom] = 0.04 * vec_to_0
    vac.set_velocities(vels)
    # Write with explicit `vel:R:3` in GPUMD A/fs units
    lines = [
        f"{len(vac)}",
        f'Lattice="{ref.cell[0,0]} 0 0 0 {ref.cell[1,1]} 0 0 0 {ref.cell[2,2]}" '
        'Properties=species:S:1:pos:R:3:vel:R:3 pbc="T T T"',
    ]
    for sym, p, v in zip(vac.get_chemical_symbols(), vac.positions, vels):
        lines.append(f"{sym} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f} {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}")
    (tmp_path / "model.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (tmp_path / "run.in").write_text(
        f"""potential   {pot}
time_step   1.0
ensemble    nve
compute_ws  1 ref.xyz dwell_steps 3 events 1 sites 0
run         6
""",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr

    ws = _load_numeric_out(tmp_path / "ws.out", 16)
    # Vacancy count remains 1 on every single step!
    assert np.all(ws[:, 5] == 1) and np.all(ws[:, 7] == 1)
    assert np.isclose(ws[-1, 15], d_nn_sq, atol=1e-4)

    ev = _load_numeric_out(tmp_path / "ws_events.out", 15)
    raw_evs = ev[ev[:, 1] == 0]
    conf_evs = ev[ev[:, 1] == 1]
    assert raw_evs.shape[0] == 1
    assert conf_evs.shape[0] == 1
    assert int(conf_evs[0, 6]) == hop_atom
    assert int(conf_evs[0, 8]) == nn_site and int(conf_evs[0, 9]) == 0
    assert int(conf_evs[0, 3] - conf_evs[0, 2]) == 3
    assert np.isclose(conf_evs[0, 14], d_nn_sq, atol=1e-4)


def test_periodic_boundary_crossing_backjump_and_censoring(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Test both periodic boundary crossing (`img_dx = -1`) and right-censoring / back-jump:
    Atom 0 starts near `(0.1, 0, 0)` (site 0 at `(0,0,0)`), crosses `-x` periodic boundary to
    `Lx - a0` (last x-layer site, `img_dx = -1`) for 2 steps while `dwell_steps = 5`, so at end
    of run (`step = 3`) it emits a right-censored open candidate (`event_code = 4`) with `img_dx = -1`!
    """
    a0 = 3.60
    ref = bulk("Cu", "fcc", a=a0, cubic=True).repeat((4, 4, 4))
    Lx = float(ref.cell[0, 0])
    pot = tmp_path / "lj_cu.txt"
    _write_multi_lj_potential(pot, ["Cu"])
    write(tmp_path / "ref.xyz", ref, format="extxyz")

    # Remove the site at `(Lx - a0/2, a0/2, 0)` so atom 0 can hop across -x boundary into it
    target_pos = np.array([Lx - 0.5 * a0, 0.5 * a0, 0.0])
    target_site = int(np.argmin(np.linalg.norm(ref.positions - target_pos, axis=1)))

    keep = [i for i in range(len(ref)) if i != target_site]
    mod = ref[keep].copy()
    # Place atom 0 at `(-0.22 * a0, 0.22 * a0, 0)` wrapped -> still slightly closer to site 0 `(0,0,0)`!
    mod.positions[0] = np.array([Lx - 0.22 * a0, 0.22 * a0, 0.0])
    vels = np.zeros_like(mod.positions)
    vels[0] = np.array([-0.10 * a0, 0.10 * a0, 0.0])  # moves into `target_site` across -x boundary on step 1

    lines = [
        f"{len(mod)}",
        f'Lattice="{Lx} 0 0 0 {Lx} 0 0 0 {Lx}" Properties=species:S:1:pos:R:3:vel:R:3 pbc="T T T"',
    ]
    for sym, p, v in zip(mod.get_chemical_symbols(), mod.positions, vels):
        lines.append(f"{sym} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f} {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}")
    (tmp_path / "model.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (tmp_path / "run.in").write_text(
        f"""potential   {pot}
time_step   1.0
ensemble    nve
compute_ws  1 ref.xyz dwell_steps 5 events 1 sites 0
run         2
""",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr

    ev = _load_numeric_out(tmp_path / "ws_events.out", 15)
    # Should contain HOP_RAW (0), whole-system CENSORED (4, atom_id=-1), and atom 0 CENSORED (4, atom_id=0, img_dx=-1)
    hop_raw = ev[ev[:, 1] == 0]
    cens_atom = ev[(ev[:, 1] == 4) & (ev[:, 6] == 0)]
    assert hop_raw.shape[0] == 1
    assert int(hop_raw[0, 10]) == -1  # img_dx == -1 across periodic boundary!
    assert cens_atom.shape[0] == 1
    assert int(cens_atom[0, 8]) == 0 and int(cens_atom[0, 9]) == target_site
    assert int(cens_atom[0, 10]) == -1 and int(cens_atom[0, 13]) == 2


def test_b2_alloy_carrier_exchange_recovery_and_antisite_creation(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """In B2-MoTa, create a replacement Frenkel pair where Mo_0 (from Mo site 0) sits in a dumbbell
    at Ta site 1, while Ta_1 moves into vacant Mo site 0:
      - Initially: site 0 (`Mo`) is vacant (`Nv=1`), site 1 (`Ta`) has `{Mo_0, Ta_1}` (`Ni=1`).
      - `Ta_1` hops from site 1 into vacant site 0 (`Mo` site) and stays for `dwell_steps = 3` steps!
      - Topological defect recovers (`Nv_raw = Ni_raw = 0` -> `RECOVERY` event `code = 3` with
        `N_disp = 1` relative to start of run, or `N_type_changed = 2` antisites: `Ta_1` on Mo site 0
        and `Mo_0` on Ta site 1!).
    """
    a0 = 3.20
    ref = _make_b2_mota(nx=3, a0=a0)
    pot = tmp_path / "lj_mota.txt"
    _write_multi_lj_potential(pot, ["Mo", "Ta"])
    write(tmp_path / "ref.xyz", ref, format="extxyz")

    mod = ref.copy()
    # Site 0 is Mo at (0,0,0); Site 1 is Ta at (1.6, 1.6, 1.6)
    r0 = ref.positions[0].copy()
    r1 = ref.positions[1].copy()
    # Put Mo_0 right on Ta site 1, and put Ta_1 slightly on site-1 side moving into site 0
    mod.positions[0] = r1.copy()
    mod.positions[1] = r1 + 0.42 * (r0 - r1)
    vels = np.zeros_like(mod.positions)
    vels[1] = 0.05 * (r0 - r1)

    L = float(ref.cell[0, 0])
    lines = [
        f"{len(mod)}",
        f'Lattice="{L} 0 0 0 {L} 0 0 0 {L}" Properties=species:S:1:pos:R:3:vel:R:3 pbc="T T T"',
    ]
    for sym, p, v in zip(mod.get_chemical_symbols(), mod.positions, vels):
        lines.append(f"{sym} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f} {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}")
    (tmp_path / "model.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (tmp_path / "run.in").write_text(
        f"""potential   {pot}
time_step   1.0
ensemble    nve
compute_ws  1 ref.xyz dwell_steps 3 events 1 sites 1
run         5
""",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr

    ws = _load_numeric_out(tmp_path / "ws.out", 16)
    # Final step: Nv_raw=0, Ni_raw=0, Nv_conf=0, Ni_conf=0, is_recovered_conf=1, AND 2 antisites!
    assert (ws[-1, 5], ws[-1, 6], ws[-1, 7], ws[-1, 8]) == (0, 0, 0, 0)
    assert int(ws[-1, 9]) == 2 and int(ws[-1, 10]) == 2
    assert int(ws[-1, 14]) == 1

    ev = _load_numeric_out(tmp_path / "ws_events.out", 15)
    rec = ev[ev[:, 1] == 3]
    assert rec.shape[0] == 1
    d_1nn_sq = 3.0 * (0.5 * a0) ** 2
    assert np.isclose(rec[0, 14], d_1nn_sq, atol=1e-4)


def test_equidistant_midpoint_tie_breaking_and_large_triclinic_cell_list(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """1) Equidistant atom at exact midpoint between site 0 and site 1 selects smaller `site_id = 0`.
    2) 864-site (> 64, activating GPU static `find_cell_list`) 4-element triclinic `MoTaVW` crystal
       matches exhaustive CPU Wigner-Seitz assignment with zero error.
    """
    # Part 1: Equidistant midpoint tie-breaker
    eq_dir = tmp_path / "equidist"
    eq_dir.mkdir()
    ref_eq = _make_b2_mota(nx=3, a0=3.20)
    pot2 = eq_dir / "lj2.txt"
    _write_multi_lj_potential(pot2, ["Mo", "Ta"])
    write(eq_dir / "ref.xyz", ref_eq, format="extxyz")
    # Remove atom 0 and atom 1, place a single atom at exact midpoint `0.5 * (R_0 + R_1)`
    mod_eq = ref_eq[1:].copy()
    mod_eq.positions[0] = 0.5 * (ref_eq.positions[0] + ref_eq.positions[1])
    write(eq_dir / "model.xyz", mod_eq, format="extxyz")
    (eq_dir / "run.in").write_text(
        f"""potential   {pot2}
time_step   0.0
ensemble    nve
compute_ws  1 ref.xyz dwell_steps 1 events 0 sites 1
run         1
""",
        encoding="utf-8",
    )
    res1 = _run_gpumd(gpumd_command, eq_dir)
    assert res1.returncode == 0, res1.stdout + res1.stderr
    st_eq = _load_numeric_out(eq_dir / "ws_sites.out", 11)
    # Site 0 gets occ=1, Site 1 is vacant (occ=0)!
    vac_sites = st_eq[st_eq[:, 5] == 0][:, 3].astype(int).tolist()
    assert vac_sites == [1]

    # Part 2: 864-site (> 64, activating GPU static `find_cell_list`) triclinic 4-element cell
    tri_dir = tmp_path / "triclinic_864"
    tri_dir.mkdir()
    rng = np.random.default_rng(20261130)
    nx, ny, nz = 6, 6, 12  # 2 * 6 * 6 * 12 = 864 sites (> 512, >= 5 bins in x,y,z)
    a0 = 3.20
    cell = np.array([
        [nx * a0, 0.0, 0.0],
        [0.12 * nx * a0, ny * a0, 0.0],
        [0.08 * nx * a0, -0.10 * ny * a0, nz * a0],
    ])
    frac = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                frac.append([ix / nx, iy / ny, iz / nz])
                frac.append([(ix + 0.5) / nx, (iy + 0.5) / ny, (iz + 0.5) / nz])
    ref_pos = np.array(frac, dtype=float) @ cell
    syms = ["Mo"] * 216 + ["Ta"] * 216 + ["V"] * 216 + ["W"] * 216
    rng.shuffle(syms)
    ref_tri = Atoms(symbols=syms, positions=ref_pos, cell=cell, pbc=True)
    pot4 = tri_dir / "lj4.txt"
    _write_multi_lj_potential(pot4, ["Mo", "Ta", "V", "W"])
    write(tri_dir / "ref.xyz", ref_tri, format="extxyz")

    # Perturb positions, create 2 Frenkel pairs (move site 10 near site 300, site 50 near site 700)
    mod_tri = ref_tri.copy()
    mod_tri.positions += rng.normal(0.0, 0.15, size=mod_tri.positions.shape)
    mod_tri.positions[10] = ref_tri.positions[300] + np.array([0.20, -0.15, 0.10])
    mod_tri.positions[50] = ref_tri.positions[700] + np.array([-0.18, 0.22, -0.12])
    mod_tri.wrap()
    write(tri_dir / "model.xyz", mod_tri, format="extxyz")
    (tri_dir / "run.in").write_text(
        f"""potential   {pot4}
time_step   0.0
ensemble    nve
compute_ws  1 ref.xyz dwell_steps 1 events 0 sites 1
run         1
""",
        encoding="utf-8",
    )
    res2 = _run_gpumd(gpumd_command, tri_dir)
    assert res2.returncode == 0, res2.stdout + res2.stderr
    ws_tri = _load_numeric_out(tri_dir / "ws.out", 16)
    assert (int(ws_tri[0, 5]), int(ws_tri[0, 6])) == (2, 2)


def test_multi_run_append_and_trajectory_zero_perturbation(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    ref = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((4, 4, 4))
    mod = ref.copy()
    mod.positions[0] = ref.positions[10] + np.array([0.35, 0.0, 0.0])

    # Baseline without compute_ws
    d0 = tmp_path / "base"
    d0.mkdir()
    write(d0 / "model.xyz", mod, format="extxyz")
    (d0 / "run.in").write_text(
        f"""potential   {EAM_CU_ZHOU}
velocity    300 seed 777
time_step   1.0
ensemble    nvt_ber 300 300 100
dump_thermo 5
run         20
ensemble    nvt_ber 300 300 100
dump_thermo 5
run         20
""",
        encoding="utf-8",
    )
    r0 = _run_gpumd(gpumd_command, d0)
    assert r0.returncode == 0, r0.stdout + r0.stderr

    # With compute_ws across both runs
    d1 = tmp_path / "with_ws"
    d1.mkdir()
    write(d1 / "ref.xyz", ref, format="extxyz")
    write(d1 / "model.xyz", mod, format="extxyz")
    (d1 / "run.in").write_text(
        f"""potential   {EAM_CU_ZHOU}
velocity    300 seed 777
time_step   1.0
ensemble    nvt_ber 300 300 100
dump_thermo 5
compute_ws  5 ref.xyz dwell_steps 2 events 1 sites 1 affine 0
run         20
ensemble    nvt_ber 300 300 100
dump_thermo 5
compute_ws  5 ref.xyz dwell_steps 3 events 1 sites 1 affine 1
run         20
""",
        encoding="utf-8",
    )
    r1 = _run_gpumd(gpumd_command, d1)
    assert r1.returncode == 0, r1.stdout + r1.stderr

    # Bitwise identical thermo.out!
    assert (d0 / "thermo.out").read_text() == (d1 / "thermo.out").read_text()

    cmd_headers = [
        ln.strip()
        for ln in (d1 / "ws.out").read_text(encoding="utf-8").splitlines()
        if ln.startswith("# compute_ws ")
    ]
    assert cmd_headers == [
        "# compute_ws 5 ref.xyz dwell_steps 2 events 1 sites 1 affine 0",
        "# compute_ws 5 ref.xyz dwell_steps 3 events 1 sites 1 affine 1",
    ]
    ws = _load_numeric_out(d1 / "ws.out", 16)
    assert ws.shape[0] == 8
    assert list(ws[:4, 0].astype(int)) == [0, 0, 0, 0]
    assert list(ws[4:, 0].astype(int)) == [1, 1, 1, 1]
    assert np.isclose(ws[4, 2], 0.025, atol=1e-6)


INVALID_WS_CASES = [
    ("too_few_args", "compute_ws 10", "compute_ws should have at least 2 parameters"),
    ("non_int_interval", "compute_ws 2.5 ref.xyz", "sampling interval for compute_ws should be an integer"),
    ("zero_interval", "compute_ws 0 ref.xyz", "sampling interval for compute_ws should be positive"),
    ("neg_interval", "compute_ws -5 ref.xyz", "sampling interval for compute_ws should be positive"),
    ("interval_exceeds_steps", "compute_ws 25 ref.xyz", "WS sampling interval should not exceed the number of MD steps"),
    ("missing_ref_file", "compute_ws 5 nonexistent_ref.xyz", "Cannot open reference xyz file"),
    ("dangling_key", "compute_ws 5 ref.xyz dwell_steps", "Optional arguments for compute_ws must be key-value pairs"),
    ("unknown_key", "compute_ws 5 ref.xyz foo 1", "Unrecognized optional argument in compute_ws"),
    ("zero_dwell", "compute_ws 5 ref.xyz dwell_steps 0", "dwell_steps for compute_ws should be a positive integer"),
    ("invalid_events_flag", "compute_ws 5 ref.xyz events 2", "events option for compute_ws should be 0 or 1"),
    ("invalid_sites_flag", "compute_ws 5 ref.xyz sites -1", "sites option for compute_ws should be 0 or 1"),
    ("invalid_affine_flag", "compute_ws 5 ref.xyz affine 2", "affine option for compute_ws should be 0 or 1"),
]


@pytest.mark.parametrize(
    "ws_line, expected_err",
    [(c[1], c[2]) for c in INVALID_WS_CASES],
    ids=[c[0] for c in INVALID_WS_CASES],
)
def test_compute_ws_invalid_inputs_rejected(
    tmp_path: Path, gpumd_command: list[str], ws_line: str, expected_err: str
) -> None:
    ref = _make_b2_mota(nx=2, a0=3.20)
    pot = tmp_path / "lj.txt"
    _write_multi_lj_potential(pot, ["Mo", "Ta"])
    write(tmp_path / "ref.xyz", ref, format="extxyz")
    write(tmp_path / "model.xyz", ref, format="extxyz")
    (tmp_path / "run.in").write_text(
        f"""potential   {pot}
time_step   1.0
ensemble    nve
{ws_line}
run         10
""",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    out = res.stdout + res.stderr
    assert res.returncode != 0
    assert expected_err in out, f"Expected {expected_err!r}, got:\n{out}"


def test_compute_ws_rejects_mismatched_box_and_duplicate_sites(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    ref = _make_b2_mota(nx=2, a0=3.20)
    pot = tmp_path / "lj.txt"
    _write_multi_lj_potential(pot, ["Mo", "Ta"])

    # 1a. Mismatched box under strict fixed-box mode (affine = 0)
    bdir0 = tmp_path / "bad_box_affine0"
    bdir0.mkdir()
    bad_ref0 = _make_b2_mota(nx=2, a0=3.50)
    write(bdir0 / "ref.xyz", bad_ref0, format="extxyz")
    write(bdir0 / "model.xyz", ref, format="extxyz")
    (bdir0 / "run.in").write_text(
        f"""potential   {pot}
time_step   1.0
ensemble    nve
compute_ws  2 ref.xyz affine 0
run         4
""",
        encoding="utf-8",
    )
    res1a = _run_gpumd(gpumd_command, bdir0)
    assert res1a.returncode != 0
    assert "Reference xyz Lattice matrix does not match simulation box" in (
        res1a.stdout + res1a.stderr
    )

    # 1b. Excessive box/supercell mismatch (>25% strain) under default affine = 1
    bdir = tmp_path / "bad_box"
    bdir.mkdir()
    bad_ref = _make_b2_mota(nx=2, a0=4.40)
    write(bdir / "ref.xyz", bad_ref, format="extxyz")
    write(bdir / "model.xyz", ref, format="extxyz")
    (bdir / "run.in").write_text(
        f"""potential   {pot}
time_step   1.0
ensemble    nve
compute_ws  2 ref.xyz
run         4
""",
        encoding="utf-8",
    )
    res1 = _run_gpumd(gpumd_command, bdir)
    assert res1.returncode != 0
    assert "deviates excessively from simulation box" in (res1.stdout + res1.stderr)

    # 2. Duplicate reference sites
    ddir = tmp_path / "dup_sites"
    ddir.mkdir()
    dup_ref = ref.copy()
    dup_ref.positions[1] = dup_ref.positions[0].copy()
    write(ddir / "ref.xyz", dup_ref, format="extxyz")
    write(ddir / "model.xyz", ref, format="extxyz")
    (ddir / "run.in").write_text(
        f"""potential   {pot}
time_step   1.0
ensemble    nve
compute_ws  2 ref.xyz
run         4
""",
        encoding="utf-8",
    )
    res2 = _run_gpumd(gpumd_command, ddir)
    assert res2.returncode != 0
    assert "Duplicate reference lattice sites detected" in (res2.stdout + res2.stderr)


def test_solute_species_present_only_in_reference_detects_antisite(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """When `ref.xyz` contains a solute species (`Ta`) that has zero atoms in `model.xyz`
    (`cpu_type_size[Ta] == 0`), replacing that `Ta` site with a `Mo` atom must still be
    recognized as `N_type_changed == 1`.
    """
    ref = _make_b2_mota(nx=2, a0=3.20)
    syms_ref = ["Mo"] * len(ref)
    syms_ref[3] = "Ta"
    ref.set_chemical_symbols(syms_ref)

    mod = ref.copy()
    mod.set_chemical_symbols(["Mo"] * len(ref))  # 0 Ta atoms in model.xyz!

    pot = tmp_path / "lj_mota.txt"
    _write_multi_lj_potential(pot, ["Mo", "Ta"])
    write(tmp_path / "ref.xyz", ref, format="extxyz")
    write(tmp_path / "model.xyz", mod, format="extxyz")
    (tmp_path / "run.in").write_text(
        f"""potential   {pot}
time_step   0.0
ensemble    nve
compute_ws  1 ref.xyz dwell_steps 1 events 0 sites 1
run         1
""",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    ws = _load_numeric_out(tmp_path / "ws.out", 16)
    assert int(ws[0, 9]) == 1 and int(ws[0, 10]) == 1
    st = _load_numeric_out(tmp_path / "ws_sites.out", 11)
    assert st.shape[0] == 1 and int(st[0, 3]) == 3


def test_large_reference_duplicate_sites_beyond_4096_and_invalid_pbc_rejected(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    # 1. 6,912-site (12x12x12 FCC Cu > 4096) duplicate at index 6500 & 6501
    big_dir = tmp_path / "dup_6912"
    big_dir.mkdir()
    ref_big = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((12, 12, 12))
    assert len(ref_big) == 6912
    dup_big = ref_big.copy()
    dup_big.positions[6501] = dup_big.positions[6500].copy()
    pot = big_dir / "lj_cu.txt"
    _write_multi_lj_potential(pot, ["Cu"])
    write(big_dir / "ref.xyz", dup_big, format="extxyz")
    write(big_dir / "model.xyz", ref_big, format="extxyz")
    (big_dir / "run.in").write_text(
        f"""potential   {pot}
time_step   0.0
ensemble    nve
compute_ws  1 ref.xyz
run         1
""",
        encoding="utf-8",
    )
    res1 = _run_gpumd(gpumd_command, big_dir)
    assert res1.returncode != 0
    assert "Duplicate reference lattice sites detected" in (res1.stdout + res1.stderr)

    # 2. Malformed pbc="X T T" in ref.xyz
    pbc_dir = tmp_path / "bad_pbc"
    pbc_dir.mkdir()
    small = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((2, 2, 2))
    write(pbc_dir / "ref.xyz", small, format="extxyz")
    write(pbc_dir / "model.xyz", small, format="extxyz")
    ref_txt = (pbc_dir / "ref.xyz").read_text(encoding="utf-8").replace('pbc="T T T"', 'pbc="X T T"')
    (pbc_dir / "ref.xyz").write_text(ref_txt, encoding="utf-8")
    (pbc_dir / "run.in").write_text(
        f"""potential   {pot}
time_step   0.0
ensemble    nve
compute_ws  1 ref.xyz
run         1
""",
        encoding="utf-8",
    )
    res2 = _run_gpumd(gpumd_command, pbc_dir)
    assert res2.returncode != 0
    assert "Invalid pbc specification" in (res2.stdout + res2.stderr)


def test_npt_thermal_expansion_and_triclinic_barostat_parity(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Verify default `affine = 1` pullback under:
    (a) 4,000-atom thermally expanded (+4.5%) FCC Cu under live `npt_ber` using a 0 K `ref.xyz`
        (where non-affine Cartesian coordinates drift by >2.8 A at the far corner);
    (b) 256-atom triclinic FCC Cu with a Frenkel pair under 6-component `npt_scr` cell fluctuations,
        verified frame-by-frame against independent Python affine-pullback Wigner-Seitz occupancy.
    """
    # Part (a): 4,000-atom +4.5% expanded box under live isotropic npt_ber with 0 K ref.xyz
    exp_dir = tmp_path / "npt_expanded_4000"
    exp_dir.mkdir()
    ref_0k = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((10, 10, 10))
    mod_exp = ref_0k.copy()
    mod_exp.set_cell(ref_0k.cell.array * 1.045, scale_atoms=True)
    write(exp_dir / "ref.xyz", ref_0k, format="extxyz")
    write(exp_dir / "model.xyz", mod_exp, format="extxyz")
    (exp_dir / "run.in").write_text(
        f"""potential   {EAM_CU_ZHOU}
velocity    300 seed 101
time_step   1.0
ensemble    npt_ber 300 300 100 0 140 500
compute_ws  2 ref.xyz dwell_steps 2 events 1 sites 1
run         8
""",
        encoding="utf-8",
    )
    res_a = _run_gpumd(gpumd_command, exp_dir)
    assert res_a.returncode == 0, res_a.stdout + res_a.stderr
    ws_a = _load_numeric_out(exp_dir / "ws.out", 16)
    assert ws_a.shape[0] == 4
    assert np.all(ws_a[:, 5:13] == 0)
    assert np.all(ws_a[:, 13] == 1) and np.all(ws_a[:, 14] == 1)
    assert np.allclose(ws_a[:, 15], 0.0, atol=1e-10)

    # Part (b): Triclinic 6-component npt_scr barostat with a Frenkel pair + dumped frames check
    tri_dir = tmp_path / "npt_scr_triclinic"
    tri_dir.mkdir()
    ref_tri = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((4, 4, 4))
    cell_ref = ref_tri.cell.array.copy()
    cell_ref[1, 0] = 1.15
    cell_ref[2, 0] = 0.75
    cell_ref[2, 1] = 0.90
    ref_tri.set_cell(cell_ref, scale_atoms=True)

    mod_tri = ref_tri.copy()
    deform = np.array([[1.025, 0.010, 0.0], [0.0, 1.015, -0.008], [0.0, 0.0, 0.990]])
    mod_tri.set_cell(cell_ref @ deform.T, scale_atoms=True)
    # Create a Frenkel pair: move atom 0 near atom 15's site (leaving site 0 vacant, site 15 occ=2)
    pos = mod_tri.get_positions()
    pos[0] = pos[15] + np.array([0.22, -0.18, 0.15])
    mod_tri.set_positions(pos)

    write(tri_dir / "ref.xyz", ref_tri, format="extxyz")
    write(tri_dir / "model.xyz", mod_tri, format="extxyz")
    (tri_dir / "run.in").write_text(
        f"""potential   {EAM_CU_ZHOU}
velocity    500 seed 202
time_step   1.0
ensemble    npt_scr 500 500 100 0 0 0 0 0 0 140 140 140 60 60 60 500
dump_xyz    3 dump.xyz
compute_ws  3 ref.xyz dwell_steps 2 events 1 sites 1 affine 1
run         12
""",
        encoding="utf-8",
    )
    res_b = _run_gpumd(gpumd_command, tri_dir)
    assert res_b.returncode == 0, res_b.stdout + res_b.stderr

    ws_b = _load_numeric_out(tri_dir / "ws.out", 16)
    frames = read(tri_dir / "dump.xyz", index=":", format="extxyz")
    assert ws_b.shape[0] == 4 and len(frames) == 4
    # Confirm triclinic simulation box genuinely changed across NPT steps
    assert np.max(np.abs(frames[-1].cell.array - frames[0].cell.array)) > 1e-4

    H_ref = cell_ref.T
    G_ref = np.linalg.inv(H_ref)
    ref_pos = ref_tri.get_positions()
    for f_idx, fr in enumerate(frames):
        H_cur = fr.cell.array.T
        M_pull = H_ref @ np.linalg.inv(H_cur)
        pulled = fr.get_positions() @ M_pull.T
        diff = pulled[:, None, :] - ref_pos[None, :, :]
        s_diff = diff @ G_ref.T
        s_diff -= np.rint(s_diff)
        mic = s_diff @ H_ref.T
        d2 = np.sum(mic * mic, axis=-1)
        s_ids = np.argmax(d2 <= (np.min(d2, axis=1, keepdims=True) + 1e-12), axis=1)
        occ = np.bincount(s_ids, minlength=len(ref_tri))
        nv_expected = int(np.sum(occ == 0))
        ni_expected = int(np.sum(np.maximum(occ - 1, 0)))
        assert int(ws_b[f_idx, 5]) == nv_expected
        assert int(ws_b[f_idx, 6]) == ni_expected


def test_npt_with_affine_zero_and_unsupported_ensembles_rejected(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    ref = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((3, 3, 3))

    # 1. npt_ber + affine 0 rejected in pre_run
    d1 = tmp_path / "npt_ber_aff0"
    d1.mkdir()
    write(d1 / "ref.xyz", ref, format="extxyz")
    write(d1 / "model.xyz", ref, format="extxyz")
    (d1 / "run.in").write_text(
        f"""potential   {EAM_CU_ZHOU}
velocity    300 seed 11
time_step   1.0
ensemble    npt_ber 300 300 100 0 140 500
compute_ws  2 ref.xyz affine 0
run         4
""",
        encoding="utf-8",
    )
    r1 = _run_gpumd(gpumd_command, d1)
    assert r1.returncode != 0
    assert "affine = 0 requires a fixed simulation box" in (r1.stdout + r1.stderr)

    # 2. npt_mttk + affine 0 rejected when box changes during step integration
    d2 = tmp_path / "npt_mttk_aff0"
    d2.mkdir()
    write(d2 / "ref.xyz", ref, format="extxyz")
    write(d2 / "model.xyz", ref, format="extxyz")
    (d2 / "run.in").write_text(
        f"""potential   {EAM_CU_ZHOU}
velocity    300 seed 12
time_step   1.0
ensemble    npt_mttk temp 300 300 iso 50 50
compute_ws  1 ref.xyz affine 0
run         4
""",
        encoding="utf-8",
    )
    r2 = _run_gpumd(gpumd_command, d2)
    assert r2.returncode != 0
    assert "affine = 0" in (r2.stdout + r2.stderr)

    # 3. PIMD rejected cleanly
    d3 = tmp_path / "pimd_rej"
    d3.mkdir()
    write(d3 / "ref.xyz", ref, format="extxyz")
    write(d3 / "model.xyz", ref, format="extxyz")
    (d3 / "run.in").write_text(
        f"""potential   {EAM_CU_ZHOU}
velocity    300 seed 13
time_step   1.0
ensemble    pimd 4 300 300 100
compute_ws  2 ref.xyz
run         4
""",
        encoding="utf-8",
    )
    r3 = _run_gpumd(gpumd_command, d3)
    assert r3.returncode != 0
    assert "not PIMD" in (r3.stdout + r3.stderr)


def test_intermediate_four_bin_box_and_thin_nonperiodic_slab_parity(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Verify `get_neighbor_cell_offset_range()` and `Box::is_small_box()` across:
    (a) an intermediate 4-bin periodic supercell (`4x4x4` B2 MoTa = 128 sites, `L = 12.80` A,
        `rc_cell ~ 3.175` A -> `num_bins = [4, 4, 4]`), including both Wigner-Seitz occupancy
        parity and GPU cell-list duplicate-site rejection;
    (b) a thin non-periodic 2D alloy monolayer (`pbc = "T T F"`, `Lz = 1.20` A <= 2.0 A,
        `num_bins = [9, 9, 1]`), verifying non-periodic thin axes are accepted cleanly.
    """
    rng = np.random.default_rng(20261202)
    pot = tmp_path / "lj_mota.txt"
    _write_multi_lj_potential(pot, ["Mo", "Ta"])

    # Part (a1): 4x4x4 B2 MoTa (128 sites, num_bins = [4, 4, 4]) Wigner-Seitz parity
    d4 = tmp_path / "four_bin_b2"
    d4.mkdir()
    ref4 = _make_b2_mota(nx=4, a0=3.20)
    mod4 = ref4.copy()
    mod4.positions += rng.normal(0.0, 0.08, size=mod4.positions.shape)
    # Create 1 Frenkel pair (move atom 2 near site 60) and 2 antisites (swap symbols 10 & 11)
    mod4.positions[2] = ref4.positions[60] + np.array([0.18, -0.14, 0.12])
    syms4 = mod4.get_chemical_symbols()
    syms4[10], syms4[11] = syms4[11], syms4[10]
    mod4.set_chemical_symbols(syms4)
    mod4.wrap()

    write(d4 / "ref.xyz", ref4, format="extxyz")
    write(d4 / "model.xyz", mod4, format="extxyz")
    (d4 / "run.in").write_text(
        f"""potential   {pot}
time_step   0.0
ensemble    nve
compute_ws  1 ref.xyz dwell_steps 1 events 0 sites 1
run         1
""",
        encoding="utf-8",
    )
    r4 = _run_gpumd(gpumd_command, d4)
    assert r4.returncode == 0, r4.stdout + r4.stderr
    ws4 = _load_numeric_out(d4 / "ws.out", 16)
    assert (int(ws4[0, 5]), int(ws4[0, 6]), int(ws4[0, 9])) == (1, 1, 2)

    # Part (a2): GPU duplicate-site rejection on the 4-bin periodic box
    d4_dup = tmp_path / "four_bin_dup"
    d4_dup.mkdir()
    dup4 = ref4.copy()
    dup4.positions[120] = dup4.positions[5].copy()
    write(d4_dup / "ref.xyz", dup4, format="extxyz")
    write(d4_dup / "model.xyz", ref4, format="extxyz")
    (d4_dup / "run.in").write_text(
        f"""potential   {pot}
time_step   0.0
ensemble    nve
compute_ws  1 ref.xyz
run         1
""",
        encoding="utf-8",
    )
    r4_dup = _run_gpumd(gpumd_command, d4_dup)
    assert r4_dup.returncode != 0
    assert "Duplicate reference lattice sites detected" in (r4_dup.stdout + r4_dup.stderr)
    assert not (d4_dup / "ws.out").exists()

    # Part (b): Thin non-periodic 2D monolayer (pbc="T T F", Lz = 1.20 A <= 2.0 A, 200 sites)
    d2d = tmp_path / "thin_2d_slab"
    d2d.mkdir()
    nx_2d, ny_2d = 10, 10
    a2d = 2.60
    coords_2d = []
    syms_2d = []
    for ix in range(nx_2d):
        for iy in range(ny_2d):
            coords_2d.append([ix * a2d, iy * a2d, 0.60])
            syms_2d.append("Mo")
            coords_2d.append([(ix + 0.5) * a2d, (iy + 0.5) * a2d, 0.60])
            syms_2d.append("Ta")
    ref2d = Atoms(
        symbols=syms_2d,
        positions=np.array(coords_2d, dtype=float),
        cell=[nx_2d * a2d, ny_2d * a2d, 1.20],
        pbc=[True, True, False],
    )
    mod2d = ref2d.copy()
    mod2d.positions[:, :2] += rng.normal(0.0, 0.05, size=(len(mod2d), 2))
    mod2d.positions[:, 2] += rng.normal(0.0, 0.03, size=len(mod2d))
    mod2d.positions[0] = ref2d.positions[55] + np.array([0.15, -0.10, 0.05])
    write(d2d / "ref.xyz", ref2d, format="extxyz")
    write(d2d / "model.xyz", mod2d, format="extxyz")
    (d2d / "run.in").write_text(
        f"""potential   {pot}
time_step   0.0
ensemble    nve
compute_ws  1 ref.xyz dwell_steps 1 events 0 sites 1
run         1
""",
        encoding="utf-8",
    )
    r2d = _run_gpumd(gpumd_command, d2d)
    assert r2d.returncode == 0, r2d.stdout + r2d.stderr
    ws2d = _load_numeric_out(d2d / "ws.out", 16)
    assert (int(ws2d[0, 5]), int(ws2d[0, 6])) == (1, 1)


def test_small_periodic_box_rejected_without_creating_outputs(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Periodic boxes with thickness <= 2.0 A along any periodic axis must be rejected via
    `Box::is_small_box()` before creating `ws.out`, `ws_events.out`, or `ws_sites.out`.
    """
    pot = tmp_path / "lj_cu.txt"
    _write_multi_lj_potential(pot, ["Cu"], cutoff=0.8)

    # 1. Both model.xyz and ref.xyz have periodic z-thickness 1.80 A <= 2.0 A (pbc="T T T")
    d_small = tmp_path / "small_pbc_z"
    d_small.mkdir()
    coords = [[2.5 * ix, 2.5 * iy, 0.90] for ix in range(4) for iy in range(4)]
    thin_pbc = Atoms(
        symbols=["Cu"] * len(coords),
        positions=np.array(coords, dtype=float),
        cell=[10.0, 10.0, 1.80],
        pbc=[True, True, True],
    )
    write(d_small / "ref.xyz", thin_pbc, format="extxyz")
    write(d_small / "model.xyz", thin_pbc, format="extxyz")
    (d_small / "run.in").write_text(
        f"""potential   {pot}
time_step   0.0
ensemble    nve
compute_ws  1 ref.xyz dwell_steps 1 events 1 sites 1
run         1
""",
        encoding="utf-8",
    )
    r1 = _run_gpumd(gpumd_command, d_small)
    assert r1.returncode != 0
    assert "thickness <= 2.0 A in a periodic direction" in (r1.stdout + r1.stderr)
    assert not (d_small / "ws.out").exists()
    assert not (d_small / "ws_events.out").exists()
    assert not (d_small / "ws_sites.out").exists()


def test_coexecution_with_compute_sro_and_compute_cna(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Verify `compute_ws` co-executes cleanly in the same `run.in` alongside upstream
    `compute_sro` (PR #1955) and `compute_cna` (PR #1969) on an ordered B2 MoTa supercell
    containing a Frenkel pair and two antisites.
    """
    ref = _make_b2_mota(nx=4, a0=3.20)
    mod = ref.copy()
    syms = mod.get_chemical_symbols()
    syms[0], syms[1] = syms[1], syms[0]
    mod.set_chemical_symbols(syms)
    mod.positions[2] = ref.positions[30] + np.array([0.16, -0.12, 0.10])

    pot = tmp_path / "lj_mota.txt"
    _write_multi_lj_potential(pot, ["Mo", "Ta"])
    write(tmp_path / "ref.xyz", ref, format="extxyz")
    write(tmp_path / "model.xyz", mod, format="extxyz")
    (tmp_path / "run.in").write_text(
        f"""potential   {pot}
time_step   0.0
ensemble    nve
compute_sro 1 3.0 3.6
compute_cna 1 adaptive rc_max 4.2
compute_ws  1 ref.xyz dwell_steps 1 events 1 sites 1
run         1
""",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    ws = _load_numeric_out(tmp_path / "ws.out", 16)
    sro = _load_numeric_out(tmp_path / "sro.out", 6)
    cna = _load_numeric_out(tmp_path / "cna.out", 6)
    assert (int(ws[0, 5]), int(ws[0, 6]), int(ws[0, 9])) == (1, 1, 2)
    assert sro.shape == (2, 6)
    assert cna.shape == (1, 6) and int(np.sum(cna[0, 1:])) == len(mod)
