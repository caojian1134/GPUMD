/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

/*-----------------------------------------------------------------------------------------------100
On-the-fly Wigner-Seitz lattice occupancy, site-to-site hop tracking, residence confirmation,
and point-defect recovery measurement

Major contributors:
  Jian Cao: Initial implementation.
--------------------------------------------------------------------------------------------------*/

#include "force/neighbor.cuh"
#include "integrate/integrate.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/read_file.cuh"
#include "wigner_seitz.cuh"
#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace
{
enum EventCode : int {
  EVENT_HOP_RAW = 0,
  EVENT_HOP_CONF = 1,
  EVENT_BACKJUMP = 2,
  EVENT_RECOVERY = 3,
  EVENT_CENSORED = 4,
};

enum SummaryCountIndex : int {
  COUNT_NV_RAW = 0,
  COUNT_NI_RAW = 1,
  COUNT_NV_CONF = 2,
  COUNT_NI_CONF = 3,
  COUNT_TYPE_RAW = 4,
  COUNT_TYPE_CONF = 5,
  COUNT_HOPS_RAW = 6,
  COUNT_HOPS_CONF = 7,
  COUNT_NUM_EVENTS = 8,
  COUNT_NUM_SITES = 9,
  COUNT_REC_NDISP = 10,
  NUM_SUMMARY_COUNTS = 12,
};

enum SummaryFloatIndex : int {
  FLOAT_Q_TOTAL = 0,
  FLOAT_Q_REC = 1,
  NUM_SUMMARY_FLOATS = 4,
};

constexpr int EVENT_INT_STRIDE = 12;
constexpr int EVENT_DBL_STRIDE = 3;
constexpr int SITE_INT_STRIDE = 8;
constexpr int MAX_WS_TYPES = 89;
constexpr long long MIN_CELL_LIMIT = 1LL << 24;
constexpr long long CELLS_PER_SITE_LIMIT = 64;
constexpr double TIE_TOL_D2 = 1.0e-12;
constexpr double MAX_AFFINE_STRAIN = 0.25;
constexpr double MIN_WS_CUTOFF = 1.0;

int g_next_ws_run_id = 0;

void compute_affine_pullback(
  const Box& ref_box,
  const Box& cur_box,
  const int affine,
  const bool is_pre_run,
  bool& use_affine_map,
  double inv_map[9])
{
  Box sim_box = cur_box;
  const double sim_vol = sim_box.get_volume();
  if (!std::isfinite(sim_vol) || sim_vol <= 1.0e-8) {
    PRINT_INPUT_ERROR("Invalid or degenerate simulation box volume in compute_ws.\n");
  }
  if (ref_box.is_small_box(MIN_WS_CUTOFF) || sim_box.is_small_box(MIN_WS_CUTOFF)) {
    PRINT_INPUT_ERROR(
      "The box has a thickness <= 2.0 A in a periodic direction for compute_ws.\n"
      "Please increase the periodic box size.");
  }
  sim_box.get_inverse();

  double max_ref_len = 0.0;
  for (int d = 0; d < 9; ++d) {
    max_ref_len = std::max(max_ref_len, std::abs(ref_box.cpu_h[d]));
  }
  const double scale_len = std::max(1.0, max_ref_len);

  double max_h_diff = 0.0;
  for (int d = 0; d < 9; ++d) {
    max_h_diff = std::max(max_h_diff, std::abs(sim_box.cpu_h[d] - ref_box.cpu_h[d]));
  }

  if (affine == 0) {
    if (max_h_diff > 1.0e-3 * scale_len) {
      if (is_pre_run) {
        PRINT_INPUT_ERROR("Reference xyz Lattice matrix does not match simulation box.\n");
      } else {
        PRINT_INPUT_ERROR(
          "Simulation box changed during compute_ws with affine = 0; "
          "use affine 1 for NPT or variable-cell runs.\n");
      }
    }
    use_affine_map = false;
    inv_map[0] = 1.0;
    inv_map[1] = 0.0;
    inv_map[2] = 0.0;
    inv_map[3] = 0.0;
    inv_map[4] = 1.0;
    inv_map[5] = 0.0;
    inv_map[6] = 0.0;
    inv_map[7] = 0.0;
    inv_map[8] = 1.0;
    return;
  }

  // Deformation gradient F = H_sim * H_ref^{-1}: guard against mismatched supercell multiplicity
  // or non-crystalline cell collapse while allowing thermal expansion, pressure, and shear.
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      double f_rc = 0.0;
      for (int k = 0; k < 3; ++k) {
        f_rc += sim_box.cpu_h[r * 3 + k] * ref_box.cpu_h[9 + k * 3 + c];
      }
      const double target = (r == c) ? 1.0 : 0.0;
      if (!std::isfinite(f_rc) || std::abs(f_rc - target) > MAX_AFFINE_STRAIN) {
        PRINT_INPUT_ERROR(
          "Reference xyz Lattice matrix deviates excessively from simulation box (>25% strain).\n");
      }
    }
  }

  if (max_h_diff <= 1.0e-14 * scale_len) {
    use_affine_map = false;
    inv_map[0] = 1.0;
    inv_map[1] = 0.0;
    inv_map[2] = 0.0;
    inv_map[3] = 0.0;
    inv_map[4] = 1.0;
    inv_map[5] = 0.0;
    inv_map[6] = 0.0;
    inv_map[7] = 0.0;
    inv_map[8] = 1.0;
    return;
  }

  // Pullback matrix M = H_ref * H_sim^{-1} mapping current Cartesian coordinates into ref_box.
  use_affine_map = true;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      double m_rc = 0.0;
      for (int k = 0; k < 3; ++k) {
        m_rc += ref_box.cpu_h[r * 3 + k] * sim_box.cpu_h[9 + k * 3 + c];
      }
      inv_map[r * 3 + c] = m_rc;
    }
  }
}

__device__ __forceinline__ void apply_mic_ws(
  const Box& box,
  double& x12,
  double& y12,
  double& z12)
{
  if (box.is_orthogonal) {
    const double Lx = box.cpu_h[0];
    const double Ly = box.cpu_h[4];
    const double Lz = box.cpu_h[8];
    if (box.pbc_x == 1) {
      if (x12 < -Lx * 0.5 && x12 >= -Lx * 1.5) {
        x12 += Lx;
      } else if (x12 > +Lx * 0.5 && x12 <= +Lx * 1.5) {
        x12 -= Lx;
      } else if (fabs(x12) > Lx * 1.5) {
        x12 -= nearbyint(x12 / Lx) * Lx;
      }
    }
    if (box.pbc_y == 1) {
      if (y12 < -Ly * 0.5 && y12 >= -Ly * 1.5) {
        y12 += Ly;
      } else if (y12 > +Ly * 0.5 && y12 <= +Ly * 1.5) {
        y12 -= Ly;
      } else if (fabs(y12) > Ly * 1.5) {
        y12 -= nearbyint(y12 / Ly) * Ly;
      }
    }
    if (box.pbc_z == 1) {
      if (z12 < -Lz * 0.5 && z12 >= -Lz * 1.5) {
        z12 += Lz;
      } else if (z12 > +Lz * 0.5 && z12 <= +Lz * 1.5) {
        z12 -= Lz;
      } else if (fabs(z12) > Lz * 1.5) {
        z12 -= nearbyint(z12 / Lz) * Lz;
      }
    }
  } else {
    apply_mic(box, x12, y12, z12);
  }
}

__device__ __forceinline__ void unwrapped_site_pos(
  const Box& box,
  const double* __restrict__ ref_x,
  const double* __restrict__ ref_y,
  const double* __restrict__ ref_z,
  const int site_id,
  const int mx,
  const int my,
  const int mz,
  double& rx,
  double& ry,
  double& rz)
{
  rx = ref_x[site_id] + box.cpu_h[0] * mx + box.cpu_h[1] * my + box.cpu_h[2] * mz;
  ry = ref_y[site_id] + box.cpu_h[3] * mx + box.cpu_h[4] * my + box.cpu_h[5] * mz;
  rz = ref_z[site_id] + box.cpu_h[6] * mx + box.cpu_h[7] * my + box.cpu_h[8] * mz;
}

__device__ __forceinline__ void update_best_site(
  const int s,
  const double dx,
  const double dy,
  const double dz,
  int& best_s,
  double& best_d2,
  double& best_dx,
  double& best_dy,
  double& best_dz)
{
  const double d2 = dx * dx + dy * dy + dz * dz;
  if (best_s < 0 || d2 < best_d2 - TIE_TOL_D2) {
    best_d2 = d2;
    best_s = s;
    best_dx = dx;
    best_dy = dy;
    best_dz = dz;
  } else if (fabs(d2 - best_d2) <= TIE_TOL_D2 && s < best_s) {
    if (d2 < best_d2) {
      best_d2 = d2;
    }
    best_s = s;
    best_dx = dx;
    best_dy = dy;
    best_dz = dz;
  }
}

__global__ void gpu_assign_nearest_sites(
  const int N_atoms,
  const int N_sites,
  const Box ref_box,
  const bool use_affine_map,
  const double m00,
  const double m01,
  const double m02,
  const double m10,
  const double m11,
  const double m12,
  const double m20,
  const double m21,
  const double m22,
  const bool use_cell_list,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const double safe_rc_sq,
  const double* __restrict__ ref_x,
  const double* __restrict__ ref_y,
  const double* __restrict__ ref_z,
  const double* __restrict__ pos_x,
  const double* __restrict__ pos_y,
  const double* __restrict__ pos_z,
  const double* __restrict__ unwrap_x,
  const double* __restrict__ unwrap_y,
  const double* __restrict__ unwrap_z,
  int* raw_site,
  int* raw_img)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N_atoms) {
    return;
  }

  const double px = pos_x[i];
  const double py = pos_y[i];
  const double pz = pos_z[i];
  const double ux_in = unwrap_x[i];
  const double uy_in = unwrap_y[i];
  const double uz_in = unwrap_z[i];

  double x = px;
  double y = py;
  double z = pz;
  double ux = ux_in;
  double uy = uy_in;
  double uz = uz_in;

  if (use_affine_map) {
    x = m00 * px + m01 * py + m02 * pz;
    y = m10 * px + m11 * py + m12 * pz;
    z = m20 * px + m21 * py + m22 * pz;
    ux = m00 * ux_in + m01 * uy_in + m02 * uz_in;
    uy = m10 * ux_in + m11 * uy_in + m12 * uz_in;
    uz = m20 * ux_in + m21 * uy_in + m22 * uz_in;
  }

  int best_s = -1;
  double best_d2 = 0.0;
  double best_dx = 0.0;
  double best_dy = 0.0;
  double best_dz = 0.0;

  if (use_cell_list) {
    int cell_id = 0;
    int cx = 0;
    int cy = 0;
    int cz = 0;
    find_cell_id(ref_box, x, y, z, rc_inv, nx, ny, nz, cx, cy, cz, cell_id);

    int z_begin, z_end;
    int y_begin, y_end;
    int x_begin, x_end;
    get_neighbor_cell_offset_range(ref_box.pbc_z, nz, z_begin, z_end);
    get_neighbor_cell_offset_range(ref_box.pbc_y, ny, y_begin, y_end);
    get_neighbor_cell_offset_range(ref_box.pbc_x, nx, x_begin, x_end);

    for (int kz = z_begin; kz < z_end; ++kz) {
      for (int jy = y_begin; jy < y_end; ++jy) {
        for (int ix = x_begin; ix < x_end; ++ix) {
          int ncell = cell_id + kz * nx * ny + jy * nx + ix;
          if (cx + ix < 0)
            ncell += nx;
          if (cx + ix >= nx)
            ncell -= nx;
          if (cy + jy < 0)
            ncell += ny * nx;
          if (cy + jy >= ny)
            ncell -= ny * nx;
          if (cz + kz < 0)
            ncell += nz * ny * nx;
          if (cz + kz >= nz)
            ncell -= nz * ny * nx;

          const int count = cell_counts[ncell];
          const int start = cell_count_sum[ncell];
          for (int m = 0; m < count; ++m) {
            const int s = cell_contents[start + m];
            double dx = x - ref_x[s];
            double dy = y - ref_y[s];
            double dz = z - ref_z[s];
            apply_mic_ws(ref_box, dx, dy, dz);
            update_best_site(s, dx, dy, dz, best_s, best_d2, best_dx, best_dy, best_dz);
          }
        }
      }
    }
  }

  // Exact completeness guarantee: fallback to full reference scan when cell-list is disabled
  // or when the nearest site in the local cell neighborhood exceeds the guaranteed cell radius.
  if (!use_cell_list || best_s < 0 || best_d2 > safe_rc_sq) {
    best_s = -1;
    for (int s = 0; s < N_sites; ++s) {
      double dx = x - ref_x[s];
      double dy = y - ref_y[s];
      double dz = z - ref_z[s];
      apply_mic_ws(ref_box, dx, dy, dz);
      update_best_site(s, dx, dy, dz, best_s, best_d2, best_dx, best_dy, best_dz);
    }
  }

  const double dlx = ux - best_dx - ref_x[best_s];
  const double dly = uy - best_dy - ref_y[best_s];
  const double dlz = uz - best_dz - ref_z[best_s];

  const int mx = ref_box.pbc_x
                   ? static_cast<int>(llround(
                       ref_box.cpu_h[9] * dlx + ref_box.cpu_h[10] * dly + ref_box.cpu_h[11] * dlz))
                   : 0;
  const int my = ref_box.pbc_y
                   ? static_cast<int>(llround(
                       ref_box.cpu_h[12] * dlx + ref_box.cpu_h[13] * dly + ref_box.cpu_h[14] * dlz))
                   : 0;
  const int mz = ref_box.pbc_z
                   ? static_cast<int>(llround(
                       ref_box.cpu_h[15] * dlx + ref_box.cpu_h[16] * dly + ref_box.cpu_h[17] * dlz))
                   : 0;

  raw_site[i] = best_s;
  raw_img[i * 3 + 0] = mx;
  raw_img[i * 3 + 1] = my;
  raw_img[i * 3 + 2] = mz;
}

__global__ void gpu_init_ws_baseline(
  const int N_atoms,
  const int* __restrict__ raw_site,
  const int* __restrict__ raw_img,
  int* init_site,
  int* init_img,
  int* prev_raw_site,
  int* prev_raw_img,
  int* conf_site,
  int* conf_img,
  int* cand_site,
  int* cand_img,
  int* cand_count,
  int* cand_start_step,
  double* cand_start_time,
  int* pre_rec_site,
  int* pre_rec_img,
  int* site_occ_raw)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N_atoms) {
    return;
  }
  const int s = raw_site[i];
  const int mx = raw_img[i * 3 + 0];
  const int my = raw_img[i * 3 + 1];
  const int mz = raw_img[i * 3 + 2];

  init_site[i] = s;
  prev_raw_site[i] = s;
  conf_site[i] = s;
  cand_site[i] = s;
  pre_rec_site[i] = s;

  for (int d = 0; d < 3; ++d) {
    const int val = (d == 0) ? mx : ((d == 1) ? my : mz);
    init_img[i * 3 + d] = val;
    prev_raw_img[i * 3 + d] = val;
    conf_img[i * 3 + d] = val;
    cand_img[i * 3 + d] = val;
    pre_rec_img[i * 3 + d] = val;
  }

  cand_count[i] = 0;
  cand_start_step[i] = 0;
  cand_start_time[i] = 0.0;
  atomicAdd(&site_occ_raw[s], 1);
}

__global__ void gpu_fill_int(const int N, const int val, int* arr)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    arr[i] = val;
  }
}

__device__ __forceinline__ void emit_gpu_event(
  int* summary_counts,
  int* event_int,
  double* event_dbl,
  const int max_events,
  const int phase,
  const int event_code,
  const int step_start,
  const int step_confirm,
  const double time_start_ps,
  const double time_confirm_ps,
  const int atom_id,
  const int atom_type,
  const int from_site,
  const int to_site,
  const int img_dx,
  const int img_dy,
  const int img_dz,
  const int n_disp,
  const double q_event)
{
  const int idx = atomicAdd(&summary_counts[COUNT_NUM_EVENTS], 1);
  if (idx < max_events) {
    int* base_i = event_int + idx * EVENT_INT_STRIDE;
    base_i[0] = phase;
    base_i[1] = event_code;
    base_i[2] = step_start;
    base_i[3] = step_confirm;
    base_i[4] = atom_id;
    base_i[5] = atom_type;
    base_i[6] = from_site;
    base_i[7] = to_site;
    base_i[8] = img_dx;
    base_i[9] = img_dy;
    base_i[10] = img_dz;
    base_i[11] = n_disp;

    double* base_d = event_dbl + idx * EVENT_DBL_STRIDE;
    base_d[0] = time_start_ps;
    base_d[1] = time_confirm_ps;
    base_d[2] = q_event;
  }
}

__global__ void gpu_update_ws_atoms(
  const int N_atoms,
  const Box ref_box,
  const int dwell_steps,
  const int output_events,
  const int max_events,
  const int prev_step,
  const int curr_step,
  const double prev_time_ps,
  const double curr_time_ps,
  const double run_start_time_ps,
  const int* __restrict__ global_to_active,
  const int* __restrict__ atom_type_raw,
  const double* __restrict__ ref_x,
  const double* __restrict__ ref_y,
  const double* __restrict__ ref_z,
  const int* __restrict__ init_site,
  const int* __restrict__ init_img,
  const int* __restrict__ raw_site,
  const int* __restrict__ raw_img,
  const int* __restrict__ prev_raw_site,
  const int* __restrict__ prev_raw_img,
  int* conf_site,
  int* conf_img,
  int* cand_site,
  int* cand_img,
  int* cand_count,
  int* cand_start_step,
  double* cand_start_time,
  int* last_atom_type,
  int* site_occ_raw,
  int* site_occ_conf,
  int* site_first_raw,
  int* site_first_conf,
  int* summary_counts,
  double* summary_floats,
  int* event_int,
  double* event_dbl)
{
  __shared__ int s_hops_raw;
  __shared__ int s_hops_conf;
  __shared__ double s_q_total[256];

  if (threadIdx.x == 0) {
    s_hops_raw = 0;
    s_hops_conf = 0;
  }
  s_q_total[threadIdx.x] = 0.0;
  __syncthreads();

  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N_atoms) {
    const int t_glob = atom_type_raw[i];
    const int a_type = (t_glob >= 0 && t_glob < MAX_WS_TYPES) ? global_to_active[t_glob] : -1;
    last_atom_type[i] = a_type;

    const int s_raw = raw_site[i];
    const int mx_raw = raw_img[i * 3 + 0];
    const int my_raw = raw_img[i * 3 + 1];
    const int mz_raw = raw_img[i * 3 + 2];

    const int s_prev = prev_raw_site[i];
    const int mx_prev = prev_raw_img[i * 3 + 0];
    const int my_prev = prev_raw_img[i * 3 + 1];
    const int mz_prev = prev_raw_img[i * 3 + 2];

    double rx_raw = 0.0, ry_raw = 0.0, rz_raw = 0.0;
    unwrapped_site_pos(
      ref_box, ref_x, ref_y, ref_z, s_raw, mx_raw, my_raw, mz_raw, rx_raw, ry_raw, rz_raw);

    double rx_init = 0.0, ry_init = 0.0, rz_init = 0.0;
    unwrapped_site_pos(
      ref_box,
      ref_x,
      ref_y,
      ref_z,
      init_site[i],
      init_img[i * 3 + 0],
      init_img[i * 3 + 1],
      init_img[i * 3 + 2],
      rx_init,
      ry_init,
      rz_init);
    const double dxi = rx_raw - rx_init;
    const double dyi = ry_raw - ry_init;
    const double dzi = rz_raw - rz_init;
    s_q_total[threadIdx.x] = dxi * dxi + dyi * dyi + dzi * dzi;

    const bool moved_raw =
      (s_raw != s_prev) || (mx_raw != mx_prev) || (my_raw != my_prev) || (mz_raw != mz_prev);
    if (moved_raw) {
      atomicAdd(&s_hops_raw, 1);
      if (output_events) {
        double rx_prev = 0.0, ry_prev = 0.0, rz_prev = 0.0;
        unwrapped_site_pos(
          ref_box, ref_x, ref_y, ref_z, s_prev, mx_prev, my_prev, mz_prev, rx_prev, ry_prev, rz_prev);
        const double dxp = rx_raw - rx_prev;
        const double dyp = ry_raw - ry_prev;
        const double dzp = rz_raw - rz_prev;
        const double q_ev = dxp * dxp + dyp * dyp + dzp * dzp;
        emit_gpu_event(
          summary_counts,
          event_int,
          event_dbl,
          max_events,
          0,
          EVENT_HOP_RAW,
          prev_step,
          curr_step,
          prev_time_ps,
          curr_time_ps,
          i,
          a_type,
          s_prev,
          s_raw,
          mx_raw - mx_prev,
          my_raw - my_prev,
          mz_raw - mz_prev,
          1,
          q_ev);
      }
    }

    int s_conf = conf_site[i];
    int mx_conf = conf_img[i * 3 + 0];
    int my_conf = conf_img[i * 3 + 1];
    int mz_conf = conf_img[i * 3 + 2];

    int s_cand = cand_site[i];
    int mx_cand = cand_img[i * 3 + 0];
    int my_cand = cand_img[i * 3 + 1];
    int mz_cand = cand_img[i * 3 + 2];
    int c_cnt = cand_count[i];
    int c_step = cand_start_step[i];
    double c_time = (c_cnt > 0) ? cand_start_time[i] : run_start_time_ps;

    const bool same_as_conf =
      (s_raw == s_conf) && (mx_raw == mx_conf) && (my_raw == my_conf) && (mz_raw == mz_conf);
    if (same_as_conf) {
      if (c_cnt > 0) {
        if (output_events) {
          emit_gpu_event(
            summary_counts,
            event_int,
            event_dbl,
            max_events,
            1,
            EVENT_BACKJUMP,
            c_step,
            curr_step,
            c_time,
            curr_time_ps,
            i,
            a_type,
            s_conf,
            s_cand,
            mx_cand - mx_conf,
            my_cand - my_conf,
            mz_cand - mz_conf,
            c_cnt,
            0.0);
        }
        c_cnt = 0;
        s_cand = s_conf;
        mx_cand = mx_conf;
        my_cand = my_conf;
        mz_cand = mz_conf;
      }
    } else {
      const bool same_as_cand = (c_cnt > 0) && (s_raw == s_cand) && (mx_raw == mx_cand) &&
                                (my_raw == my_cand) && (mz_raw == mz_cand);
      if (same_as_cand) {
        c_cnt += 1;
      } else {
        s_cand = s_raw;
        mx_cand = mx_raw;
        my_cand = my_raw;
        mz_cand = mz_raw;
        c_cnt = 1;
        c_step = prev_step;
        c_time = prev_time_ps;
      }

      if (c_cnt >= dwell_steps) {
        atomicAdd(&s_hops_conf, 1);
        if (output_events) {
          double rx_cand = 0.0, ry_cand = 0.0, rz_cand = 0.0;
          double rx_conf = 0.0, ry_conf = 0.0, rz_conf = 0.0;
          unwrapped_site_pos(
            ref_box,
            ref_x,
            ref_y,
            ref_z,
            s_cand,
            mx_cand,
            my_cand,
            mz_cand,
            rx_cand,
            ry_cand,
            rz_cand);
          unwrapped_site_pos(
            ref_box,
            ref_x,
            ref_y,
            ref_z,
            s_conf,
            mx_conf,
            my_conf,
            mz_conf,
            rx_conf,
            ry_conf,
            rz_conf);
          const double dxc = rx_cand - rx_conf;
          const double dyc = ry_cand - ry_conf;
          const double dzc = rz_cand - rz_conf;
          const double q_ev = dxc * dxc + dyc * dyc + dzc * dzc;
          emit_gpu_event(
            summary_counts,
            event_int,
            event_dbl,
            max_events,
            1,
            EVENT_HOP_CONF,
            c_step,
            curr_step,
            c_time,
            curr_time_ps,
            i,
            a_type,
            s_conf,
            s_cand,
            mx_cand - mx_conf,
            my_cand - my_conf,
            mz_cand - mz_conf,
            1,
            q_ev);
        }
        s_conf = s_cand;
        mx_conf = mx_cand;
        my_conf = my_cand;
        mz_conf = mz_cand;
        c_cnt = 0;
      }
    }

    conf_site[i] = s_conf;
    conf_img[i * 3 + 0] = mx_conf;
    conf_img[i * 3 + 1] = my_conf;
    conf_img[i * 3 + 2] = mz_conf;
    cand_site[i] = s_cand;
    cand_img[i * 3 + 0] = mx_cand;
    cand_img[i * 3 + 1] = my_cand;
    cand_img[i * 3 + 2] = mz_cand;
    cand_count[i] = c_cnt;
    cand_start_step[i] = c_step;
    cand_start_time[i] = c_time;

    atomicAdd(&site_occ_raw[s_raw], 1);
    atomicAdd(&site_occ_conf[s_conf], 1);
    atomicMin(&site_first_raw[s_raw], i);
    atomicMin(&site_first_conf[s_conf], i);
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      s_q_total[threadIdx.x] += s_q_total[threadIdx.x + offset];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    if (s_hops_raw > 0) {
      atomicAdd(&summary_counts[COUNT_HOPS_RAW], s_hops_raw);
    }
    if (s_hops_conf > 0) {
      atomicAdd(&summary_counts[COUNT_HOPS_CONF], s_hops_conf);
    }
    if (s_q_total[0] != 0.0) {
      atomicAdd(&summary_floats[FLOAT_Q_TOTAL], s_q_total[0]);
    }
  }
}

__global__ void gpu_find_second_occupant(
  const int N_atoms,
  const int* __restrict__ raw_site,
  const int* __restrict__ site_first_raw,
  int* site_second_raw)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N_atoms) {
    const int s = raw_site[i];
    if (i > site_first_raw[s]) {
      atomicMin(&site_second_raw[s], i);
    }
  }
}

__global__ void gpu_reduce_ws_sites(
  const int N_sites,
  const int output_sites,
  const int* __restrict__ ref_type,
  const int* __restrict__ last_atom_type,
  const int* __restrict__ site_occ_raw,
  const int* __restrict__ site_occ_conf,
  const int* __restrict__ site_first_raw,
  const int* __restrict__ site_second_raw,
  const int* __restrict__ site_first_conf,
  int* summary_counts,
  int* site_int)
{
  __shared__ int s_counts[6];
  if (threadIdx.x < 6) {
    s_counts[threadIdx.x] = 0;
  }
  __syncthreads();

  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s < N_sites) {
    const int occ_r = site_occ_raw[s];
    const int occ_c = site_occ_conf[s];
    const int r_type = ref_type[s];

    if (occ_r == 0) {
      atomicAdd(&s_counts[0], 1);
    } else if (occ_r > 1) {
      atomicAdd(&s_counts[1], occ_r - 1);
    }

    if (occ_c == 0) {
      atomicAdd(&s_counts[2], 1);
    } else if (occ_c > 1) {
      atomicAdd(&s_counts[3], occ_c - 1);
    }

    const int a1_r = (site_first_raw[s] < INT_MAX) ? site_first_raw[s] : -1;
    const int t1_r = (a1_r >= 0) ? last_atom_type[a1_r] : -1;
    const bool type_diff_r = (occ_r == 1) && (r_type >= 0) && (t1_r != r_type);
    if (type_diff_r) {
      atomicAdd(&s_counts[4], 1);
    }

    const int a1_c = (site_first_conf[s] < INT_MAX) ? site_first_conf[s] : -1;
    const int t1_c = (a1_c >= 0) ? last_atom_type[a1_c] : -1;
    if ((occ_c == 1) && (r_type >= 0) && (t1_c != r_type)) {
      atomicAdd(&s_counts[5], 1);
    }

    if (output_sites && (occ_r != 1 || occ_c != 1 || type_diff_r)) {
      const int idx = atomicAdd(&summary_counts[COUNT_NUM_SITES], 1);
      if (idx < N_sites) {
        const int a2_r = (site_second_raw[s] < INT_MAX) ? site_second_raw[s] : -1;
        const int t2_r = (a2_r >= 0) ? last_atom_type[a2_r] : -1;
        int* base = site_int + idx * SITE_INT_STRIDE;
        base[0] = s;
        base[1] = r_type;
        base[2] = occ_r;
        base[3] = occ_c;
        base[4] = a1_r;
        base[5] = t1_r;
        base[6] = a2_r;
        base[7] = t2_r;
      }
    }
  }
  __syncthreads();

  if (threadIdx.x < 6 && s_counts[threadIdx.x] > 0) {
    atomicAdd(&summary_counts[threadIdx.x], s_counts[threadIdx.x]);
  }
}

__global__ void gpu_reduce_baseline_occ(
  const int N_sites,
  const int* __restrict__ site_occ_raw,
  int* summary_counts)
{
  __shared__ int s_nv;
  __shared__ int s_ni;
  if (threadIdx.x == 0) {
    s_nv = 0;
    s_ni = 0;
  }
  __syncthreads();

  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s < N_sites) {
    const int occ = site_occ_raw[s];
    if (occ == 0) {
      atomicAdd(&s_nv, 1);
    } else if (occ > 1) {
      atomicAdd(&s_ni, occ - 1);
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    if (s_nv > 0)
      atomicAdd(&summary_counts[COUNT_NV_RAW], s_nv);
    if (s_ni > 0)
      atomicAdd(&summary_counts[COUNT_NI_RAW], s_ni);
  }
}

__global__ void gpu_compute_rearrangement_kernel(
  const int N_atoms,
  const Box ref_box,
  const double* __restrict__ ref_x,
  const double* __restrict__ ref_y,
  const double* __restrict__ ref_z,
  const int* __restrict__ cur_site,
  const int* __restrict__ cur_img,
  const int* __restrict__ pre_site,
  const int* __restrict__ pre_img,
  int* summary_counts,
  double* summary_floats)
{
  __shared__ int s_ndisp;
  __shared__ double s_q[256];
  if (threadIdx.x == 0) {
    s_ndisp = 0;
  }
  s_q[threadIdx.x] = 0.0;
  __syncthreads();

  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N_atoms) {
    const int sc = cur_site[i];
    const int mxc = cur_img[i * 3 + 0];
    const int myc = cur_img[i * 3 + 1];
    const int mzc = cur_img[i * 3 + 2];

    const int sp = pre_site[i];
    const int mxp = pre_img[i * 3 + 0];
    const int myp = pre_img[i * 3 + 1];
    const int mzp = pre_img[i * 3 + 2];

    if (sc != sp || mxc != mxp || myc != myp || mzc != mzp) {
      atomicAdd(&s_ndisp, 1);
      double rxc = 0.0, ryc = 0.0, rzc = 0.0;
      double rxp = 0.0, ryp = 0.0, rzp = 0.0;
      unwrapped_site_pos(ref_box, ref_x, ref_y, ref_z, sc, mxc, myc, mzc, rxc, ryc, rzc);
      unwrapped_site_pos(ref_box, ref_x, ref_y, ref_z, sp, mxp, myp, mzp, rxp, ryp, rzp);
      const double dx = rxc - rxp;
      const double dy = ryc - ryp;
      const double dz = rzc - rzp;
      s_q[threadIdx.x] = dx * dx + dy * dy + dz * dz;
    }
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      s_q[threadIdx.x] += s_q[threadIdx.x + offset];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    if (s_ndisp > 0) {
      atomicAdd(&summary_counts[COUNT_REC_NDISP], s_ndisp);
    }
    if (s_q[0] != 0.0) {
      atomicAdd(&summary_floats[FLOAT_Q_REC], s_q[0]);
    }
  }
}

__global__ void gpu_check_duplicate_ref_sites(
  const int N_sites,
  const Box ref_box,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const double* __restrict__ ref_x,
  const double* __restrict__ ref_y,
  const double* __restrict__ ref_z,
  int* dup_flag)
{
  const int s1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (s1 >= N_sites) {
    return;
  }
  const double x1 = ref_x[s1];
  const double y1 = ref_y[s1];
  const double z1 = ref_z[s1];

  int cell_id = 0, cx = 0, cy = 0, cz = 0;
  find_cell_id(ref_box, x1, y1, z1, rc_inv, nx, ny, nz, cx, cy, cz, cell_id);
  int z_begin, z_end;
  int y_begin, y_end;
  int x_begin, x_end;
  get_neighbor_cell_offset_range(ref_box.pbc_z, nz, z_begin, z_end);
  get_neighbor_cell_offset_range(ref_box.pbc_y, ny, y_begin, y_end);
  get_neighbor_cell_offset_range(ref_box.pbc_x, nx, x_begin, x_end);

  for (int kz = z_begin; kz < z_end; ++kz) {
    for (int jy = y_begin; jy < y_end; ++jy) {
      for (int ix = x_begin; ix < x_end; ++ix) {
        int ncell = cell_id + kz * nx * ny + jy * nx + ix;
        if (cx + ix < 0)
          ncell += nx;
        if (cx + ix >= nx)
          ncell -= nx;
        if (cy + jy < 0)
          ncell += ny * nx;
        if (cy + jy >= ny)
          ncell -= ny * nx;
        if (cz + kz < 0)
          ncell += nz * ny * nx;
        if (cz + kz >= nz)
          ncell -= nz * ny * nx;

        const int cnt = cell_counts[ncell];
        const int start = cell_count_sum[ncell];
        for (int m = 0; m < cnt; ++m) {
          const int s2 = cell_contents[start + m];
          if (s2 > s1) {
            double dx = x1 - ref_x[s2];
            double dy = y1 - ref_y[s2];
            double dz = z1 - ref_z[s2];
            apply_mic_ws(ref_box, dx, dy, dz);
            if (dx * dx + dy * dy + dz * dz < 1.0e-8) {
              atomicExch(dup_flag, 1);
              return;
            }
          }
        }
      }
    }
  }
}
} // namespace

WignerSeitz::WignerSeitz(const std::vector<std::string>& tokens, Atom& atom)
{
  parse(tokens, atom);
  atom.enable_unwrapped_position();
  action_name = "compute_ws";
}

void WignerSeitz::parse(const std::vector<std::string>& tokens, const Atom& atom)
{
  printf("Compute Wigner-Seitz lattice occupancy and defect hop statistics.\n");
  const int num_param = static_cast<int>(tokens.size());
  if (num_param < 3) {
    PRINT_INPUT_ERROR("compute_ws should have at least 2 parameters: <interval> <ref_xyz>.\n");
  }

  if (!is_valid_int(tokens[1].c_str(), &sampling_interval_)) {
    PRINT_INPUT_ERROR("sampling interval for compute_ws should be an integer.\n");
  }
  if (sampling_interval_ <= 0) {
    PRINT_INPUT_ERROR("sampling interval for compute_ws should be positive.\n");
  }

  ref_filename_ = tokens[2];
  if (ref_filename_.empty()) {
    PRINT_INPUT_ERROR("reference xyz filename for compute_ws cannot be empty.\n");
  }

  int idx = 3;
  while (idx < num_param) {
    if (idx + 1 >= num_param) {
      PRINT_INPUT_ERROR("Optional arguments for compute_ws must be key-value pairs.\n");
    }
    const std::string& key = tokens[idx];
    const std::string& val = tokens[idx + 1];
    if (key == "dwell_steps") {
      if (!is_valid_int(val.c_str(), &dwell_steps_) || dwell_steps_ <= 0) {
        PRINT_INPUT_ERROR("dwell_steps for compute_ws should be a positive integer.\n");
      }
    } else if (key == "events") {
      if (!is_valid_int(val.c_str(), &output_events_) ||
          (output_events_ != 0 && output_events_ != 1)) {
        PRINT_INPUT_ERROR("events option for compute_ws should be 0 or 1.\n");
      }
    } else if (key == "sites") {
      if (!is_valid_int(val.c_str(), &output_sites_) ||
          (output_sites_ != 0 && output_sites_ != 1)) {
        PRINT_INPUT_ERROR("sites option for compute_ws should be 0 or 1.\n");
      }
    } else if (key == "affine") {
      if (!is_valid_int(val.c_str(), &affine_) || (affine_ != 0 && affine_ != 1)) {
        PRINT_INPUT_ERROR("affine option for compute_ws should be 0 or 1.\n");
      }
    } else {
      PRINT_INPUT_ERROR("Unrecognized optional argument in compute_ws.\n");
    }
    idx += 2;
  }

  printf(
    "    WS sample interval = %d, reference = %s, dwell_steps = %d, events = %d, sites = %d, "
    "affine = %d.\n",
    sampling_interval_,
    ref_filename_.c_str(),
    dwell_steps_,
    output_events_,
    output_sites_,
    affine_);

  global_to_active_.assign(MAX_WS_TYPES, -1);
  num_active_types_ = 0;
  type_symbols_.clear();

  const std::vector<std::string>& compact_species = get_compact_nep_species();
  const int num_global_types = static_cast<int>(atom.cpu_type_size.size());
  if (num_global_types > MAX_WS_TYPES) {
    PRINT_INPUT_ERROR("compute_ws supports at most 89 atom types.\n");
  }

  for (int t = 0; t < num_global_types; ++t) {
    bool is_active = (atom.cpu_type_size[t] != 0);
    if (!is_active && static_cast<int>(compact_species.size()) == num_global_types) {
      is_active = true;
    }
    if (!is_active) {
      continue;
    }
    std::string symbol;
    for (int n = 0; n < atom.number_of_atoms; ++n) {
      if (atom.cpu_type[n] == t) {
        symbol = atom.cpu_atom_symbol[n];
        break;
      }
    }
    if (symbol.empty() && t < static_cast<int>(compact_species.size())) {
      symbol = compact_species[t];
    }
    if (symbol.empty()) {
      symbol = "Type" + std::to_string(t);
    }
    global_to_active_[t] = num_active_types_;
    type_symbols_.push_back(symbol);
    num_active_types_++;
  }
}

void WignerSeitz::load_reference_xyz(const Box& sim_box)
{
  std::ifstream input(ref_filename_);
  if (!input.is_open()) {
    PRINT_INPUT_ERROR("Cannot open reference xyz file for compute_ws.\n");
  }

  std::vector<std::string> line1_tokens = get_tokens(input);
  if (line1_tokens.size() != 1 || !is_valid_int(line1_tokens[0].c_str(), &num_sites_) ||
      num_sites_ < 1) {
    PRINT_INPUT_ERROR("Invalid site count on line 1 of compute_ws reference xyz file.\n");
  }

  std::vector<std::string> tokens = get_tokens_without_unwanted_spaces(input);
  std::vector<std::string> lower_tokens = tokens;
  for (auto& tok : lower_tokens) {
    std::transform(
      tok.begin(), tok.end(), tok.begin(), [](unsigned char c) { return std::tolower(c); });
  }

  int ref_pbc[3] = {1, 1, 1};
  bool has_lattice = false;
  double ref_h[9] = {0.0};
  int species_offset = -1;
  int pos_offset = -1;
  int total_cols = 0;

  for (size_t n = 0; n < lower_tokens.size(); ++n) {
    if (lower_tokens[n].substr(0, 4) == "pbc=" && n + 2 < lower_tokens.size()) {
      const char px = lower_tokens[n].back();
      const std::string& py = lower_tokens[n + 1];
      const char pz = lower_tokens[n + 2].front();
      if ((px != 't' && px != 'f') || (py != "t" && py != "f") || (pz != 't' && pz != 'f')) {
        PRINT_INPUT_ERROR("Invalid pbc specification in compute_ws reference xyz file.\n");
      }
      ref_pbc[0] = (px == 't') ? 1 : 0;
      ref_pbc[1] = (py == "t") ? 1 : 0;
      ref_pbc[2] = (pz == 't') ? 1 : 0;
    }
    if (lower_tokens[n].substr(0, 8) == "lattice=" && n + 8 < lower_tokens.size()) {
      has_lattice = true;
      const int transpose_index[9] = {0, 3, 6, 1, 4, 7, 2, 5, 8};
      for (int m = 0; m < 9; ++m) {
        std::string sub = tokens[n + m].substr(
          (m == 0) ? 9 : 0, (m == 8) ? (tokens[n + m].length() - 1) : tokens[n + m].length());
        double val = 0.0;
        if (!is_valid_real(sub.c_str(), &val)) {
          PRINT_INPUT_ERROR("Invalid Lattice matrix entry in compute_ws reference xyz file.\n");
        }
        ref_h[transpose_index[m]] = val;
      }
    }
    if (lower_tokens[n].substr(0, 11) == "properties=") {
      std::string prop_str = lower_tokens[n].substr(11);
      for (char& ch : prop_str) {
        if (ch == ':') {
          ch = ' ';
        }
      }
      std::vector<std::string> sub = get_tokens(prop_str);
      int col_cursor = 0;
      for (size_t k = 0; k + 2 < sub.size(); k += 3) {
        int len = 0;
        if (!is_valid_int(sub[k + 2].c_str(), &len) || len <= 0) {
          PRINT_INPUT_ERROR("Invalid Properties column width in compute_ws reference xyz file.\n");
        }
        if (sub[k] == "species") {
          species_offset = col_cursor;
        } else if (sub[k] == "pos") {
          pos_offset = col_cursor;
        }
        col_cursor += len;
      }
      total_cols = col_cursor;
    }
  }

  if (!has_lattice) {
    PRINT_INPUT_ERROR("Lattice is missing on line 2 of compute_ws reference xyz file.\n");
  }
  if (species_offset < 0 || pos_offset < 0 || total_cols < 4) {
    PRINT_INPUT_ERROR(
      "Properties with species:S:1 and pos:R:3 are required in compute_ws reference xyz file.\n");
  }
  if (
    ref_pbc[0] != sim_box.pbc_x || ref_pbc[1] != sim_box.pbc_y || ref_pbc[2] != sim_box.pbc_z) {
    PRINT_INPUT_ERROR("Reference xyz periodic boundary flags do not match simulation box.\n");
  }

  ref_box_ = Box();
  ref_box_.pbc_x = ref_pbc[0];
  ref_box_.pbc_y = ref_pbc[1];
  ref_box_.pbc_z = ref_pbc[2];
  for (int d = 0; d < 9; ++d) {
    ref_box_.cpu_h[d] = ref_h[d];
  }
  const double ref_vol = ref_box_.get_volume();
  if (!std::isfinite(ref_vol) || ref_vol <= 1.0e-8) {
    PRINT_INPUT_ERROR("Invalid or degenerate Lattice matrix in compute_ws reference xyz file.\n");
  }
  ref_box_.get_inverse();

  bool dummy_use = false;
  double dummy_map[9] = {0.0};
  compute_affine_pullback(ref_box_, sim_box, affine_, true, dummy_use, dummy_map);

  ref_pos_cpu_.assign(static_cast<size_t>(num_sites_) * 3, 0.0);
  ref_type_cpu_.assign(static_cast<size_t>(num_sites_), -1);

  for (int s = 0; s < num_sites_; ++s) {
    std::vector<std::string> row = get_tokens(input);
    if (static_cast<int>(row.size()) < total_cols) {
      PRINT_INPUT_ERROR("Incomplete atom row in compute_ws reference xyz file.\n");
    }
    const std::string& sym = row[species_offset];
    int active_t = -1;
    for (int a = 0; a < num_active_types_; ++a) {
      if (type_symbols_[a] == sym) {
        active_t = a;
        break;
      }
    }
    if (active_t < 0 && num_active_types_ < MAX_WS_TYPES) {
      active_t = num_active_types_++;
      type_symbols_.push_back(sym);
    }
    ref_type_cpu_[s] = active_t;

    for (int d = 0; d < 3; ++d) {
      double coord = 0.0;
      if (!is_valid_real(row[pos_offset + d].c_str(), &coord) || !std::isfinite(coord)) {
        PRINT_INPUT_ERROR("Non-finite coordinate in compute_ws reference xyz file.\n");
      }
      ref_pos_cpu_[s + static_cast<size_t>(d) * num_sites_] = coord;
    }
  }

}

void WignerSeitz::assign_sites_gpu(const Box& cur_box, const Atom& atom, const bool is_pre_run)
{
  bool use_affine_map = false;
  double inv_map[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  compute_affine_pullback(ref_box_, cur_box, affine_, is_pre_run, use_affine_map, inv_map);

  const int N = atom.number_of_atoms;
  gpu_assign_nearest_sites<<<(N - 1) / 256 + 1, 256>>>(
    N,
    num_sites_,
    ref_box_,
    use_affine_map,
    inv_map[0],
    inv_map[1],
    inv_map[2],
    inv_map[3],
    inv_map[4],
    inv_map[5],
    inv_map[6],
    inv_map[7],
    inv_map[8],
    use_cell_list_,
    use_cell_list_ ? ref_cell_count_.data() : nullptr,
    use_cell_list_ ? ref_cell_count_sum_.data() : nullptr,
    use_cell_list_ ? ref_cell_contents_.data() : nullptr,
    ref_bins_[0],
    ref_bins_[1],
    ref_bins_[2],
    1.0 / rc_cell_,
    rc_cell_ * rc_cell_,
    ref_pos_gpu_.data(),
    ref_pos_gpu_.data() + num_sites_,
    ref_pos_gpu_.data() + num_sites_ * 2,
    atom.position_per_atom.data(),
    atom.position_per_atom.data() + N,
    atom.position_per_atom.data() + N * 2,
    atom.unwrapped_position.data(),
    atom.unwrapped_position.data() + N,
    atom.unwrapped_position.data() + N * 2,
    raw_site_.data(),
    raw_img_.data());
  GPU_CHECK_KERNEL
}

void WignerSeitz::compute_recovery_rearrangement(
  const GPU_Vector<int>& cur_site,
  const GPU_Vector<int>& cur_img,
  int& n_disp_out,
  double& q_rec_out)
{
  const int N = num_atoms_init_;
  CHECK(gpuMemset(summary_counts_gpu_.data() + COUNT_REC_NDISP, 0, sizeof(int)));
  CHECK(gpuMemset(summary_floats_gpu_.data() + FLOAT_Q_REC, 0, sizeof(double)));

  gpu_compute_rearrangement_kernel<<<(N - 1) / 256 + 1, 256>>>(
    N,
    ref_box_,
    ref_pos_gpu_.data(),
    ref_pos_gpu_.data() + num_sites_,
    ref_pos_gpu_.data() + num_sites_ * 2,
    cur_site.data(),
    cur_img.data(),
    pre_rec_site_.data(),
    pre_rec_img_.data(),
    summary_counts_gpu_.data(),
    summary_floats_gpu_.data());
  GPU_CHECK_KERNEL

  CHECK(gpuMemcpy(
    &n_disp_out, summary_counts_gpu_.data() + COUNT_REC_NDISP, sizeof(int), gpuMemcpyDeviceToHost));
  CHECK(gpuMemcpy(
    &q_rec_out, summary_floats_gpu_.data() + FLOAT_Q_REC, sizeof(double), gpuMemcpyDeviceToHost));
  if (std::abs(q_rec_out) < 1.0e-12) {
    q_rec_out = 0.0;
  }
}

void WignerSeitz::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (sampling_interval_ > number_of_steps) {
    PRINT_INPUT_ERROR("WS sampling interval should not exceed the number of MD steps.\n");
  }

  const EnsembleType ens_type = integrate.get_type();
  if (is_pimd(ens_type)) {
    PRINT_INPUT_ERROR("compute_ws currently supports classical MD runs only (not PIMD).\n");
  }
  if (
    ens_type == EnsembleType::MSST || ens_type == EnsembleType::NPHUG ||
    ens_type == EnsembleType::WALL_PISTON || ens_type == EnsembleType::WALL_MIRROR ||
    ens_type == EnsembleType::WALL_HARMONIC) {
    PRINT_INPUT_ERROR(
      "compute_ws does not support shock-wave or moving/reflective wall ensembles.\n");
  }
  if (
    ens_type == EnsembleType::TI || ens_type == EnsembleType::TI_SPRING ||
    ens_type == EnsembleType::TI_RS || ens_type == EnsembleType::TI_AS ||
    ens_type == EnsembleType::TI_LIQUID || ens_type == EnsembleType::TI_NEP) {
    PRINT_INPUT_ERROR("compute_ws does not support thermodynamic integration (ti_*) ensembles.\n");
  }
  if (affine_ == 0 && (is_standard_npt(ens_type) || ens_type == EnsembleType::NPT_QTB)) {
    PRINT_INPUT_ERROR(
      "compute_ws with affine = 0 requires a fixed simulation box; "
      "use affine 1 for NPT or variable-cell runs.\n");
  }

  load_reference_xyz(box);

  ref_pos_gpu_.resize(num_sites_ * 3);
  ref_pos_gpu_.copy_from_host(ref_pos_cpu_.data());
  ref_type_gpu_.resize(num_sites_);
  ref_type_gpu_.copy_from_host(ref_type_cpu_.data());

  const double vol = ref_box_.get_volume();
  rc_cell_ = std::max(2.5, std::cbrt(vol / std::max(1, num_sites_)) * 1.25);
  use_cell_list_ = (num_sites_ > 64) && (!ref_box_.is_small_box(rc_cell_));

  if (use_cell_list_) {
    constexpr int max_bins = std::numeric_limits<int>::max();
    const long long site_limit = CELLS_PER_SITE_LIMIT * static_cast<long long>(num_sites_);
    const long long cell_limit = site_limit > MIN_CELL_LIMIT ? site_limit : MIN_CELL_LIMIT;
    const int max_cells = cell_limit < max_bins ? static_cast<int>(cell_limit) : max_bins;
    const int periodic[3] = {ref_box_.pbc_x, ref_box_.pbc_y, ref_box_.pbc_z};
    int checked_cells = 1;
    for (int d = 0; d < 3; ++d) {
      if (!periodic[d]) {
        continue;
      }
      const double bins = std::floor((vol / ref_box_.get_area(d)) / rc_cell_);
      if (!(bins >= 2.0 && bins <= max_bins - 2) || static_cast<int>(bins) > max_cells / checked_cells) {
        use_cell_list_ = false;
        break;
      }
      checked_cells *= static_cast<int>(bins);
    }
  }

  if (use_cell_list_) {
    ref_box_.get_num_bins(rc_cell_, ref_bins_);
    if (!ref_box_.pbc_x) {
      ref_box_.thickness_x = 0.0;
    }
    if (!ref_box_.pbc_y) {
      ref_box_.thickness_y = 0.0;
    }
    if (!ref_box_.pbc_z) {
      ref_box_.thickness_z = 0.0;
    }
    const int n_cells = ref_bins_[0] * ref_bins_[1] * ref_bins_[2];
    ref_cell_count_.resize(std::max(num_sites_, n_cells));
    ref_cell_count_sum_.resize(std::max(num_sites_, n_cells));
    ref_cell_contents_.resize(num_sites_);
    find_cell_list(
      rc_cell_,
      ref_bins_,
      ref_box_,
      ref_pos_gpu_,
      ref_cell_scan_,
      ref_cell_count_,
      ref_cell_count_sum_,
      ref_cell_contents_);

    GPU_Vector<int> dup_flag(1, 0);
    gpu_check_duplicate_ref_sites<<<(num_sites_ - 1) / 256 + 1, 256>>>(
      num_sites_,
      ref_box_,
      ref_cell_count_.data(),
      ref_cell_count_sum_.data(),
      ref_cell_contents_.data(),
      ref_bins_[0],
      ref_bins_[1],
      ref_bins_[2],
      1.0 / rc_cell_,
      ref_pos_gpu_.data(),
      ref_pos_gpu_.data() + num_sites_,
      ref_pos_gpu_.data() + num_sites_ * 2,
      dup_flag.data());
    GPU_CHECK_KERNEL
    int h_dup = 0;
    dup_flag.copy_to_host(&h_dup);
    if (h_dup != 0) {
      PRINT_INPUT_ERROR("Duplicate reference lattice sites detected in compute_ws reference.\n");
    }
  } else {
    for (int s1 = 0; s1 < num_sites_; ++s1) {
      const double x1 = ref_pos_cpu_[s1];
      const double y1 = ref_pos_cpu_[s1 + num_sites_];
      const double z1 = ref_pos_cpu_[s1 + 2 * num_sites_];
      for (int s2 = s1 + 1; s2 < num_sites_; ++s2) {
        double dx = x1 - ref_pos_cpu_[s2];
        double dy = y1 - ref_pos_cpu_[s2 + num_sites_];
        double dz = z1 - ref_pos_cpu_[s2 + 2 * num_sites_];
        apply_mic(ref_box_, dx, dy, dz);
        if (dx * dx + dy * dy + dz * dz < 1.0e-8) {
          PRINT_INPUT_ERROR("Duplicate reference lattice sites detected in compute_ws reference.\n");
        }
      }
    }
  }

  run_id_ = g_next_ws_run_id++;
  num_atoms_init_ = atom.number_of_atoms;
  time_step_natural_ = time_step;
  first_sample_done_ = false;
  prev_step_ = 0;
  prev_time_ps_ = 0.0;
  run_start_time_ps_ = 0.0;

  atom.enable_unwrapped_position();
  atom.update_unwrapped_position(box);

  global_to_active_gpu_.resize(MAX_WS_TYPES);
  global_to_active_gpu_.copy_from_host(global_to_active_.data());

  const int N = atom.number_of_atoms;
  init_site_.resize(N);
  init_img_.resize(N * 3);
  raw_site_.resize(N);
  raw_img_.resize(N * 3);
  prev_raw_site_.resize(N);
  prev_raw_img_.resize(N * 3);
  conf_site_.resize(N);
  conf_img_.resize(N * 3);
  cand_site_.resize(N);
  cand_img_.resize(N * 3);
  cand_count_.resize(N);
  cand_start_step_.resize(N);
  cand_start_time_.resize(N);
  pre_rec_site_.resize(N);
  pre_rec_img_.resize(N * 3);
  last_atom_type_.resize(N);

  site_occ_raw_.resize(num_sites_);
  site_occ_conf_.resize(num_sites_);
  site_first_raw_.resize(num_sites_);
  site_second_raw_.resize(num_sites_);
  site_first_conf_.resize(num_sites_);

  summary_counts_gpu_.resize(NUM_SUMMARY_COUNTS, 0);
  summary_floats_gpu_.resize(NUM_SUMMARY_FLOATS, 0.0);

  if (output_events_) {
    const int max_ev = 2 * N + 16;
    event_int_gpu_.resize(max_ev * EVENT_INT_STRIDE);
    event_dbl_gpu_.resize(max_ev * EVENT_DBL_STRIDE);
  }
  if (output_sites_) {
    site_int_gpu_.resize(num_sites_ * SITE_INT_STRIDE);
  }

  CHECK(gpuMemset(site_occ_raw_.data(), 0, sizeof(int) * num_sites_));
  CHECK(gpuMemset(summary_counts_gpu_.data(), 0, sizeof(int) * NUM_SUMMARY_COUNTS));
  assign_sites_gpu(box, atom, true);
  gpu_init_ws_baseline<<<(N - 1) / 256 + 1, 256>>>(
    N,
    raw_site_.data(),
    raw_img_.data(),
    init_site_.data(),
    init_img_.data(),
    prev_raw_site_.data(),
    prev_raw_img_.data(),
    conf_site_.data(),
    conf_img_.data(),
    cand_site_.data(),
    cand_img_.data(),
    cand_count_.data(),
    cand_start_step_.data(),
    cand_start_time_.data(),
    pre_rec_site_.data(),
    pre_rec_img_.data(),
    site_occ_raw_.data());
  GPU_CHECK_KERNEL

  gpu_reduce_baseline_occ<<<(num_sites_ - 1) / 256 + 1, 256>>>(
    num_sites_, site_occ_raw_.data(), summary_counts_gpu_.data());
  GPU_CHECK_KERNEL

  int init_counts[2] = {0, 0};
  CHECK(gpuMemcpy(init_counts, summary_counts_gpu_.data(), sizeof(int) * 2, gpuMemcpyDeviceToHost));
  if (init_counts[0] == 0 && init_counts[1] == 0) {
    had_unrecovered_defect_ = false;
    rec_cand_count_ = dwell_steps_;
    is_recovered_conf_ = 1;
  } else {
    had_unrecovered_defect_ = true;
    rec_cand_count_ = 0;
    is_recovered_conf_ = 0;
  }
  rec_start_step_ = 0;
  rec_start_time_ps_ = 0.0;

  fid_ws_ = my_fopen("ws.out", "a");
  fprintf(
    fid_ws_,
    "# compute_ws %d %s dwell_steps %d events %d sites %d affine %d\n"
    "# run step time_ps N_atoms N_sites Nv_raw Ni_raw Nv_conf Ni_conf "
    "N_type_changed_raw N_type_changed_conf n_hops_raw n_hops_conf "
    "is_recovered_raw is_recovered_conf Q_total_raw\n",
    sampling_interval_,
    ref_filename_.c_str(),
    dwell_steps_,
    output_events_,
    output_sites_,
    affine_);
  fflush(fid_ws_);

  if (output_events_) {
    fid_events_ = my_fopen("ws_events.out", "a");
    fprintf(fid_events_, "# species_map:");
    for (int a = 0; a < num_active_types_; ++a) {
      fprintf(fid_events_, " %d=%s", a, type_symbols_[a].c_str());
    }
    fprintf(
      fid_events_,
      "\n# event_code: 0=HOP_RAW 1=HOP_CONF 2=BACKJUMP 3=RECOVERY 4=CENSORED\n"
      "# run event_code step_start step_confirm time_start_ps time_confirm_ps "
      "atom_id atom_type from_site to_site img_dx img_dy img_dz N_disp Q_event_A2\n");
    fflush(fid_events_);
  }

  if (output_sites_) {
    fid_sites_ = my_fopen("ws_sites.out", "a");
    fprintf(
      fid_sites_,
      "# run step time_ps site_id ref_type occ_raw occ_conf "
      "first_atom_id first_atom_type second_atom_id second_atom_type\n");
    fflush(fid_sites_);
  }
}

void WignerSeitz::end_of_step(
  const int number_of_steps,
  int step,
  const int fixed_group,
  const int move_group,
  const double global_time,
  const double temperature,
  Integrate& integrate,
  Box& box,
  std::vector<Group>& group,
  GPU_Vector<double>& thermo,
  Atom& atom,
  Force& force)
{
  if ((step + 1) % sampling_interval_ != 0) {
    return;
  }
  if (atom.number_of_atoms != num_atoms_init_) {
    PRINT_INPUT_ERROR("compute_ws requires fixed atom count within a run.\n");
  }

  const int curr_step = step + 1;
  const double curr_time_ps = global_time * TIME_UNIT_CONVERSION * 1.0e-3;
  if (!first_sample_done_) {
    run_start_time_ps_ =
      (global_time - static_cast<double>(curr_step) * time_step_natural_) * TIME_UNIT_CONVERSION *
      1.0e-3;
    if (std::abs(run_start_time_ps_) < 1.0e-12) {
      run_start_time_ps_ = 0.0;
    }
    prev_time_ps_ = run_start_time_ps_;
    rec_start_time_ps_ = run_start_time_ps_;
    first_sample_done_ = true;
  }

  const int N = atom.number_of_atoms;
  const int max_events = 2 * N + 16;

  CHECK(gpuMemset(site_occ_raw_.data(), 0, sizeof(int) * num_sites_));
  CHECK(gpuMemset(site_occ_conf_.data(), 0, sizeof(int) * num_sites_));
  gpu_fill_int<<<(num_sites_ - 1) / 256 + 1, 256>>>(num_sites_, INT_MAX, site_first_raw_.data());
  GPU_CHECK_KERNEL
  gpu_fill_int<<<(num_sites_ - 1) / 256 + 1, 256>>>(num_sites_, INT_MAX, site_first_conf_.data());
  GPU_CHECK_KERNEL
  if (output_sites_) {
    gpu_fill_int<<<(num_sites_ - 1) / 256 + 1, 256>>>(
      num_sites_, INT_MAX, site_second_raw_.data());
    GPU_CHECK_KERNEL
  }
  CHECK(gpuMemset(summary_counts_gpu_.data(), 0, sizeof(int) * NUM_SUMMARY_COUNTS));
  CHECK(gpuMemset(summary_floats_gpu_.data(), 0, sizeof(double) * NUM_SUMMARY_FLOATS));

  assign_sites_gpu(box, atom, false);

  gpu_update_ws_atoms<<<(N - 1) / 256 + 1, 256>>>(
    N,
    ref_box_,
    dwell_steps_,
    output_events_,
    max_events,
    prev_step_,
    curr_step,
    prev_time_ps_,
    curr_time_ps,
    run_start_time_ps_,
    global_to_active_gpu_.data(),
    atom.type.data(),
    ref_pos_gpu_.data(),
    ref_pos_gpu_.data() + num_sites_,
    ref_pos_gpu_.data() + num_sites_ * 2,
    init_site_.data(),
    init_img_.data(),
    raw_site_.data(),
    raw_img_.data(),
    prev_raw_site_.data(),
    prev_raw_img_.data(),
    conf_site_.data(),
    conf_img_.data(),
    cand_site_.data(),
    cand_img_.data(),
    cand_count_.data(),
    cand_start_step_.data(),
    cand_start_time_.data(),
    last_atom_type_.data(),
    site_occ_raw_.data(),
    site_occ_conf_.data(),
    site_first_raw_.data(),
    site_first_conf_.data(),
    summary_counts_gpu_.data(),
    summary_floats_gpu_.data(),
    output_events_ ? event_int_gpu_.data() : nullptr,
    output_events_ ? event_dbl_gpu_.data() : nullptr);
  GPU_CHECK_KERNEL

  if (output_sites_) {
    gpu_find_second_occupant<<<(N - 1) / 256 + 1, 256>>>(
      N, raw_site_.data(), site_first_raw_.data(), site_second_raw_.data());
    GPU_CHECK_KERNEL
  }

  gpu_reduce_ws_sites<<<(num_sites_ - 1) / 256 + 1, 256>>>(
    num_sites_,
    output_sites_,
    ref_type_gpu_.data(),
    last_atom_type_.data(),
    site_occ_raw_.data(),
    site_occ_conf_.data(),
    site_first_raw_.data(),
    site_second_raw_.data(),
    site_first_conf_.data(),
    summary_counts_gpu_.data(),
    output_sites_ ? site_int_gpu_.data() : nullptr);
  GPU_CHECK_KERNEL

  int h_counts[NUM_SUMMARY_COUNTS] = {0};
  double h_floats[NUM_SUMMARY_FLOATS] = {0.0};
  CHECK(gpuMemcpy(
    h_counts, summary_counts_gpu_.data(), sizeof(int) * NUM_SUMMARY_COUNTS, gpuMemcpyDeviceToHost));
  CHECK(gpuMemcpy(
    h_floats, summary_floats_gpu_.data(), sizeof(double) * NUM_SUMMARY_FLOATS, gpuMemcpyDeviceToHost));

  const int nv_raw = h_counts[COUNT_NV_RAW];
  const int ni_raw = h_counts[COUNT_NI_RAW];
  const int nv_conf = h_counts[COUNT_NV_CONF];
  const int ni_conf = h_counts[COUNT_NI_CONF];
  const int n_type_raw = h_counts[COUNT_TYPE_RAW];
  const int n_type_conf = h_counts[COUNT_TYPE_CONF];
  const int n_hops_raw = h_counts[COUNT_HOPS_RAW];
  const int n_hops_conf = h_counts[COUNT_HOPS_CONF];
  const int num_ev = std::min(h_counts[COUNT_NUM_EVENTS], max_events);
  const int num_st = std::min(h_counts[COUNT_NUM_SITES], num_sites_);
  double q_total_raw = h_floats[FLOAT_Q_TOTAL];
  if (std::abs(q_total_raw) < 1.0e-12) {
    q_total_raw = 0.0;
  }

  if (output_events_ && num_ev > 0) {
    event_int_cpu_.resize(static_cast<size_t>(num_ev) * EVENT_INT_STRIDE);
    event_dbl_cpu_.resize(static_cast<size_t>(num_ev) * EVENT_DBL_STRIDE);
    CHECK(gpuMemcpy(
      event_int_cpu_.data(),
      event_int_gpu_.data(),
      sizeof(int) * event_int_cpu_.size(),
      gpuMemcpyDeviceToHost));
    CHECK(gpuMemcpy(
      event_dbl_cpu_.data(),
      event_dbl_gpu_.data(),
      sizeof(double) * event_dbl_cpu_.size(),
      gpuMemcpyDeviceToHost));

    event_order_cpu_.resize(num_ev);
    for (int k = 0; k < num_ev; ++k) {
      event_order_cpu_[k] = k;
    }
    std::sort(event_order_cpu_.begin(), event_order_cpu_.end(), [&](int a, int b) {
      const int pa = event_int_cpu_[a * EVENT_INT_STRIDE + 0];
      const int pb = event_int_cpu_[b * EVENT_INT_STRIDE + 0];
      if (pa != pb) {
        return pa < pb;
      }
      return event_int_cpu_[a * EVENT_INT_STRIDE + 4] < event_int_cpu_[b * EVENT_INT_STRIDE + 4];
    });

    for (int idx : event_order_cpu_) {
      const int* bi = &event_int_cpu_[idx * EVENT_INT_STRIDE];
      const double* bd = &event_dbl_cpu_[idx * EVENT_DBL_STRIDE];
      double q_ev = bd[2];
      if (std::abs(q_ev) < 1.0e-12) {
        q_ev = 0.0;
      }
      fprintf(
        fid_events_,
        "%d %d %d %d %.6f %.6f %d %d %d %d %d %d %d %d %.6f\n",
        run_id_,
        bi[1],
        bi[2],
        bi[3],
        bd[0],
        bd[1],
        bi[4],
        bi[5],
        bi[6],
        bi[7],
        bi[8],
        bi[9],
        bi[10],
        bi[11],
        q_ev);
    }
  }

  // Independent whole-system topological recovery tracking
  const int is_recovered_raw = (nv_raw == 0 && ni_raw == 0) ? 1 : 0;
  if (nv_raw > 0 || ni_raw > 0) {
    if (!had_unrecovered_defect_) {
      had_unrecovered_defect_ = true;
      pre_rec_site_.copy_from_device(prev_raw_site_.data());
      pre_rec_img_.copy_from_device(prev_raw_img_.data());
    }
    rec_cand_count_ = 0;
    is_recovered_conf_ = 0;
  } else {
    if (had_unrecovered_defect_) {
      if (rec_cand_count_ == 0) {
        rec_start_step_ = prev_step_;
        rec_start_time_ps_ = prev_time_ps_;
      }
      rec_cand_count_ += 1;
      if (rec_cand_count_ >= dwell_steps_) {
        is_recovered_conf_ = 1;
        had_unrecovered_defect_ = false;
        int n_disp = 0;
        double q_rec = 0.0;
        compute_recovery_rearrangement(raw_site_, raw_img_, n_disp, q_rec);
        if (output_events_) {
          fprintf(
            fid_events_,
            "%d %d %d %d %.6f %.6f -1 -1 -1 -1 0 0 0 %d %.6f\n",
            run_id_,
            EVENT_RECOVERY,
            rec_start_step_,
            curr_step,
            rec_start_time_ps_,
            curr_time_ps,
            n_disp,
            q_rec);
        }
      }
    } else {
      is_recovered_conf_ = 1;
    }
  }

  fprintf(
    fid_ws_,
    "%d %d %.6f %d %d %d %d %d %d %d %d %d %d %d %d %.6f\n",
    run_id_,
    curr_step,
    curr_time_ps,
    N,
    num_sites_,
    nv_raw,
    ni_raw,
    nv_conf,
    ni_conf,
    n_type_raw,
    n_type_conf,
    n_hops_raw,
    n_hops_conf,
    is_recovered_raw,
    is_recovered_conf_,
    q_total_raw);
  fflush(fid_ws_);

  if (output_events_) {
    fflush(fid_events_);
  }

  if (output_sites_ && num_st > 0) {
    site_int_cpu_.resize(static_cast<size_t>(num_st) * SITE_INT_STRIDE);
    CHECK(gpuMemcpy(
      site_int_cpu_.data(),
      site_int_gpu_.data(),
      sizeof(int) * site_int_cpu_.size(),
      gpuMemcpyDeviceToHost));
    site_order_cpu_.resize(num_st);
    for (int k = 0; k < num_st; ++k) {
      site_order_cpu_[k] = k;
    }
    std::sort(site_order_cpu_.begin(), site_order_cpu_.end(), [&](int a, int b) {
      return site_int_cpu_[a * SITE_INT_STRIDE] < site_int_cpu_[b * SITE_INT_STRIDE];
    });
    for (int idx : site_order_cpu_) {
      const int* bs = &site_int_cpu_[idx * SITE_INT_STRIDE];
      fprintf(
        fid_sites_,
        "%d %d %.6f %d %d %d %d %d %d %d %d\n",
        run_id_,
        curr_step,
        curr_time_ps,
        bs[0],
        bs[1],
        bs[2],
        bs[3],
        bs[4],
        bs[5],
        bs[6],
        bs[7]);
    }
    fflush(fid_sites_);
  }

  prev_raw_site_.copy_from_device(raw_site_.data());
  prev_raw_img_.copy_from_device(raw_img_.data());
  prev_step_ = curr_step;
  prev_time_ps_ = curr_time_ps;
}

void WignerSeitz::post_run(
  Atom& atom,
  Box& box,
  Integrate& integrate,
  const int number_of_steps,
  const double time_step,
  const double temperature)
{
  if (output_events_ && fid_events_ != nullptr && first_sample_done_) {
    if (had_unrecovered_defect_) {
      int n_disp = 0;
      double q_rec = 0.0;
      compute_recovery_rearrangement(prev_raw_site_, prev_raw_img_, n_disp, q_rec);
      const int s_start = (rec_cand_count_ > 0) ? rec_start_step_ : 0;
      const double t_start = (rec_cand_count_ > 0) ? rec_start_time_ps_ : run_start_time_ps_;
      fprintf(
        fid_events_,
        "%d %d %d %d %.6f %.6f -1 -1 -1 -1 0 0 0 %d %.6f\n",
        run_id_,
        EVENT_CENSORED,
        s_start,
        prev_step_,
        t_start,
        prev_time_ps_,
        n_disp,
        q_rec);
    }

    const int N = num_atoms_init_;
    std::vector<int> h_cand_cnt(N, 0);
    cand_count_.copy_to_host(h_cand_cnt.data());
    bool any_open_cand = false;
    for (int i = 0; i < N; ++i) {
      if (h_cand_cnt[i] > 0 && h_cand_cnt[i] < dwell_steps_) {
        any_open_cand = true;
        break;
      }
    }

    if (any_open_cand) {
      std::vector<int> h_conf_s(N), h_conf_i(N * 3), h_cand_s(N), h_cand_i(N * 3);
      std::vector<int> h_c_step(N), h_a_type(N);
      std::vector<double> h_c_time(N);
      conf_site_.copy_to_host(h_conf_s.data());
      conf_img_.copy_to_host(h_conf_i.data());
      cand_site_.copy_to_host(h_cand_s.data());
      cand_img_.copy_to_host(h_cand_i.data());
      cand_start_step_.copy_to_host(h_c_step.data());
      cand_start_time_.copy_to_host(h_c_time.data());
      last_atom_type_.copy_to_host(h_a_type.data());

      for (int i = 0; i < N; ++i) {
        if (h_cand_cnt[i] > 0 && h_cand_cnt[i] < dwell_steps_) {
          const int scf = h_conf_s[i];
          const int scd = h_cand_s[i];
          const int mxcf = h_conf_i[i * 3 + 0];
          const int mycf = h_conf_i[i * 3 + 1];
          const int mzcf = h_conf_i[i * 3 + 2];
          const int mxcd = h_cand_i[i * 3 + 0];
          const int mycd = h_cand_i[i * 3 + 1];
          const int mzcd = h_cand_i[i * 3 + 2];

          const double rx_cf = ref_pos_cpu_[scf] + ref_box_.cpu_h[0] * mxcf +
                               ref_box_.cpu_h[1] * mycf + ref_box_.cpu_h[2] * mzcf;
          const double ry_cf = ref_pos_cpu_[scf + num_sites_] + ref_box_.cpu_h[3] * mxcf +
                               ref_box_.cpu_h[4] * mycf + ref_box_.cpu_h[5] * mzcf;
          const double rz_cf = ref_pos_cpu_[scf + 2 * num_sites_] + ref_box_.cpu_h[6] * mxcf +
                               ref_box_.cpu_h[7] * mycf + ref_box_.cpu_h[8] * mzcf;

          const double rx_cd = ref_pos_cpu_[scd] + ref_box_.cpu_h[0] * mxcd +
                               ref_box_.cpu_h[1] * mycd + ref_box_.cpu_h[2] * mzcd;
          const double ry_cd = ref_pos_cpu_[scd + num_sites_] + ref_box_.cpu_h[3] * mxcd +
                               ref_box_.cpu_h[4] * mycd + ref_box_.cpu_h[5] * mzcd;
          const double rz_cd = ref_pos_cpu_[scd + 2 * num_sites_] + ref_box_.cpu_h[6] * mxcd +
                               ref_box_.cpu_h[7] * mycd + ref_box_.cpu_h[8] * mzcd;

          const double dx = rx_cd - rx_cf;
          const double dy = ry_cd - ry_cf;
          const double dz = rz_cd - rz_cf;
          double q_ev = dx * dx + dy * dy + dz * dz;
          if (std::abs(q_ev) < 1.0e-12) {
            q_ev = 0.0;
          }

          fprintf(
            fid_events_,
            "%d %d %d %d %.6f %.6f %d %d %d %d %d %d %d %d %.6f\n",
            run_id_,
            EVENT_CENSORED,
            h_c_step[i],
            prev_step_,
            h_c_time[i],
            prev_time_ps_,
            i,
            h_a_type[i],
            scf,
            scd,
            mxcd - mxcf,
            mycd - mycf,
            mzcd - mzcf,
            h_cand_cnt[i],
            q_ev);
        }
      }
    }
    fflush(fid_events_);
  }

  if (fid_ws_ != nullptr) {
    fclose(fid_ws_);
    fid_ws_ = nullptr;
  }
  if (fid_events_ != nullptr) {
    fclose(fid_events_);
    fid_events_ = nullptr;
  }
  if (fid_sites_ != nullptr) {
    fclose(fid_sites_);
    fid_sites_ = nullptr;
  }
}
