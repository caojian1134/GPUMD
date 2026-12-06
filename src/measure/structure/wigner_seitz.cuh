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

#pragma once
#include "measure/action.cuh"
#include "model/box.cuh"
#include "utilities/gpu_scan.cuh"
#include "utilities/gpu_vector.cuh"
#include <cstdio>
#include <string>
#include <vector>

class Atom;
class Force;
class Group;
class Integrate;

class WignerSeitz : public Action
{
public:
  WignerSeitz(const std::vector<std::string>& tokens, Atom& atom);

  virtual void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force);

  virtual void end_of_step(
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
    Force& force);

  virtual void post_run(
    Atom& atom,
    Box& box,
    Integrate& integrate,
    const int number_of_steps,
    const double time_step,
    const double temperature);

private:
  int sampling_interval_ = 10;
  int dwell_steps_ = 5;
  int output_events_ = 1;
  int output_sites_ = 0;
  int affine_ = 1;
  int run_id_ = 0;
  int num_sites_ = 0;
  int num_atoms_init_ = 0;
  int num_active_types_ = 0;
  std::vector<int> global_to_active_;
  bool use_cell_list_ = false;
  int ref_bins_[3] = {1, 1, 1};
  double rc_cell_ = 3.0;
  double time_step_natural_ = 0.0;
  bool first_sample_done_ = false;

  bool had_unrecovered_defect_ = false;
  int rec_cand_count_ = 0;
  int is_recovered_conf_ = 0;
  int rec_start_step_ = 0;
  double rec_start_time_ps_ = 0.0;
  int prev_step_ = 0;
  double prev_time_ps_ = 0.0;
  double run_start_time_ps_ = 0.0;

  Box ref_box_;
  std::string ref_filename_;
  std::vector<std::string> type_symbols_;
  std::vector<double> ref_pos_cpu_;
  std::vector<int> ref_type_cpu_;
  std::vector<int> event_int_cpu_;
  std::vector<double> event_dbl_cpu_;
  std::vector<int> event_order_cpu_;
  std::vector<int> site_int_cpu_;
  std::vector<int> site_order_cpu_;

  FILE* fid_ws_ = nullptr;
  FILE* fid_events_ = nullptr;
  FILE* fid_sites_ = nullptr;

  GPU_Vector<int> global_to_active_gpu_;
  GPU_Vector<double> ref_pos_gpu_;
  GPU_Vector<int> ref_type_gpu_;
  GPU_Exclusive_Scan ref_cell_scan_;
  GPU_Vector<int> ref_cell_count_;
  GPU_Vector<int> ref_cell_count_sum_;
  GPU_Vector<int> ref_cell_contents_;

  GPU_Vector<int> init_site_;
  GPU_Vector<int> init_img_;
  GPU_Vector<int> raw_site_;
  GPU_Vector<int> raw_img_;
  GPU_Vector<int> prev_raw_site_;
  GPU_Vector<int> prev_raw_img_;
  GPU_Vector<int> conf_site_;
  GPU_Vector<int> conf_img_;
  GPU_Vector<int> cand_site_;
  GPU_Vector<int> cand_img_;
  GPU_Vector<int> cand_count_;
  GPU_Vector<int> cand_start_step_;
  GPU_Vector<double> cand_start_time_;
  GPU_Vector<int> pre_rec_site_;
  GPU_Vector<int> pre_rec_img_;
  GPU_Vector<int> last_atom_type_;

  GPU_Vector<int> site_occ_raw_;
  GPU_Vector<int> site_occ_conf_;
  GPU_Vector<int> site_first_raw_;
  GPU_Vector<int> site_second_raw_;
  GPU_Vector<int> site_first_conf_;

  GPU_Vector<int> summary_counts_gpu_;
  GPU_Vector<double> summary_floats_gpu_;
  GPU_Vector<int> event_int_gpu_;
  GPU_Vector<double> event_dbl_gpu_;
  GPU_Vector<int> site_int_gpu_;

  void parse(const std::vector<std::string>& tokens, const Atom& atom);
  void load_reference_xyz(const Box& sim_box);
  void assign_sites_gpu(const Box& cur_box, const Atom& atom, const bool is_pre_run);
  void compute_recovery_rearrangement(
    const GPU_Vector<int>& cur_site,
    const GPU_Vector<int>& cur_img,
    int& n_disp_out,
    double& q_rec_out);
};
