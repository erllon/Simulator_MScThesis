#pragma once
// Port of beacons/MIN/min.py (the deployable micro drone). Plotting is done from the
// recorded trajectories in plotting.cpp, not from the Min itself.

#include "beacons/beacon.hpp"
#include "beacons/range_sensor.hpp"
#include "deployment/deployment_fsm.hpp"

#include <memory>
#include <optional>
#include <vector>

enum class MinState { SPAWNED = 0, FOLLOWING = 1, EXPLORING = 2, LANDED = 3, NEIGHBOR = 4 };

class SCS;

class Min : public Beacon {
 public:
  Min(int min_id, double range, std::unique_ptr<DeploymentFSM> deployment_strategy, double xi_max,
      double d_perf, double d_none, std::optional<double> d_tau, double K_target = 1,
      double target_threshold = 0.15, double delta_expl_angle = PI / 4);

  void insert_into_environment(const Env& env) override;
  void do_step(const std::vector<Beacon*>& beacons, SCS& scs, const Env& env, double dt);

  // Generates a target point for next_min.
  // *this calculates the vectors pointing away from obstacles and other drones.
  // The vectors pointing away from obstacles forms a total_obstacle_vector, and the
  // target is generated at an angle that is the mean of total_obstacle_vector and the
  // mean of the angles of all the vectors pointing away from the neighboring drones.
  Vec2 generate_target_pos(const std::vector<Beacon*>& beacons, const Env& env,
                           Min& next_min) override;
  void generate_virtual_target();

  // Vectors FROM neighbors TO the drone, scaled so that close neighbors give long vectors
  static std::vector<Vec2> get_neigh_vecs(const Min& m);
  // Vectors pointing away from obstacles, scaled so that close obstacles give long vectors
  static std::vector<Vec2> get_obs_vecs(Min& m, const Env& env);

  std::size_t get_v_traj_length() const { return v_traj.size(); }
  std::size_t get_pos_traj_length() const { return pos_traj.size(); }

  nlohmann::json toJson() const override;
  std::string type_name() const override { return "Min"; }

  double K_target;
  std::unique_ptr<DeploymentFSM> deployment_strategy;
  double target_threshold;
  std::vector<RangeSensor> sensors;
  Vec2 target_pos = Vec2::Zero();
  double target_angle = 0.0;
  Beacon* prev = nullptr;
  double delta_expl_angle;

  Vec2 tot_vec = Vec2::Zero();
  Vec2 obs_vec = Vec2::Zero();
  Vec2 neigh_vec = Vec2::Zero();

  std::optional<Vec2> first_target_pos;
  std::optional<Vec2> final_target_pos;

  // Equivalent of Python's "None until set" attributes
  std::optional<Vec2> prev_pos;
  std::optional<Vec2> delta_pos;

  MinState state = MinState::SPAWNED;
  double heading = 0.0;

  // Recorded history (one entry per simulation step)
  std::vector<Vec2> pos_traj;
  std::vector<double> heading_traj;
  std::vector<MinState> state_traj;
  std::vector<double> v_traj;
  // One column per sample; each column holds xi to/for all previous beacons
  std::vector<std::vector<double>> xi_traj;
};
