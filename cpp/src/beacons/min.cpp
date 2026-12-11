#include "beacons/min.hpp"

#include "beacons/scs.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>

Min::Min(int min_id, double range, std::unique_ptr<DeploymentFSM> deployment_strategy,
         double xi_max, double d_perf, double d_none, std::optional<double> d_tau, double K_target,
         double target_threshold, double delta_expl_angle)
    : Beacon(min_id, range, xi_max, d_perf, d_none, d_tau),
      K_target(K_target),
      deployment_strategy(std::move(deployment_strategy)),
      target_threshold(target_threshold),
      delta_expl_angle(delta_expl_angle) {
  for (int ang = 0; ang < 360; ang += 90) {
    sensors.emplace_back(range, ang);
  }
}

void Min::insert_into_environment(const Env& env) {
  Beacon::insert_into_environment(env);
  state = MinState::SPAWNED;
  heading = 0;
  pos_traj = {pos};
  heading_traj = {heading};
  state_traj = {state};
  v_traj = {0.0};
  xi_traj = {std::vector<double>(static_cast<std::size_t>(ID), 0.0)};  // xi to/for all prev drones
}

void Min::do_step(const std::vector<Beacon*>& beacons, SCS& scs, const Env& env, double dt) {
  const Vec2 v = deployment_strategy->get_velocity_vector(*this, beacons, scs, env);
  prev_pos = pos;
  pos = euler_int(pos, v, dt);
  delta_pos = pos - *prev_pos;
  const double psi_ref = get_vector_angle(v);
  const double tau = 0.1;
  heading = euler_int(heading, (1 / tau) * get_smallest_signed_angle(psi_ref - heading), dt);
  pos_traj.push_back(pos);
  heading_traj.push_back(heading);
  state_traj.push_back(state);
  v_traj.push_back(v.norm());
}

Vec2 Min::generate_target_pos(const std::vector<Beacon*>& beacons, const Env& env,
                              Min& next_min) {
  compute_neighbors(beacons);

  // Computing vectors FROM neighbors TO drone
  const std::vector<Vec2> vecs_from_neighs = get_neigh_vecs(*this);
  if (vecs_from_neighs.empty()) {
    // The Python version fails with an IndexError here
    throw std::runtime_error("Min " + std::to_string(ID) +
                             " has no neighbors, cannot generate a target");
  }
  // The vector with the largest norm corresponds to the closest neighbor
  const Vec2 tot_vec_from_neigh = *std::max_element(
      vecs_from_neighs.begin(), vecs_from_neighs.end(),
      [](const Vec2& a, const Vec2& b) { return a.norm() < b.norm(); });

  // Calculating vectors FROM drone TO obstacles
  const std::vector<Vec2> vecs_from_obs = get_obs_vecs(*this, env);

  double expl_ang = 0;
  if (!vecs_from_obs.empty()) {  // If obstacles present
    Vec2 tot_vec_from_obs = Vec2::Zero();
    for (const Vec2& v : vecs_from_obs) {
      tot_vec_from_obs += v;
    }
    const double ang_tot_vec_from_obs = get_vector_angle(tot_vec_from_obs);
    obs_vec = polar_to_vec(1, ang_tot_vec_from_obs);

    const Vec2 tot_vec_comb = 0.5 * tot_vec_from_obs + 0.5 * tot_vec_from_neigh;
    expl_ang = get_vector_angle(tot_vec_comb);
  } else {
    // If no obstacles present in range of drone
    expl_ang = get_vector_angle(tot_vec_from_neigh);
  }

  const double rand = uniform(-1, 1) * delta_expl_angle;
  std::cout << "Drone " << ID << " generating target for drone " << next_min.ID << "\n";
  std::cout << "expl_ang from drone " << ID << ": " << expl_ang * 180.0 / PI << "\n";
  std::cout << "rand from drone " << ID << ": " << rand * 180.0 / PI << "\n";
  next_min.target_angle = expl_ang + rand;

  tot_vec = polar_to_vec(1, expl_ang);
  neigh_vec = tot_vec_from_neigh;

  // Could increase the distance the target point is generated at, to increase the force
  // applied to the min. It is the fact that the distance is 1 that the force is not
  // saturated when entering the exploration phase
  const Vec2 target_pos_new = pos + polar_to_vec(1, next_min.target_angle);

  if (!next_min.first_target_pos) {
    next_min.first_target_pos = target_pos_new;
    std::cout << "first_target: " << vec_to_string(*next_min.first_target_pos) << "\n";
  }

  next_min.target_pos = target_pos_new;
  return target_pos_new;
}

void Min::generate_virtual_target() {
  target_pos += polar_to_vec(delta_pos->norm(), target_angle);
  final_target_pos = target_pos;
}

std::vector<Vec2> Min::get_neigh_vecs(const Min& m) {
  std::vector<Vec2> vecs_from_neighs;
  for (const Beacon* n : m.neighbors) {
    const Vec2 to_other = m.get_vec_to_other(*n);
    if (to_other.x() != 0.0 || to_other.y() != 0.0) {
      const Vec2 vec_from_neigh = -to_other;
      const double dist = vec_from_neigh.norm();
      const double scaling = m.d_tau.value();  // only defined for 2D deployment
      vecs_from_neighs.push_back(((scaling - dist) / scaling) * m.range *
                                 normalize(vec_from_neigh));
    }
  }
  return vecs_from_neighs;
}

std::vector<Vec2> Min::get_obs_vecs(Min& m, const Env& env) {
  std::vector<Vec2> vecs_from_obs;
  for (RangeSensor& s : m.sensors) {
    // Each sensor will now have/know the smallest distance to an obstacle and at what angle
    s.sense(m, env);
    if (!s.measurement.is_valid()) {
      continue;
    }
    const double length = s.measurement.get_val();
    const double angle_sensor_frame = s.measurement.get_angle();
    const Vec2 meas_vec_sensor_frame = polar_to_vec(length, angle_sensor_frame);
    const Vec2 meas_vec_world_frame =
        rot_z_mat(m.heading) * rot_z_mat(s.host_relative_angle) * meas_vec_sensor_frame;
    const Vec2 vec_away_from_obs = -meas_vec_world_frame;
    const double angle_world_frame = angle_sensor_frame + m.heading + s.host_relative_angle;
    const double meas_length = polar_to_vec(length, angle_world_frame).norm();

    // Scaling so that obstacles that are close to the drone produce larger vectors
    vecs_from_obs.push_back((m.range - meas_length) * m.range * normalize(vec_away_from_obs));
  }
  return vecs_from_obs;
}

nlohmann::json Min::toJson() const {
  using nlohmann::json;

  json neigh_ids = json::array();
  for (const Beacon* n : neighbors) {
    neigh_ids.push_back(n->ID);
  }

  json xs = json::array(), ys = json::array();
  for (const Vec2& p : pos_traj) {
    xs.push_back(p.x());
    ys.push_back(p.y());
  }

  // xi_traj is stored as (ID x samples): one row per previous beacon
  json xi_rows = json::array();
  if (!xi_traj.empty()) {
    for (std::size_t row = 0; row < xi_traj.front().size(); ++row) {
      json r = json::array();
      for (const auto& col : xi_traj) {
        r.push_back(col[row]);
      }
      xi_rows.push_back(r);
    }
  }

  json states = json::array();
  for (MinState s : state_traj) {
    states.push_back(static_cast<int>(s));
  }

  return {{"Type", "MIN"},
          {"ID", ID},
          {"Neighbor IDs", neigh_ids},
          {"pos_traj", json::array({xs, ys})},
          {"force_traj", v_traj},
          {"heading_traj", heading_traj},
          {"xi_traj", xi_rows},
          {"state_traj", states},
          {"vectors", json::object()}};
}
