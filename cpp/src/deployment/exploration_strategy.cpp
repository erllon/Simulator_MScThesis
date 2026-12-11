#include "deployment/exploration_strategy.hpp"

#include "beacons/min.hpp"
#include "deployment/deployment_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {

Vec2 clamp_norm(const Vec2& F, double limit) {
  const double norm_F = F.norm();
  if (norm_F > limit) {
    return limit * F / norm_F;
  }
  return F;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// LineExplore (1D, "local" variant)
// ---------------------------------------------------------------------------------------------
Vec2 LineExplore::get_exploration_velocity(Min& MIN, const std::vector<Beacon*>& beacons,
                                           const Env& /*ENV*/) {
  const std::size_t nb = beacons.size();
  std::vector<double> xi_is(nb);
  for (std::size_t k = 0; k < nb; ++k) {
    xi_is[k] = MIN.get_xi_to_other_from_model(*beacons[k]);
  }
  MIN.xi_traj.push_back(xi_is);

  // Indices of beacons that are neighbors, and of those that are strong enough to land next to
  std::vector<std::size_t> neigh_indices_within_landing_threshold, actual_neigh_indices;
  for (std::size_t k = 0; k < nb; ++k) {
    if (xi_is[k] > MIN_RSSI_BEFORE_LAND * MIN.xi_max) {
      neigh_indices_within_landing_threshold.push_back(k);
    }
    if (xi_is[k] > Beacon::RSSI_THRESHOLD_NEIGHBORS * MIN.xi_max) {
      actual_neigh_indices.push_back(k);
    }
  }

  if (neigh_indices_within_landing_threshold.empty()) {
    std::cout << MIN.ID << " landed due to RSSI below threshold\n";
    throw AtLandingConditionException();
  }

  // m: the neighbor furthest into the environment (first one if several are equally far)
  std::size_t m = actual_neigh_indices.front();
  for (std::size_t k : actual_neigh_indices) {
    if (beacons[k]->pos.x() > beacons[m]->pos.x()) {
      m = k;
    }
  }

  // In the Python version the constants are k_is = a_is = one-hot at m, which makes the
  // assertion on k_i and a_i hold trivially, and reduces the force to a single term.
  const double dist_m = std::abs(MIN.pos.x() - beacons[m]->pos.x());
  const double derivative_RSSI =
      (MIN.d_perf < dist_m && dist_m < MIN.d_none)
          ? -(MIN.xi_max / 2) * MIN.omega * std::sin(MIN.omega * dist_m + MIN.phi)
          : 0.0;
  const double beta_m = derivative_RSSI;  // a_m = 1
  Vec2 F = Vec2(-(MIN.pos.x() - (beacons[m]->pos.x() + xi_is[m]) * (1 - beta_m)), 0.0);

  F = clamp_norm(F, 3);
  if (F.norm() <= force_threshold) {
    std::cout << "Landed due to too low force\n";
    throw AtLandingConditionException();
  }
  return F;
}

// ---------------------------------------------------------------------------------------------
// PotentialFieldsExplore (2D)
// ---------------------------------------------------------------------------------------------
Vec2 PotentialFieldsExplore::get_exploration_velocity(Min& MIN,
                                                      const std::vector<Beacon*>& beacons,
                                                      const Env& ENV) {
  std::vector<double> xi_is;
  xi_is.reserve(beacons.size());
  for (const Beacon* b : beacons) {
    xi_is.push_back(MIN.get_xi_to_other_from_model(*b));
  }
  MIN.xi_traj.push_back(xi_is);
  MIN.compute_neighbors(beacons);

  if (MIN.prev_pos) {
    MIN.delta_pos = MIN.pos - *MIN.prev_pos;
  }

  const Vec2 F_att = get_attractive_force(K_n_, MIN);
  const Vec2 F_rep = get_repulsive_force(K_o_, MIN, ENV);
  const Vec2 F_sum = F_att + F_rep;

  bool any_neigh_strong = false;
  bool any_neigh_weak = false;
  for (const Beacon* n : MIN.neighbors) {
    const double xi = MIN.get_xi_to_other_from_model(*n);
    any_neigh_strong |= xi >= MIN_RSSI_BEFORE_LAND * MIN.xi_max;
    any_neigh_weak |= xi < MIN_RSSI_BEFORE_LAND * MIN.xi_max;
  }

  if (F_sum.norm() > min_force_threshold_ && any_neigh_strong) {
    if (point_or_line_ == Target::LINE && MIN.delta_pos) {
      MIN.generate_virtual_target();
    }
    MIN.prev_pos = MIN.pos;
    return F_sum.norm() < MAX_EXPLORATION_SPEED ? F_sum : MAX_EXPLORATION_SPEED * normalize(F_sum);
  }

  if (F_sum.norm() <= min_force_threshold_) {
    std::cout << "Too small force\n";
  }
  if (any_neigh_weak) {
    std::cout << "Too low RSSI\n";
  }
  throw AtLandingConditionException();
}

Vec2 PotentialFieldsExplore::get_repulsive_force(double K_o, Min& MIN, const Env& ENV) {
  return get_generic_force_vector(get_vecs_to_obs(MIN, ENV), K_o, MIN.range);
}

Vec2 PotentialFieldsExplore::get_attractive_force(double K_target, const Min& MIN) {
  return -K_target * (MIN.pos - MIN.target_pos);
}
