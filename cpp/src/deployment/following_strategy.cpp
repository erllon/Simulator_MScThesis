#include "deployment/following_strategy.hpp"

#include "beacons/min.hpp"
#include "beacons/scs.hpp"
#include "deployment/deployment_helpers.hpp"

#include <iostream>
#include <stdexcept>

void FollowingStrategy::compute_next_beacon_to_follow() {
  if (beacons_to_follow.empty()) {
    throw std::logic_error("FollowingStrategy: no more beacons to follow");
  }
  btf = beacons_to_follow.front();
  beacons_to_follow.pop_front();
}

void AttractiveFollow::prepare_following(Min& MIN, const std::vector<Beacon*>& beacons,
                                         SCS& SCS_) {
  target = beacons.back();
  std::cout << MIN.ID << " targeting " << target->ID << "\n";
  const std::vector<Beacon*> path = SCS_.path_tree.get_beacon_path_to_target(target->ID);
  beacons_to_follow.assign(path.begin(), path.end());
  SCS_.path_tree.add_node(&MIN, target->ID);
  compute_next_beacon_to_follow();
}

Vec2 AttractiveFollow::get_following_velocity(Min& MIN, const std::vector<Beacon*>& beacons,
                                              const Env& ENV) {
  const double curr_RSSI = MIN.get_xi_to_other_from_model(*btf);
  const bool at_switch_rssi = curr_RSSI >= MIN_RSSI_SWITCH_BEACON * MIN.xi_max;
  if (is_following_final_target()) {
    if (at_switch_rssi) {
      throw AtTargetException();
    }
  } else if (at_switch_rssi) {
    compute_next_beacon_to_follow();
  }

  std::vector<double> xi_is;
  xi_is.reserve(beacons.size());
  for (const Beacon* b : beacons) {
    xi_is.push_back(MIN.get_xi_to_other_from_model(*b));
  }
  MIN.xi_traj.push_back(xi_is);
  MIN.compute_neighbors(beacons);

  const Vec2 F_o = get_obstacle_forces(K_o_, MIN, ENV);
  const Vec2 F_att = -MIN.K_target * (MIN.pos - btf->pos);
  const Vec2 F = F_o + F_att;
  // TODO (from the Python version): return a non-zero net force when the MIN the deployed MIN
  // is following is the target (to ensure that we travel further into the environment)
  return MAX_FOLLOWING_SPEED * normalize(F);
}
