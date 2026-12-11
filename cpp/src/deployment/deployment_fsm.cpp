#include "deployment/deployment_fsm.hpp"

#include "beacons/min.hpp"
#include "beacons/scs.hpp"

#include <iostream>
#include <stdexcept>

Vec2 DeploymentFSM::get_velocity_vector(Min& MIN, const std::vector<Beacon*>& beacons, SCS& SCS_,
                                        const Env& ENV) {
  if (MIN.state == MinState::SPAWNED) {
    fs_->prepare_following(MIN, beacons, SCS_);
    MIN.state = MinState::FOLLOWING;
  }
  if (MIN.state == MinState::FOLLOWING) {
    try {
      return fs_->get_following_velocity(MIN, beacons, ENV);
    } catch (const AtTargetException&) {
      if (!es_->is_line_explore()) {
        // The previous beacon (the SCS or a Min) generates the target for this MIN
        MIN.prev->generate_target_pos(beacons, ENV, MIN);
      }
      MIN.state = MinState::EXPLORING;
      std::cout << MIN.ID << " exploring\n";
    }
  }
  if (MIN.state == MinState::EXPLORING) {
    try {
      return es_->get_exploration_velocity(MIN, beacons, ENV);
    } catch (const AtLandingConditionException&) {
      MIN.state = MinState::LANDED;
      return Vec2::Zero();
    }
  }
  throw std::logic_error("MIN ALREADY LANDED");
}
