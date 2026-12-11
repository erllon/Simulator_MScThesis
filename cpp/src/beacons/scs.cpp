#include "beacons/scs.hpp"

#include "beacons/min.hpp"

Vec2 SCS::generate_target_pos(const std::vector<Beacon*>& /*beacons*/, const Env& /*env*/,
                              Min& next_min) {
  const double angle = PI / 15;
  next_min.target_pos = polar_to_vec(range, angle);
  next_min.target_angle = angle;
  next_min.first_target_pos = next_min.target_pos;
  return next_min.target_pos;
}
