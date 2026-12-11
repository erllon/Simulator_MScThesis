#include "deployment/deployment_helpers.hpp"

#include "beacons/min.hpp"

std::vector<Vec2> get_vecs_to_obs(Min& MIN, const Env& ENV) {
  for (RangeSensor& s : MIN.sensors) {
    s.sense(MIN, ENV);
  }
  std::vector<Vec2> vecs_to_obs;
  for (const RangeSensor& s : MIN.sensors) {
    if (s.measurement.is_valid()) {
      vecs_to_obs.push_back(rot_z_mat(MIN.heading) * rot_z_mat(s.host_relative_angle) *
                            polar_to_vec(s.measurement.get_val(), s.measurement.get_angle()));
    }
  }
  return vecs_to_obs;
}

Vec2 get_obstacle_forces(double K_o, Min& MIN, const Env& ENV) {
  return get_generic_force_vector(get_vecs_to_obs(MIN, ENV), K_o, MIN.range);
}

Vec2 get_generic_force_vector(const std::vector<Vec2>& vecs, double gain, double d_o) {
  Vec2 F = Vec2::Zero();
  for (const Vec2& vec : vecs) {
    const double n = vec.norm();
    if (n < d_o) {
      F += -gain * vec / (n * n * n) * (1 / n - 1 / d_o);
    }
  }
  return F;
}
