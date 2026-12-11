#include "beacons/range_sensor.hpp"

#include "beacons/min.hpp"

#include <cmath>

void RangeSensor::sense(const Min& host, const Env& environment) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  if (environment.obstacle_corners.empty()) {
    measurement = RangeReading(inf);
    return;
  }

  std::pair<double, double> best{inf, std::numeric_limits<double>::quiet_NaN()};
  bool first = true;
  for (const ObstaclePolygon& corners : environment.obstacle_corners) {
    const auto res = sense_aux(host, corners);
    if (first || res.first < best.first) {  // like Python's min(): first minimum wins
      best = res;
      first = false;
    }
  }
  measurement = RangeReading(best.first, best.second);
}

std::pair<double, double> RangeSensor::sense_aux(const Min& host, const ObstaclePolygon& corners) const {
  constexpr double inf = std::numeric_limits<double>::infinity();

  const int num_of_rays = 5;  // 5 rays total, 2 pairs + "0-angle"
  const double fov_angle = 27.0 * PI / 180.0;  // Total field-of-view
  const double start_ang = -fov_angle / 2.0;
  const double delta_ang = (num_of_rays == 1) ? 0.0 : fov_angle / (num_of_rays - 1);

  double best_length = inf;
  double best_angle = std::numeric_limits<double>::quiet_NaN();

  const std::size_t n = corners.size();
  for (int i = 0; i < num_of_rays; ++i) {
    const double current_ray_angle = start_ang + i * delta_ang;
    const Vec2 A_1 = polar_to_vec(1.0, host_relative_angle + host.heading + current_ray_angle);

    // Every line segment of the obstacle, including the one from the last to the first corner
    for (std::size_t j = 0; j < n; ++j) {
      const Vec2& x1 = corners[j];
      const Vec2& x2 = corners[(j + 1) % n];

      // Solve [A_1, (x1 - x2)] * t = x1 - pos for t (2x2 system, Cramer's rule)
      const Vec2 A_2 = x1 - x2;
      const Vec2 b = x1 - host.pos;
      const double det = A_1.x() * A_2.y() - A_2.x() * A_1.y();
      if (det == 0.0) {
        continue;  // singular (parallel) -> np.linalg.LinAlgError in the Python version
      }
      const double t0 = (b.x() * A_2.y() - A_2.x() * b.y()) / det;
      const double t1 = (A_1.x() * b.y() - A_1.y() * b.x()) / det;

      if (t0 >= 0 && t1 >= 0 && t0 <= max_range && t1 <= 1) {
        // NB: as in the Python version the length is the norm of (t0, t1)
        const double length = std::hypot(t0, t1);
        if (length < best_length) {
          best_length = length;
          best_angle = current_ray_angle;
        }
      }
    }
  }
  return {best_length, best_angle};
}
