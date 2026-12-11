#pragma once
// Port of beacons/MIN/range_sensor.py

#include "environment.hpp"
#include "helpers.hpp"

#include <limits>
#include <utility>

class Min;

class RangeReading {
 public:
  RangeReading() = default;
  explicit RangeReading(double measured_range,
                        double measured_angle = std::numeric_limits<double>::quiet_NaN())
      : range_(measured_range),
        angle_(measured_angle),
        valid_(measured_range != std::numeric_limits<double>::infinity()) {}

  double get_val() const { return range_; }
  double get_angle() const { return angle_; }
  bool is_valid() const { return valid_; }

 private:
  double range_ = std::numeric_limits<double>::infinity();
  double angle_ = std::numeric_limits<double>::quiet_NaN();
  bool valid_ = false;
};

class RangeSensor {
 public:
  // The sensor is mounted on its host (a Min) at angle_deg relative to the host's heading.
  RangeSensor(double max_range, double angle_deg)
      : max_range(max_range), host_relative_angle(angle_deg * PI / 180.0) {}

  void sense(const Min& host, const Env& environment);

  double max_range;
  double host_relative_angle;  // [rad]
  RangeReading measurement;

 private:
  // Returns (distance, angle) to the nearest obstacle edge, (inf, NaN) if there is none in range.
  std::pair<double, double> sense_aux(const Min& host, const ObstaclePolygon& corners) const;
};
