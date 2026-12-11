#pragma once
// Port of beacons/beacon.py

#include "environment.hpp"
#include "helpers.hpp"

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <vector>

class Min;

class Beacon {
 public:
  static constexpr double RSSI_THRESHOLD_NEIGHBORS = 0.2;
  // Important to ensure that this value is greater than
  // ExplorationStrategy::MIN_RSSI_BEFORE_LAND

  static int get_ID() { return id_counter_++; }
  static void reset_ID_counter() { id_counter_ = 0; }

  Beacon(int id, double range, double xi_max, double d_perf, double d_none,
         std::optional<double> d_tau);
  virtual ~Beacon() = default;

  // Beacons are referenced by pointer (neighbors, path tree, ...), so they must not move.
  Beacon(const Beacon&) = delete;
  Beacon& operator=(const Beacon&) = delete;

  virtual void insert_into_environment(const Env& env) { pos = env.entrance_point; }
  // Generates a target position for next_min (see Min / SCS for the details).
  virtual Vec2 generate_target_pos(const std::vector<Beacon*>& beacons, const Env& env,
                                   Min& next_min) = 0;
  virtual nlohmann::json toJson() const = 0;

  void compute_neighbors(const std::vector<Beacon*>& others);
  double get_xi_to_other_from_model(const Beacon& other) const;
  double get_xi_max_decrease() const { return xi_max_decrease; }
  Vec2 get_vec_to_other(const Beacon& other) const { return other.pos - pos; }

  // A smaller "uniformity"-value means that nodes are more uniformly distributed
  double calc_uniformity() const;

  bool operator==(const Beacon& other) const { return ID == other.ID; }
  bool operator!=(const Beacon& other) const { return !(*this == other); }

  std::string to_string() const;
  virtual std::string type_name() const = 0;

  double range;
  Vec2 pos = Vec2::Zero();
  int ID;
  std::vector<Beacon*> neighbors;

  // Parameters of the xi (RSSI) model
  double xi_max;
  double d_perf;
  double d_none;
  std::optional<double> d_tau;
  double omega;
  double phi;
  double xi_max_decrease;

 private:
  static inline int id_counter_ = 0;
};
