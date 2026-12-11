#pragma once
// Port of deployment/exploration_strategies/{exploration_strategy,line_explore,
// potential_fields_explore}.py

#include "beacons/beacon.hpp"
#include "environment.hpp"
#include "helpers.hpp"

#include <exception>
#include <vector>

class Min;

// Raised when the exploring MIN fulfills its landing condition
struct AtLandingConditionException : std::exception {
  const char* what() const noexcept override { return "AtLandingConditionException"; }
};

class ExplorationStrategy {
 public:
  static constexpr double MAX_EXPLORATION_SPEED = 2;
  static constexpr double MIN_RSSI_BEFORE_LAND = 0.22;

  virtual ~ExplorationStrategy() = default;

  // Throws AtLandingConditionException when the MIN should land.
  virtual Vec2 get_exploration_velocity(Min& MIN, const std::vector<Beacon*>& beacons,
                                        const Env& ENV) = 0;
  // In 1D the MIN explores from where it was spawned, otherwise a target is first generated
  virtual bool is_line_explore() const { return false; }
};

enum class LineExploreKind { ONE_DIM_GLOBAL = 1, TWO_DIM_GLOBAL = 2, ONE_DIM_LOCAL = 3, TWO_DIM_LOCAL = 4 };

class LineExplore : public ExplorationStrategy {
 public:
  explicit LineExplore(double K_o = 1, double force_threshold = 0.1,
                       LineExploreKind kind = LineExploreKind::ONE_DIM_GLOBAL)
      : K_o(K_o), force_threshold(force_threshold), kind(kind) {}

  Vec2 get_exploration_velocity(Min& MIN, const std::vector<Beacon*>& beacons,
                                const Env& ENV) override;
  bool is_line_explore() const override { return true; }

  double K_o;
  double force_threshold;
  LineExploreKind kind;  // not used by the (1D local) implementation, kept from the Python version
};

class PotentialFieldsExplore : public ExplorationStrategy {
 public:
  enum class Target { POINT, LINE };

  explicit PotentialFieldsExplore(double K_n = 1, double K_o = 1, double min_force_threshold = 0.5,
                                  double rssi_threshold = 0.2, Target target = Target::LINE)
      : K_n_(K_n),
        K_o_(K_o),
        min_force_threshold_(min_force_threshold),
        point_or_line_(target),
        RSSI_threshold_(rssi_threshold) {}

  Vec2 get_exploration_velocity(Min& MIN, const std::vector<Beacon*>& beacons,
                                const Env& ENV) override;

  static Vec2 get_repulsive_force(double K_o, Min& MIN, const Env& ENV);
  static Vec2 get_attractive_force(double K_target, const Min& MIN);

 private:
  double K_n_;
  double K_o_;
  double min_force_threshold_;
  Target point_or_line_;
  double RSSI_threshold_;  // only used for a value the Python version never reads
};
