#pragma once
// Port of deployment/following_strategies/{following_strategy,attractive_follow,no_follow}.py

#include "beacons/beacon.hpp"
#include "environment.hpp"
#include "helpers.hpp"

#include <deque>
#include <exception>
#include <vector>

class Min;
class SCS;

// Raised when there are no more beacons to follow, i.e. the MIN has arrived
// sufficiently close to its target.
struct AtTargetException : std::exception {
  const char* what() const noexcept override { return "AtTargetException"; }
};

class FollowingStrategy {
 public:
  static constexpr double MAX_FOLLOWING_SPEED = 2;
  static constexpr double MIN_RSSI_SWITCH_BEACON = 0.95;

  virtual ~FollowingStrategy() = default;

  virtual void prepare_following(Min& MIN, const std::vector<Beacon*>& beacons, SCS& SCS_) = 0;
  // Throws AtTargetException when the final target is reached.
  virtual Vec2 get_following_velocity(Min& MIN, const std::vector<Beacon*>& beacons,
                                      const Env& ENV) = 0;

  Beacon* target = nullptr;

 protected:
  void compute_next_beacon_to_follow();
  bool is_following_final_target() const { return *btf == *target; }

  Beacon* btf = nullptr;  // beacon to follow
  std::deque<Beacon*> beacons_to_follow;
};

// Follows the path of beacons (through the path tree) to the last deployed beacon
class AttractiveFollow : public FollowingStrategy {
 public:
  explicit AttractiveFollow(double K_o) : K_o_(K_o) {}

  void prepare_following(Min& MIN, const std::vector<Beacon*>& beacons, SCS& SCS_) override;
  Vec2 get_following_velocity(Min& MIN, const std::vector<Beacon*>& beacons,
                              const Env& ENV) override;

 private:
  double K_o_;
};

// For 1D deployment: the MIN spawns at its target, so it starts exploring immediately
class NoFollow : public FollowingStrategy {
 public:
  void prepare_following(Min&, const std::vector<Beacon*>&, SCS&) override { target = nullptr; }
  Vec2 get_following_velocity(Min&, const std::vector<Beacon*>&, const Env&) override {
    throw AtTargetException();
  }
};
