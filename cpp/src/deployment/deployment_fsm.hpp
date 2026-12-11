#pragma once
// Port of deployment/deployment_fsm.py
//
// SPAWNED -> FOLLOWING -> EXPLORING -> LANDED

#include "deployment/exploration_strategy.hpp"
#include "deployment/following_strategy.hpp"

#include <memory>
#include <utility>
#include <vector>

class Min;
class SCS;

class DeploymentFSM {
 public:
  DeploymentFSM(std::unique_ptr<FollowingStrategy> following_strategy,
                std::unique_ptr<ExplorationStrategy> exploration_strategy)
      : fs_(std::move(following_strategy)), es_(std::move(exploration_strategy)) {}

  Vec2 get_velocity_vector(Min& MIN, const std::vector<Beacon*>& beacons, SCS& SCS_,
                           const Env& ENV);

  const Beacon* get_target() const { return fs_->target; }
  ExplorationStrategy& get_expl_strategy() { return *es_; }

 private:
  std::unique_ptr<FollowingStrategy> fs_;
  std::unique_ptr<ExplorationStrategy> es_;
};
