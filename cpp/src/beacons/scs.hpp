#pragma once
// Port of beacons/SCS/scs.py (the stationary communication station at the entrance)

#include "beacons/beacon.hpp"
#include "beacons/path_tree.hpp"

class SCS : public Beacon {
 public:
  SCS(int scs_id, double range, double xi_max, double d_perf, double d_none,
      std::optional<double> d_tau)
      : Beacon(scs_id, range, xi_max, d_perf, d_none, d_tau), path_tree(this) {}

  Vec2 generate_target_pos(const std::vector<Beacon*>& beacons, const Env& env,
                           Min& next_min) override;

  nlohmann::json toJson() const override { return {{"Type", "SCS"}, {"ID", ID}}; }
  std::string type_name() const override { return "SCS"; }

  PathTree path_tree;
};
