#include "simulation.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>

namespace {

double average_uniformity(const std::vector<Beacon*>& beacons) {
  double sum = 0.0;
  for (const Beacon* b : beacons) {
    sum += b->calc_uniformity();
  }
  return sum / static_cast<double>(beacons.size());
}

std::string neighbor_ids(const Beacon& b) {
  std::string s = "[";
  for (std::size_t k = 0; k < b.neighbors.size(); ++k) {
    s += (k ? ", " : "") + std::to_string(b.neighbors[k]->ID);
  }
  return s + "]";
}

// Guards against a min that never lands (the Python version would loop forever)
constexpr long long MAX_STEPS_PER_MIN = 10'000'000;

}  // namespace

SimulationResult simulate(double dt, std::vector<std::unique_ptr<Min>>& mins, SCS& scs,
                          const Env& env, int n_mins, bool detailed_log,
                          const std::string& file_path) {
  SimulationResult res;
  res.beacons_json = nlohmann::json::array();

  scs.insert_into_environment(env);
  res.beacons = {&scs};
  res.beacons_json.push_back(scs.toJson());

  mins[0]->prev = &scs;
  scs.generate_target_pos(res.beacons, env, *mins[0]);
  res.uniformity.push_back(average_uniformity(res.beacons));

  const auto tic = std::chrono::steady_clock::now();

  for (int i = 0; i < n_mins; ++i) {
    Min& m = *mins[i];
    if (detailed_log) {
      std::cout << "file: " << file_path << "\n";
    }
    m.insert_into_environment(env);
    long long steps = 0;
    while (m.state != MinState::LANDED) {
      m.do_step(res.beacons, scs, env, dt);
      if (++steps > MAX_STEPS_PER_MIN) {
        throw std::runtime_error("Min " + std::to_string(m.ID) + " did not land within " +
                                 std::to_string(MAX_STEPS_PER_MIN) + " steps");
      }
    }
    if (i < static_cast<int>(mins.size()) - 1) {  // If i is not the index of the last min
      mins[i + 1]->prev = &m;
    }
    res.beacons.push_back(&m);
    res.beacons_json.push_back(m.toJson());
    for (Beacon* b : res.beacons) {
      b->compute_neighbors(res.beacons);
    }
    // The vectors generated for min i-1 were (by min i) completed when min i landed
    if (dynamic_cast<Min*>(res.beacons[i]) != nullptr) {
      const Min& vm = static_cast<const Min&>(*res.beacons[i]);
      res.beacons_json[i]["vectors"] = {
          {"tot_vec", {vm.tot_vec.x(), vm.tot_vec.y()}},
          {"obs_vec", {vm.obs_vec.x(), vm.obs_vec.y()}},
          {"neigh_vec", {vm.neigh_vec.x(), vm.neigh_vec.y()}}};
    }

    res.uniformity.push_back(average_uniformity(res.beacons));

    const Beacon& last = *res.beacons[res.beacons.size() - 1];
    const Beacon& second_last = *res.beacons[res.beacons.size() - 2];
    std::cout << "min " << m.ID << " landed at pos\t\t\t " << vec_to_string(m.pos) << "\n";
    if (detailed_log) {
      std::cout << "min " << m.ID << " tot_vec = " << vec_to_string(m.tot_vec) << "\n";
    }
    std::cout << "distance between n+1 and n = " << (last.pos - second_last.pos).norm() << "\n";
    if (detailed_log) {
      std::cout << "min " << m.ID << " target\t\t\t\t " << vec_to_string(m.target_pos) << "\n";
    }
    std::cout << "min " << m.ID << " neighbors: " << neighbor_ids(m) << "\n";
    if (detailed_log) {
      if (const Beacon* target = m.deployment_strategy->get_target()) {
        std::cout << "Its target now has " << target->neighbors.size() << " neighs\n";
      }
      std::cout << "uniformity after min " << m.ID
                << " landed: " << res.uniformity.back() << "\n";
    }
    std::cout << "------------------\n";
  }

  res.elapsed_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tic).count();
  return res;
}

nlohmann::json make_output_json(const Env& env, const SimulationResult& result,
                                const nlohmann::json& parameters) {
  return {{"parameters", parameters},
          {"environment", nlohmann::json::array({env.toJson()})},
          {"beacons", result.beacons_json},
          {"uniformity", result.uniformity}};
}
