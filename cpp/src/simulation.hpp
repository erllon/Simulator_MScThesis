#pragma once
// The simulation loop shared by run_1D.py and run_2D.py

#include "beacons/min.hpp"
#include "beacons/scs.hpp"
#include "environment.hpp"

#include <nlohmann/json.hpp>

#include <memory>
#include <vector>

struct SimulationResult {
  std::vector<Beacon*> beacons;     // SCS followed by the landed mins (non-owning)
  nlohmann::json beacons_json;      // the "beacons" entry of the output file
  std::vector<double> uniformity;   // average uniformity after each deployed beacon
  double elapsed_seconds = 0.0;
};

// Deploys the first n_mins of `mins` one by one. If detailed_log is true the 2D log is printed,
// otherwise the shorter 1D log. file_path is only used for logging.
SimulationResult simulate(double dt, std::vector<std::unique_ptr<Min>>& mins, SCS& scs,
                          const Env& env, int n_mins, bool detailed_log,
                          const std::string& file_path = "");

// Assembles the complete content of the output .json file
nlohmann::json make_output_json(const Env& env, const SimulationResult& result,
                                const nlohmann::json& parameters);
