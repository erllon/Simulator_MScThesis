// Port of run_2D.py: simulates the novel incremental deployment scheme proposed for 2D.

#include "apps/common.hpp"
#include "beacons/min.hpp"
#include "beacons/scs.hpp"
#include "deployment/deployment_fsm.hpp"
#include "scene.hpp"
#include "simulation.hpp"

#ifdef SIM_ENABLE_PLOTTING
#include "plotting.hpp"
#endif

#include <algorithm>
#include <iostream>
#include <memory>

int main(int argc, char** argv) {
  const CliOptions cli = parse_cli(argc, argv);
  if (cli.seed) seed_rng(*cli.seed);

  // ---- Environment initialization ------------------------------------------------------------
  const auto envs = predefined_environments();
  const std::string env_name = cli.env.value_or("open_uniformity_comp");
  const auto it = envs.find(env_name);
  if (it == envs.end()) {
    std::cerr << "Unknown environment '" << env_name << "'. Available:";
    for (const auto& kv : envs) std::cerr << " " << kv.first;
    std::cerr << "\n";
    return 2;
  }
  const Env env(Vec2(0, 0), it->second);

  // ---- Parameter initialization --------------------------------------------------------------
  const double max_range = 2;
  const double xi_max = 1;
  const double d_perf = 0.1;
  const double d_none = 2.8;
  const double d_tau = 2;
  const double delta_expl_angle = cli.delta_expl_angle.value_or(PI / 4);
  const double K_o = 1.2;

  const int N_mins = 50;
  const std::string file_path = cli.out.value_or("json_files/test_2D.json");
  const double dt = 0.01;

  SCS scs(Beacon::get_ID(), max_range, xi_max, d_perf, d_none, d_tau);

  // Potential fields exploration
  std::vector<std::unique_ptr<Min>> mins;
  for (int i = 0; i < N_mins; ++i) {
    mins.push_back(std::make_unique<Min>(
        Beacon::get_ID(), max_range,
        std::make_unique<DeploymentFSM>(
            std::make_unique<AttractiveFollow>(K_o),
            std::make_unique<PotentialFieldsExplore>(
                /*K_n=*/1, K_o, /*min_force_threshold=*/0.5, /*rssi_threshold=*/0.2,
                PotentialFieldsExplore::Target::LINE)),
        xi_max, d_perf, d_none, d_tau, /*K_target=*/1, /*target_threshold=*/0.15,
        delta_expl_angle));
  }

  SimulationResult result = simulate(dt, mins, scs, env, N_mins, /*detailed_log=*/true, file_path);

  for (Beacon* b : result.beacons) {
    b->compute_neighbors(result.beacons);
    std::cout << "Beacon ID " << b->ID << ", neighbors: [";
    for (std::size_t k = 0; k < b->neighbors.size(); ++k) {
      std::cout << (k ? ", " : "") << b->neighbors[k]->ID;
    }
    std::cout << "]\n";
  }
  const Beacon* fewest = *std::min_element(
      result.beacons.begin(), result.beacons.end(),
      [](const Beacon* a, const Beacon* b) { return a->neighbors.size() < b->neighbors.size(); });
  std::cout << "minimum number of neighbors: " << fewest->to_string() << "\n";
  std::cout << "Total elapsed time for simulation: " << result.elapsed_seconds << "\n";

  const nlohmann::json parameters = {
      {"N_mins", result.beacons.size() - 1},  // so that it works when deploying unknown number of mins
      {"Max_range", max_range},
      {"K_o", K_o},
      {"xi_max", xi_max},
      {"d_perf", d_perf},
      {"d_none", d_none},
      {"d_tau", d_tau},
      {"delta_expl_angle", delta_expl_angle}};

  const nlohmann::json data = make_output_json(env, result, parameters);
  write_json_file(file_path, data);
  std::cout << "Wrote " << file_path << "\n";

#ifdef SIM_ENABLE_PLOTTING
  if (cli.plot) {
    try {
      const PlotScene scene = scene_from_json(data);
      const std::string name = file_path.substr(0, file_path.size() - 5);  // strip ".json"
      plot_deployment(scene, "Deployment " + name, /*show_vectors=*/true, name + "_deployment.png",
                      /*interactive=*/cli.show);
      if (cli.all_plots) {
        plot_properties(scene, "Properties " + name, /*xi_all_mins=*/true);
        plot_uniformity(scene.uniformity, "Uniformity " + name);
      }
      if (cli.show) {
        show_figures();
      }
    } catch (const std::exception& e) {
      std::cerr << "Plotting failed: " << e.what()
                << "\n(Is gnuplot installed and on PATH? Run with --no-plot to skip plotting.)\n";
      return 1;
    }
  }
#endif
  return 0;
}
