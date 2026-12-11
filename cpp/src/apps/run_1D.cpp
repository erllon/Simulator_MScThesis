// Port of run_1D.py: simulates the 1D potential field approach.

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
  const Env env(Vec2(0, 0), {});

  // ---- Parameter initialization --------------------------------------------------------------
  const double max_range = 3;
  const double xi_max = 1;
  const double d_perf = 0.1;
  const double d_none = 2.5;
  const double K_o = 0.9;

  const int N_mins = 20;
  const std::string file_path = cli.out.value_or("json_files/test_1D.json");
  const double dt = 0.01;

  SCS scs(Beacon::get_ID(), max_range, xi_max, d_perf, d_none, std::nullopt);

  // Line exploration
  std::vector<std::unique_ptr<Min>> mins;
  for (int i = 0; i < N_mins; ++i) {
    mins.push_back(std::make_unique<Min>(
        Beacon::get_ID(), max_range,
        std::make_unique<DeploymentFSM>(
            std::make_unique<NoFollow>(),
            std::make_unique<LineExplore>(1, 0.1, LineExploreKind::ONE_DIM_LOCAL)),
        xi_max, d_perf, d_none, std::nullopt));
  }

  SimulationResult result = simulate(dt, mins, scs, env, N_mins, /*detailed_log=*/false);

  // minimum number of neighbors
  const Beacon* fewest = *std::min_element(
      result.beacons.begin(), result.beacons.end(),
      [](const Beacon* a, const Beacon* b) { return a->neighbors.size() < b->neighbors.size(); });
  std::cout << "minimum number of neighbors: " << fewest->to_string() << "\n";
  std::cout << "Total elapsed time for simulation: " << result.elapsed_seconds << "\n";
  std::cout << "positions of the beacons:\n";
  for (const Beacon* b : result.beacons) {
    std::cout << b->pos.x() << "\n";
  }

  const nlohmann::json parameters = {
      {"N_mins", result.beacons.size() - 1},  // so that it works when deploying unknown number of mins
      {"Max_range", max_range},
      {"K_o", K_o},
      {"xi_max", xi_max},
      {"d_perf", d_perf},
      {"d_none", d_none},
      {"delta_expl_angle", nullptr}};

  const nlohmann::json data = make_output_json(env, result, parameters);
  write_json_file(file_path, data);
  std::cout << "Wrote " << file_path << "\n";

#ifdef SIM_ENABLE_PLOTTING
  if (cli.plot) {
    try {
    const PlotScene scene = scene_from_json(data);
    const std::string name = file_path.substr(0, file_path.size() - 5);  // strip ".json"
    plot_deployment(scene, "Deployment " + name, /*show_vectors=*/false, name + "_deployment.png",
                    /*interactive=*/cli.show);
    if (cli.all_plots) {
      plot_properties(scene, "Properties " + name, /*xi_all_mins=*/false);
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
