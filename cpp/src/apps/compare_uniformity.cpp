// Port of compare_uniformity.py: averages the uniformity curves of several runs.
//
//   compare_uniformity <path-pattern> <num_runs> [--no-plot]
//
// <path-pattern> contains the placeholder {} which is replaced by 1..num_runs, e.g.
//   compare_uniformity "../large-json-files/run_{}.json" 100

#include "apps/common.hpp"
#include "scene.hpp"

#ifdef SIM_ENABLE_PLOTTING
#include "plotting.hpp"
#endif

#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
  const CliOptions cli = parse_cli(argc, argv);
  if (cli.positional.size() != 2) {
    std::cerr << "usage: compare_uniformity <path-pattern with {}> <num_runs> [--no-plot]\n";
    return 2;
  }
  const std::string pattern = cli.positional[0];
  const int num_of_runs = std::stoi(cli.positional[1]);
  const auto pos = pattern.find("{}");
  if (pos == std::string::npos || num_of_runs < 1) {
    std::cerr << "the path pattern must contain {} and num_runs must be >= 1\n";
    return 2;
  }

  std::vector<double> average_uniformity;
  for (int i = 0; i < num_of_runs; ++i) {
    std::string path = pattern;
    path.replace(pos, 2, std::to_string(i + 1));
    const auto u = read_json_file(path).at("uniformity").get<std::vector<double>>();
    if (average_uniformity.empty()) {
      average_uniformity.assign(u.size(), 0.0);
    } else if (u.size() != average_uniformity.size()) {
      throw std::runtime_error(path + ": uniformity has a different length than the first run");
    }
    for (std::size_t k = 0; k < u.size(); ++k) {
      average_uniformity[k] += u[k] / num_of_runs;
    }
  }

  std::cout << "Final avg uniformity: " << average_uniformity.back() << "\n";

#ifdef SIM_ENABLE_PLOTTING
  if (cli.plot) {
    plot_uniformity(average_uniformity, "Avg Uniformity, num_runs = " + std::to_string(num_of_runs));
    show_figures();
  }
#endif
  return 0;
}
