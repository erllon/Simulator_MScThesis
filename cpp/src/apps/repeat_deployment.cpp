// Port of repeat_deployment.py: replays a previous deployment from its .json file.
//
//   repeat_deployment [file.json] [--no-plot]
//
// (The animated replay of the Python version is not ported, only the static plots.)

#include "apps/common.hpp"
#include "scene.hpp"

#ifdef SIM_ENABLE_PLOTTING
#include "plotting.hpp"
#endif

#include <iostream>

int main(int argc, char** argv) {
  const CliOptions cli = parse_cli(argc, argv);
  const std::string file_path =
      cli.positional.empty() ? "json_files/test_1D.json" : cli.positional.front();

  std::cout << "Reading json-file: '" << file_path << "'\n";
  const nlohmann::json data = read_json_file(file_path);
  const PlotScene scene = scene_from_json(data);
  std::cout << "Replaying " << scene.mins.size() << " mins\n";

  for (const auto& b : data.at("beacons")) {
    if (b.at("Type") == "MIN") {
      std::cout << "Neighbors of MIN " << b.at("ID") << " = " << b.at("Neighbor IDs").dump() << "\n";
    }
  }

#ifdef SIM_ENABLE_PLOTTING
  if (cli.plot) {
    plot_deployment(scene, "Replay", /*show_vectors=*/false);
    plot_forces(scene, "Replay force");
    plot_xi(scene, "Replay xi", /*all_mins=*/false);
    plot_uniformity(scene.uniformity, "Replay uniformity");
    show_figures();
  }
#endif
  return 0;
}
