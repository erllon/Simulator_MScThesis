#pragma once
// Command line handling and the predefined environments used by the executables.

#include "environment.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

struct CliOptions {
  bool plot = true;                          // --no-plot
  bool show = false;                         // --show (open a window with the deployment figure)
  bool all_plots = false;                    // --all-plots (also force/xi and uniformity; implies --show)
  std::optional<std::uint64_t> seed;         // --seed N (makes the random target angles repeatable)
  std::optional<std::string> out;            // --out FILE.json
  std::optional<std::string> env;            // --env NAME (2D only)
  std::optional<double> delta_expl_angle;    // --delta-expl-angle RAD (2D only)
  std::vector<std::string> positional;
};

inline CliOptions parse_cli(int argc, char** argv) {
  CliOptions o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << a << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--no-plot") o.plot = false;
    else if (a == "--show") o.show = true;
    else if (a == "--all-plots") o.all_plots = o.show = true;
    else if (a == "--seed") o.seed = std::stoull(value());
    else if (a == "--out") o.out = value();
    else if (a == "--env") o.env = value();
    else if (a == "--delta-expl-angle") o.delta_expl_angle = std::stod(value());
    else if (a.rfind("--", 0) == 0) {
      std::cerr << "Unknown option " << a << "\n";
      std::exit(2);
    } else o.positional.push_back(a);
  }
  return o;
}

// ---- Environments from run_2D.py --------------------------------------------------------------
inline std::map<std::string, std::vector<ObstaclePolygon>> predefined_environments() {
  auto P = [](std::initializer_list<std::pair<double, double>> pts) {
    ObstaclePolygon p;
    for (const auto& c : pts) p.emplace_back(c.first, c.second);
    return p;
  };

  std::map<std::string, std::vector<ObstaclePolygon>> envs;

  envs["obs_zig_zag"] = {
      P({{-1, -1}, {-1, 10}, {15, 10}, {15, -1}}),
      P({{4.0, 5}, {4.0, -1}, {5, -1}, {5, 5}}),
      P({{9.0, 10}, {9.0, 4.9}, {10.0, 4.9}, {10.0, 10}}),
  };
  envs["open_small"] = {P({{-1, -1}, {-1, 5}, {5, 5}, {5, -1}})};
  envs["open_large"] = {P({{-1, -1}, {-1, 10}, {10, 10}, {10, -1}})};
  envs["open_w_sq_obs"] = {
      P({{-1, -1}, {-1, 12}, {12, 12}, {12, -1}}),
      P({{2, 2}, {2, 9}, {9, 9}, {9, 2}}),
  };
  {
    // stripa: written with the same arithmetic as in the Python file
    const double a = -1 + 20;           // 19
    const double b = (-1 + 20 + 2);     // 21
    const double c = b + 20;            // 41
    const double d = c + 2;             // 43
    const double e = d + 20;            // 63
    envs["stripa"] = {P({{-1, -1},
                         {a, -1},
                         {a, -1 + 3},
                         {b, -1 + 3},
                         {b, -1},
                         {c, -1},
                         {c, -1 + 3},
                         {d, -1 + 3},
                         {d, -1},
                         {e, -1},
                         {e, 9},
                         {d, 9},
                         {d, 9 - 3},
                         {c, 9 - 3},
                         {c, 9},
                         {b, 9},
                         {b, 9 - 3},
                         {a, 9 - 3},
                         {a, 9},
                         {-1, 9},
                         {-1, 9}})};
  }
  envs["open_uniformity_comp"] = {P({{-1, -1}, {-1, 9}, {9, 9}, {9, -1}})};
  return envs;
}
