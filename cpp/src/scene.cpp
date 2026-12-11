#include "scene.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace {

Vec2 vec_from_json(const nlohmann::json& j) { return Vec2(j.at(0).get<double>(), j.at(1).get<double>()); }

}  // namespace

nlohmann::json read_json_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Cannot open " + path);
  }
  return nlohmann::json::parse(in);
}

void write_json_file(const std::string& path, const nlohmann::json& data) {
  const std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::filesystem::create_directories(p.parent_path());
  }
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot write " + path);
  }
  out << data.dump(2) << "\n";  // keys are sorted, as with sort_keys=True in Python
}

PlotScene scene_from_json(const nlohmann::json& data) {
  PlotScene scene;

  const auto& env = data.at("environment").at(0);
  for (const auto& poly : env.at("Obstacle_corners")) {
    ObstaclePolygon corners;
    for (const auto& c : poly) {
      corners.push_back(vec_from_json(c));
    }
    scene.obstacles.push_back(std::move(corners));
  }
  scene.entrance = vec_from_json(env.at("Entrance_point"));

  const auto& params = data.at("parameters");
  if (params.contains("delta_expl_angle") && !params.at("delta_expl_angle").is_null()) {
    scene.delta_expl_angle = params.at("delta_expl_angle").get<double>();
  }

  const auto& beacons = data.at("beacons");
  scene.scs_id = beacons.at(0).at("ID").get<int>();
  for (std::size_t i = 1; i < beacons.size(); ++i) {  // [0] is the SCS
    const auto& b = beacons[i];
    MinPlotData m;
    m.id = b.at("ID").get<int>();

    const auto& xs = b.at("pos_traj").at(0);
    const auto& ys = b.at("pos_traj").at(1);
    for (std::size_t k = 0; k < xs.size(); ++k) {
      m.pos.emplace_back(xs[k].get<double>(), ys[k].get<double>());
    }
    m.force = b.at("force_traj").get<std::vector<double>>();
    m.heading = b.at("heading_traj").get<std::vector<double>>();
    for (const auto& row : b.at("xi_traj")) {
      m.xi.push_back(row.get<std::vector<double>>());
    }

    const auto& vecs = b.at("vectors");
    if (vecs.contains("tot_vec") && vecs.contains("obs_vec")) {
      m.tot_vec = vec_from_json(vecs.at("tot_vec"));
      m.obs_vec = vec_from_json(vecs.at("obs_vec"));
    }
    scene.mins.push_back(std::move(m));
  }

  scene.uniformity = data.at("uniformity").get<std::vector<double>>();
  return scene;
}
