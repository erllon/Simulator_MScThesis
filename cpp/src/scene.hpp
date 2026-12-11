#pragma once
// Everything the plots need, read from the .json file written by the simulation.
// Using the file as the single source for plotting means that a fresh run and a replay of an
// old run (repeat_deployment) are drawn by exactly the same code.

#include "environment.hpp"
#include "helpers.hpp"

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <vector>

struct MinPlotData {
  int id = 0;
  std::vector<Vec2> pos;                       // position trajectory
  std::vector<double> force;                   // ||F_applied|| trajectory
  std::vector<double> heading;                 // heading trajectory
  std::vector<std::vector<double>> xi;         // xi[b][t]: xi to beacon b at sample t
  std::optional<Vec2> tot_vec, obs_vec;        // exploration vectors (not stored for the last min)
};

struct PlotScene {
  std::vector<ObstaclePolygon> obstacles;
  Vec2 entrance = Vec2::Zero();
  int scs_id = 0;
  std::optional<double> delta_expl_angle;      // null in 1D
  std::vector<MinPlotData> mins;
  std::vector<double> uniformity;
};

PlotScene scene_from_json(const nlohmann::json& data);
nlohmann::json read_json_file(const std::string& path);
void write_json_file(const std::string& path, const nlohmann::json& data);
