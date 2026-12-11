#pragma once
// Port of environment.py. Drawing of the obstacles lives in plotting.cpp.

#include "helpers.hpp"

#include <nlohmann/json.hpp>

#include <utility>
#include <vector>

// Each obstacle is a polygon given by its corners; it is assumed that there is a line
// between the first and the last corner.
using ObstaclePolygon = std::vector<Vec2>;

class Env {
 public:
  explicit Env(Vec2 entrance_point, std::vector<ObstaclePolygon> obstacle_corners = {})
      : entrance_point(std::move(entrance_point)),
        obstacle_corners(std::move(obstacle_corners)) {}

  nlohmann::json toJson() const {
    nlohmann::json corners = nlohmann::json::array();
    for (const ObstaclePolygon& poly : obstacle_corners) {
      nlohmann::json p = nlohmann::json::array();
      for (const Vec2& c : poly) {
        p.push_back({c.x(), c.y()});
      }
      corners.push_back(p);
    }
    return {{"Obstacle_corners", corners},
            {"Entrance_point", nlohmann::json::array({entrance_point.x(), entrance_point.y()})}};
  }

  Vec2 entrance_point;
  std::vector<ObstaclePolygon> obstacle_corners;
};
