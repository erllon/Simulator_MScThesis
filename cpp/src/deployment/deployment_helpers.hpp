#pragma once
// Port of deployment/deployment_helpers.py

#include "environment.hpp"
#include "helpers.hpp"

#include <vector>

class Min;

// Reciprocal (repulsive) force from the obstacles in range of the MIN
Vec2 get_obstacle_forces(double K_o, Min& MIN, const Env& ENV);

// Vectors from the MIN to the obstacles seen by its range sensors, in the world frame
std::vector<Vec2> get_vecs_to_obs(Min& MIN, const Env& ENV);

// Sum of reciprocal forces from all vectors shorter than d_o. Zero if there are none.
Vec2 get_generic_force_vector(const std::vector<Vec2>& vecs, double gain, double d_o = 1);
