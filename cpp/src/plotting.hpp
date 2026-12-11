#pragma once
// Plots built with Matplot++ (needs gnuplot installed at runtime).
// Replaces the plot*() methods of Min/SCS/Env and the matplotlib code in the run scripts.

#include "scene.hpp"

#include <string>
#include <vector>

// Environment, SCS, the landed mins, their trajectories and heading.
// With show_vectors the exploration vectors are drawn too: the total vector (red) and the
// interval the next exploration direction is generated within (orange).
// If png_path is not empty the figure is saved there. A window is only opened (by a later call
// to show_figures) if interactive is true; otherwise the figure is only used to produce the file.
void plot_deployment(const PlotScene& scene, const std::string& title, bool show_vectors,
                     const std::string& png_path = "", bool interactive = false);

// ||F_applied|| of every min (top) and xi from neighbors (bottom). The xi plot shows
// all mins if xi_all_mins, otherwise only the last one.
void plot_properties(const PlotScene& scene, const std::string& title, bool xi_all_mins);

// Separate figures, as used when replaying a run
void plot_forces(const PlotScene& scene, const std::string& title);
void plot_xi(const PlotScene& scene, const std::string& title, bool all_mins);

// Uniformity versus the number of deployed agents
void plot_uniformity(const std::vector<double>& uniformity, const std::string& title);

// Opens all figures and waits for Enter to be pressed
void show_figures();
