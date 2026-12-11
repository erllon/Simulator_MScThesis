#include "plotting.hpp"

#include <matplot/matplot.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>

namespace mp = matplot;

namespace {

using Xs = std::vector<double>;

struct Series {
  Xs x, y;
};

Series line_between(const Vec2& a, const Vec2& b) { return {{a.x(), b.x()}, {a.y(), b.y()}}; }

void set_rgb(const mp::line_handle& l, float r, float g, float b) { l->color({0.f, r, g, b}); }

// quiet = true: no window is opened, the figure can only be saved to a file
mp::figure_handle new_figure(const std::string& title, unsigned w, unsigned h, bool quiet = false) {
  auto f = mp::figure(quiet);
  f->name(title);
  f->size(w, h);
  return f;
}

// plot_vec in helpers.py: a line from `start` to `start + vec`
void draw_vec(const mp::axes_handle& ax, const Vec2& vec, const Vec2& start, float r, float g,
              float b) {
  const Series s = line_between(start, start + vec);
  auto l = ax->plot(s.x, s.y);
  set_rgb(l, r, g, b);
}

void draw_environment(const mp::axes_handle& ax, const PlotScene& scene) {
  for (const ObstaclePolygon& poly : scene.obstacles) {
    if (poly.empty()) continue;
    Xs xs, ys;
    for (const Vec2& c : poly) {
      xs.push_back(c.x());
      ys.push_back(c.y());
    }
    xs.push_back(poly.front().x());  // close the polygon
    ys.push_back(poly.front().y());
    auto l = ax->plot(xs, ys);
    set_rgb(l, 0.f, 0.f, 0.f);
  }
}

void draw_scs(const mp::axes_handle& ax, const PlotScene& scene) {
  auto p = ax->plot(Xs{scene.entrance.x()}, Xs{scene.entrance.y()}, "ko");
  p->marker_size(6);
  ax->text(scene.entrance.x() + 0.001, scene.entrance.y() + 0.003, std::to_string(scene.scs_id))
      ->font_size(14);
}

// A landed min: position marker, heading arrow, ID, trajectory (and optionally vectors)
void draw_min(const mp::axes_handle& ax, const PlotScene& scene, const MinPlotData& m,
              bool show_vectors) {
  const Vec2 pos = m.pos.back();

  auto p = ax->plot(Xs{pos.x()}, Xs{pos.y()}, "ko");
  p->marker_size(4);

  draw_vec(ax, polar_to_vec(1, m.heading.back()), pos, 0.f, 0.f, 0.f);  // heading arrow
  ax->text(pos.x() + 0.001, pos.y() + 0.003, std::to_string(m.id))->font_size(14);

  Xs xs, ys;
  for (const Vec2& q : m.pos) {
    xs.push_back(q.x());
    ys.push_back(q.y());
  }
  ax->plot(xs, ys);  // trajectory

  if (show_vectors && m.tot_vec && scene.delta_expl_angle) {
    const Vec2 tot = normalize(*m.tot_vec);
    draw_vec(ax, tot, pos, 1.f, 0.f, 0.f);
    const Vec2 interval_1 = normalize(rot_z_mat(*scene.delta_expl_angle) * *m.tot_vec);
    const Vec2 interval_2 = normalize(rot_z_mat(-*scene.delta_expl_angle) * *m.tot_vec);
    draw_vec(ax, interval_1, pos, 1.f, 0.5f, 0.f);
    draw_vec(ax, interval_2, pos, 1.f, 0.5f, 0.f);
  }
}

// x-values for a trajectory of n samples, as np.linspace(0, n, num=n) in the Python version
Xs sample_axis(std::size_t n) {
  Xs x(n);
  for (std::size_t k = 0; k < n; ++k) {
    x[k] = n > 1 ? static_cast<double>(k) * n / (n - 1) : 0.0;
  }
  return x;
}

void draw_forces(const mp::axes_handle& ax, const PlotScene& scene) {
  for (const MinPlotData& m : scene.mins) {
    auto l = ax->plot(sample_axis(m.force.size()), m.force);
    l->display_name("min " + std::to_string(m.id));
  }
}

void draw_xi_of(const mp::axes_handle& ax, const MinPlotData& m) {
  for (std::size_t row = 0; row < m.xi.size(); ++row) {
    const auto& xi = m.xi[row];
    if (std::any_of(xi.begin(), xi.end(), [](double v) { return v != 0.0; })) {
      auto l = ax->plot(sample_axis(xi.size()), xi);
      l->display_name("beacon " + std::to_string(row));
    }
  }
}

void draw_xi(const mp::axes_handle& ax, const PlotScene& scene, bool all_mins) {
  if (scene.mins.empty()) return;
  if (all_mins) {
    for (const MinPlotData& m : scene.mins) draw_xi_of(ax, m);
  } else {
    draw_xi_of(ax, scene.mins.back());
  }
}

}  // namespace

void plot_deployment(const PlotScene& scene, const std::string& title, bool show_vectors,
                     const std::string& png_path, bool interactive) {
  auto f = new_figure(title, 500, 500, /*quiet=*/!interactive);
  auto ax = f->current_axes();
  ax->hold(true);
  ax->title("Deployment");

  draw_environment(ax, scene);
  draw_scs(ax, scene);
  for (const MinPlotData& m : scene.mins) {  // landed mins only
    draw_min(ax, scene, m, show_vectors);
  }
  ax->axis(mp::equal);

  if (!png_path.empty()) {
    f->save(png_path);
    std::cout << "Saved " << png_path << "\n";
  }
}

void plot_properties(const PlotScene& scene, const std::string& title, bool xi_all_mins) {
  auto f = new_figure(title, 500, 500);
  auto ax_force = f->add_axes(/*position=*/{0.13f, 0.57f, 0.62f, 0.34f});
  auto ax_xi = f->add_axes(/*position=*/{0.13f, 0.10f, 0.62f, 0.34f});
  ax_force->hold(true);
  ax_xi->hold(true);

  ax_force->title("||F_{applied}||");
  ax_xi->title("xi from neighbors");
  ax_xi->xlabel("time");
  ax_xi->ylabel("xi");

  draw_forces(ax_force, scene);
  draw_xi(ax_xi, scene, xi_all_mins);

  ax_force->legend();
  ax_xi->legend();
}

void plot_forces(const PlotScene& scene, const std::string& title) {
  auto f = new_figure(title, 520, 300);
  auto ax = f->current_axes();
  ax->hold(true);
  ax->title("||F_{applied}||");
  draw_forces(ax, scene);
  ax->legend();
}

void plot_xi(const PlotScene& scene, const std::string& title, bool all_mins) {
  auto f = new_figure(title, 520, 300);
  auto ax = f->current_axes();
  ax->hold(true);
  ax->title("xi from neighbors");
  draw_xi(ax, scene, all_mins);
  ax->legend();
}

void plot_uniformity(const std::vector<double>& uniformity, const std::string& title) {
  auto f = new_figure(title, 520, 300);
  auto ax = f->current_axes();
  ax->hold(true);
  ax->title("Uniformity");
  ax->xlabel("# of deployed agents");
  ax->ylabel("Uniformity");

  Xs x(uniformity.size());
  std::iota(x.begin(), x.end(), 0.0);
  ax->plot(x, uniformity);
  auto dots = ax->plot(x, uniformity, "ro");
  dots->marker_size(2);
}

void show_figures() {
  mp::show();
  // Keep the process (and with it the gnuplot windows) alive until the user is done
  std::cout << "Press Enter to close the figures...\n";
  std::cin.get();
}
