#pragma once
// Port of helpers.py (plotting helper plot_vec lives in plotting.cpp).

#include <Eigen/Dense>

#include <cmath>
#include <cstdint>
#include <random>
#include <sstream>
#include <string>

using Vec2 = Eigen::Vector2d;
using Mat2 = Eigen::Matrix2d;

constexpr double PI = 3.14159265358979323846;

template <typename T>
T euler_int(const T& state, const T& state_dot, double dt) {
  return state + dt * state_dot;
}

inline Vec2 polar_to_vec(double r, double theta) {
  return Vec2(r * std::cos(theta), r * std::sin(theta));
}

inline double get_vector_angle(const Vec2& vec) { return std::atan2(vec.y(), vec.x()); }

inline Vec2 normalize(const Vec2& vec) {
  if (vec.x() != 0.0 || vec.y() != 0.0) {
    return vec / vec.norm();
  }
  return vec;
}

// Equivalent of np.mod(ang + pi, 2*pi) - pi (result of mod has the sign of the divisor).
inline double get_smallest_signed_angle(double ang) {
  const double two_pi = 2.0 * PI;
  double m = std::fmod(ang + PI, two_pi);
  if (m != 0.0 && m < 0.0) {
    m += two_pi;
  }
  return m - PI;
}

// The upper-left 2x2 block of rot_z_mat in helpers.py (the only part ever used).
inline Mat2 rot_z_mat(double ang) {
  Mat2 R;
  R << std::cos(ang), -std::sin(ang),
       std::sin(ang),  std::cos(ang);
  return R;
}

inline std::string vec_to_string(const Vec2& v) {
  std::ostringstream os;
  os << "[" << v.x() << " " << v.y() << "]";
  return os.str();
}

// ---- Random numbers (np.random.uniform equivalent) -------------------------
inline std::mt19937_64& rng() {
  static std::mt19937_64 gen{std::random_device{}()};
  return gen;
}

inline void seed_rng(std::uint64_t seed) { rng().seed(seed); }

inline double uniform(double lo, double hi) {
  return std::uniform_real_distribution<double>(lo, hi)(rng());
}
