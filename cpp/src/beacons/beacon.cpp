#include "beacons/beacon.hpp"

#include <cmath>
#include <sstream>

Beacon::Beacon(int id, double range, double xi_max, double d_perf, double d_none,
               std::optional<double> d_tau)
    : range(range),
      ID(id),
      xi_max(xi_max),
      d_perf(d_perf),
      d_none(d_none),
      d_tau(d_tau),
      omega(PI / (d_none - d_perf)),
      phi(-(PI * d_perf) / (d_none - d_perf)),
      xi_max_decrease((xi_max / 2) * omega) {}

void Beacon::compute_neighbors(const std::vector<Beacon*>& others) {
  neighbors.clear();
  for (Beacon* other : others) {
    if (get_xi_to_other_from_model(*other) >= RSSI_THRESHOLD_NEIGHBORS * xi_max &&
        *this != *other) {
      neighbors.push_back(other);
    }
  }
}

double Beacon::get_xi_to_other_from_model(const Beacon& other) const {
  const double d = (pos - other.pos).norm();
  if (d <= d_perf) {
    return xi_max;
  }
  if (d < d_none) {
    return (xi_max / 2) * (1 + std::cos(omega * d + phi));
  }
  return 0.0;
}

double Beacon::calc_uniformity() const {
  if (neighbors.empty()) {
    return 0.0;
  }
  std::vector<double> D_ij;
  D_ij.reserve(neighbors.size());
  double sum = 0.0;
  for (const Beacon* n : neighbors) {
    D_ij.push_back(get_vec_to_other(*n).norm());
    sum += D_ij.back();
  }
  const double M_ij = sum / D_ij.size();
  const double K_i = static_cast<double>(neighbors.size());

  double sq = 0.0;
  for (double d : D_ij) {
    sq += (d - M_ij) * (d - M_ij);
  }
  return std::sqrt((1 / K_i) * sq);
}

std::string Beacon::to_string() const {
  std::ostringstream os;
  os << "[\n\ttype: " << type_name() << ",\n\tID:" << ID << ",\n\tneighbors: " << neighbors.size()
     << ",\n\tpos: " << vec_to_string(pos) << "\n]";
  return os.str();
}
