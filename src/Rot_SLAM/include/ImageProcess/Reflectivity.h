#pragma once

#include <Eigen/Geometry>
#include <cmath>
#include <vector>

namespace reflectivity {

using Row = Eigen::Matrix<double, 1, 12>;
using Eigen::Matrix3d;
using Eigen::Vector2d;
using Eigen::Vector3d;

// Same -X optical axis, focal length and principal point as projectPinholeall.
constexpr double focal = 400.0;
inline bool project(const Vector3d &p, Vector2d &uv) {
  if (!p.allFinite() || p.x() >= -1e-6) return false;
  uv << 400.0 - focal * p.y() / p.x(), 400.0 + focal * p.z() / p.x();
  return (uv.array() >= 0.).all() && (uv.array() < 800.).all();
}

struct Match {
  Vector3d line = Vector3d::Zero();
  double distance = 0.;
  size_t index = 0;
};

// Construct normalized coefficients from the displayed endpoints. The old
// detector output stored truncated integer coefficients for subpixel lines.
inline bool nearest(const Vector2d &uv, const std::vector<std::vector<int>> &segments,
                    Match &match) {
  double best = 5.;  // pixel gate
  bool found = false;
  for (size_t i = 0; i < segments.size(); ++i) {
    const auto &s = segments[i];
    if (s.size() < 4) continue;
    const Vector2d start(s[0], s[1]), end(s[2], s[3]);
    const Vector2d d = end - start;
    const double along = (uv - start).dot(d);
    if (along <= 0 || along >= d.squaredNorm()) continue;
    const Vector2d normal = Vector2d(d.y(), -d.x()) / d.norm();
    const double distance = normal.dot(uv - start);
    if (std::abs(distance) < best) {
      match.line << normal, -normal.dot(start);
      match.distance = distance;
      match.index = i;
      best = std::abs(distance);
      found = true;
    }
  }
  return found;
}

// The reference image stays fixed at the propagated LiDAR pose during IEKF
// iterations. IKFoM applies right perturbations to R_WI and R_IL.
inline Row jacobian(const Vector3d &viewPoint, double a, double b,
                    const Matrix3d &worldToView, const Matrix3d &Rwi,
                    const Matrix3d &Ril, const Vector3d &til,
                    const Vector3d &lidarPoint, bool estimateExtrinsics) {
  const double x = viewPoint.x();
  const Vector3d grad(focal * (a * viewPoint.y() - b * viewPoint.z()) / (x * x),
                      -a * focal / x, b * focal / x);
  const Vector3d world = worldToView.transpose() * grad;
  const Vector3d imu = Rwi.transpose() * world;
  Row H = Row::Zero();
  H.segment<3>(0) = world.transpose();
  H.segment<3>(3) = (Ril * lidarPoint + til).cross(imu).transpose();
  if (estimateExtrinsics) {
    H.segment<3>(6) = lidarPoint.cross(Ril.transpose() * imu).transpose();
    H.segment<3>(9) = imu.transpose();
  }
  return H;
}

}  // namespace reflectivity
