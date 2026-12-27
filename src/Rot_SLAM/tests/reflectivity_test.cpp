#include "ImageProcess/Reflectivity.h"
#include <iostream>

int main() {
  using namespace Eigen;
  using namespace reflectivity;
  Vector2d uv;
  if (project(Vector3d::Zero(), uv) || project(Vector3d::UnitX(), uv) ||
      project(Vector3d(-1, 2, 0), uv)) return 1;

  Match match;
  const std::vector<std::vector<int>> segments{
      {}, {0, 0, 0, 0}, {0, 3, 10, 3}, {0, 0, 10, 0}};
  if (!nearest({5, 1}, segments, match) || match.index != 3 ||
      match.distance != -1. || nearest({11, 0}, segments, match) ||
      nearest({5, 9}, segments, match)) return 2;

  auto rotate = [](double a, Vector3d axis) {
    return AngleAxisd(a, axis.normalized()).toRotationMatrix();
  };
  const Matrix3d R = rotate(.3, {1, 2, -1}), E = rotate(-.5, {3, 1, 1});
  const Vector3d t(.2, .1, -.7), offset(-.1, .4, .9), q(-4, .6, -.5);
  double worst = 0.;
  for (int side : {-1, 0, 1}) {
    const Matrix3d V = rotate(side * 70. * M_PI / 180., Vector3d::UnitZ()) *
                       rotate(.2, {1, 0, 1});
    const Vector3d p = E.transpose() * (R.transpose() * (V.transpose() * q - offset) - t);
    const Row H = jacobian(q, .6, -.8, V, R, E, t, p, true);
    if (!jacobian(q, .6, -.8, V, R, E, t, p, false).tail<6>().isZero()) return 3;
    for (int i = 0; i < 12; ++i) {
      auto residual = [&](double dx) {
        Matrix3d Ri = R, Ei = E;
        Vector3d ti = t, oi = offset;
        const Vector3d axis = Vector3d::Unit(i % 3);
        if (i < 3) oi += axis * dx;
        else if (i < 6) Ri *= rotate(dx, axis);
        else if (i < 9) Ei *= rotate(dx, axis);
        else ti += axis * dx;
        if (!project(V * (Ri * (Ei * p + ti) + oi), uv)) std::abort();
        return .6 * uv.x() - .8 * uv.y() + 85.;
      };
      const double numeric = (residual(1e-6) - residual(-1e-6)) / 2e-6;
      if (!std::isfinite(H(i))) return 4;
      worst = std::max(worst, std::abs(numeric - H(i)));
    }
  }
  std::cout << "Maximum absolute Jacobian error: " << worst << std::endl;
  return worst > 1e-5;
}
