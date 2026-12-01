#ifndef TIEGCM_NUMERICS_INVERSE_H_
#define TIEGCM_NUMERICS_INVERSE_H_

#include <Eigen/Core>

namespace tiegcm {

// matutil.F90 的 matinv3：伴随矩阵除以行列式。Eigen 为列主序。
inline Eigen::Matrix<double, 3, 3> Inverse3(
    const Eigen::Matrix<double, 3, 3>& a) {
  const double det = a(0, 0) * a(1, 1) * a(2, 2) - a(0, 0) * a(1, 2) * a(2, 1) -
                     a(0, 1) * a(1, 0) * a(2, 2) + a(0, 1) * a(1, 2) * a(2, 0) +
                     a(0, 2) * a(1, 0) * a(2, 1) - a(0, 2) * a(1, 1) * a(2, 0);
  Eigen::Matrix<double, 3, 3> adjoint;
  adjoint(0, 0) = a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1);
  adjoint(1, 0) = -(a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0));
  adjoint(2, 0) = a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0);
  adjoint(0, 1) = -(a(0, 1) * a(2, 2) - a(0, 2) * a(2, 1));
  adjoint(1, 1) = a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0);
  adjoint(2, 1) = -(a(0, 0) * a(2, 1) - a(0, 1) * a(2, 0));
  adjoint(0, 2) = a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1);
  adjoint(1, 2) = -(a(0, 0) * a(1, 2) - a(0, 2) * a(1, 0));
  adjoint(2, 2) = a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0);
  return adjoint / det;
}

}  // namespace tiegcm

#endif  // TIEGCM_NUMERICS_INVERSE_H_
