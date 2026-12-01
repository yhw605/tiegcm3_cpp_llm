#ifndef TIEGCM_NUMERICS_INVERSE_H_
#define TIEGCM_NUMERICS_INVERSE_H_

#include <Eigen/Core>

namespace tiegcm {

// matinv3 from matutil.F90: adjugate matrix divided by determinant. Eigen is column-major.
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
