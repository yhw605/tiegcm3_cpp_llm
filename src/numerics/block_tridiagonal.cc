#include "block_tridiagonal.h"

#include <vector>

namespace tiegcm {
namespace {

int Slot(int k, int i, int lev0, int nlev, int lon0) {
  return (k - lev0) + nlev * (i - lon0);
}

Block2 Multiply(const Block2& left, const Block2& right) {
  Block2 out;
  for (int row = 0; row < 2; ++row) {
    for (int col = 0; col < 2; ++col) {
      out.a[row][col] =
          left.a[row][0] * right.a[0][col] + left.a[row][1] * right.a[1][col];
    }
  }
  return out;
}

Block2 ScaleSubtract(const Block2& left, const Block2& first,
                     const Block2& second) {
  Block2 out;
  for (int row = 0; row < 2; ++row) {
    for (int col = 0; col < 2; ++col) {
      out.a[row][col] = left.a[row][col] - first.a[row][0] * second.a[0][col] -
                        first.a[row][1] * second.a[1][col];
    }
  }
  return out;
}

Rhs2 Apply(const Block2& matrix, const Rhs2& vector) {
  Rhs2 out;
  out.v[0] = matrix.a[0][0] * vector.v[0] + matrix.a[0][1] * vector.v[1];
  out.v[1] = matrix.a[1][0] * vector.v[0] + matrix.a[1][1] * vector.v[1];
  return out;
}

Rhs2 Combine(const Rhs2& left, const Block2& matrix, const Rhs2& vector) {
  const Rhs2 product = Apply(matrix, vector);
  Rhs2 out;
  out.v[0] = left.v[0] - product.v[0];
  out.v[1] = left.v[1] - product.v[1];
  return out;
}

Block2 Inverse(const Block2& matrix) {
  const double det =
      matrix.a[0][0] * matrix.a[1][1] - matrix.a[0][1] * matrix.a[1][0];
  Block2 out;
  out.a[0][0] = matrix.a[1][1] / det;
  out.a[0][1] = -matrix.a[0][1] / det;
  out.a[1][0] = -matrix.a[1][0] / det;
  out.a[1][1] = matrix.a[0][0] / det;
  return out;
}

}  // namespace

void SolveBlockTridiagonal(const std::span<const Block2> a,
                           const std::span<const Block2> b,
                           const std::span<const Block2> c,
                           const std::span<const Rhs2> f, std::span<Rhs2> x,
                           const int lev0, const int lev1, const int lon0,
                           const int lon1, const int lon_max) {
  const int nlev = lev1 - lev0 + 1;
  const int lon_begin = lon0 == 1 ? 3 : lon0;
  const int lon_end = lon1 == lon_max ? lon1 - 2 : lon1;
  const int count = nlev * (lon1 - lon0 + 1);
  std::vector<Block2> beta(static_cast<std::size_t>(count));
  std::vector<Block2> gamma(static_cast<std::size_t>(count));
  std::vector<Rhs2> y(static_cast<std::size_t>(count));

  for (int i = lon_begin; i <= lon_end; ++i) {
    const int bottom = Slot(lev0, i, lev0, nlev, lon0);
    beta[static_cast<std::size_t>(bottom)] =
        Inverse(b[static_cast<std::size_t>(bottom)]);
    y[static_cast<std::size_t>(bottom)] =
        Apply(beta[static_cast<std::size_t>(bottom)],
              f[static_cast<std::size_t>(bottom)]);
    for (int k = lev0 + 1; k <= lev1 - 1; ++k) {
      const int here = Slot(k, i, lev0, nlev, lon0);
      const int below = Slot(k - 1, i, lev0, nlev, lon0);
      gamma[static_cast<std::size_t>(below)] =
          Multiply(beta[static_cast<std::size_t>(below)],
                   c[static_cast<std::size_t>(below)]);
      const Block2 schur = ScaleSubtract(
          b[static_cast<std::size_t>(here)], a[static_cast<std::size_t>(here)],
          gamma[static_cast<std::size_t>(below)]);
      gamma[static_cast<std::size_t>(here)] = schur;
      beta[static_cast<std::size_t>(here)] = Inverse(schur);
      const Rhs2 residual = Combine(f[static_cast<std::size_t>(here)],
                                    a[static_cast<std::size_t>(here)],
                                    y[static_cast<std::size_t>(below)]);
      y[static_cast<std::size_t>(here)] =
          Apply(beta[static_cast<std::size_t>(here)], residual);
    }
  }

  for (int i = lon_begin; i <= lon_end; ++i) {
    const int top = Slot(lev1 - 1, i, lev0, nlev, lon0);
    x[static_cast<std::size_t>(top)] = y[static_cast<std::size_t>(top)];
    for (int k = lev1 - 2; k >= lev0; --k) {
      const int here = Slot(k, i, lev0, nlev, lon0);
      const int above = Slot(k + 1, i, lev0, nlev, lon0);
      x[static_cast<std::size_t>(here)] =
          Combine(y[static_cast<std::size_t>(here)],
                  gamma[static_cast<std::size_t>(here)],
                  x[static_cast<std::size_t>(above)]);
    }
  }
}

}  // namespace tiegcm
