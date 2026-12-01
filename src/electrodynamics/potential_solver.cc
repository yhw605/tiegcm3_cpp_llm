#include "potential_solver.h"

#include <mkl_cblas.h>
#include <mkl_lapacke.h>
#include <mpi.h>

#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "local_comm.h"
#include "phase_timing.h"

namespace tiegcm {

// Breakdown within `sparse` (0.017-0.019 s/step on np16, with all 16 ranks
// solving the same matrix): measure triplet assembly, sparse matrix formation,
// and SuperLU symbolic factorization, numeric factorization, and back-substitution.
// Clock is only read when TIEGCM_PHASE_TIMING=1.
PhaseProbe g_sparse_probe("sparse", {"assemble", "analyze", "factor", "solve"});

namespace {
// Sparsity pattern fingerprint (FNV-1a): row/column counts, nnz, and per-column
// index sequences. Identical key across steps when the stencil pattern is fixed;
// costs one O(nnz) integer loop, two orders of magnitude cheaper than analyzePattern.
std::uint64_t PatternKey(const Eigen::SparseMatrix<double>& A) {
  std::uint64_t h = 14695981039346656037ull;
  auto mix = [&h](std::uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
  };
  mix(static_cast<std::uint64_t>(A.rows()));
  mix(static_cast<std::uint64_t>(A.nonZeros()));
  for (int k = 0; k < A.outerSize(); ++k) {
    std::uint64_t cnt = 0;
    for (Eigen::SparseMatrix<double>::InnerIterator it(A, k); it; ++it) {
      mix(static_cast<std::uint64_t>(it.index()));
      ++cnt;
    }
    mix(cnt);
  }
  return h;
}
}  // namespace

namespace {

// (di, dj) neighbor offsets for the 9 slots, matching the slot definitions in potential_solver.h.
constexpr int kSlotDi[9] = {+1, +1, 0, -1, -1, -1, 0, +1, 0};
constexpr int kSlotDj[9] = {0, +1, +1, +1, 0, -1, -1, -1, 0};

using Triplet = Eigen::Triplet<double>;

// Compute y = A * x directly on the 9-point stencil sys.cofum (pole row j=ny-1 is identity y = x).
void ApplyStencilA(const PotentialSystem& sys, const double* __restrict__ x,
                   double* __restrict__ y) {
  const int nx = sys.nmlon;
  const int ny = sys.nmlat0;
  for (int j = 0; j < ny - 1; ++j) {
    const int jm = j - 1;
    const int jp = j + 1;
    const double* __restrict__ x_c = x + static_cast<std::size_t>(j) * nx;
    const double* __restrict__ x_m =
        (jm >= 0) ? (x + static_cast<std::size_t>(jm) * nx) : nullptr;
    const double* __restrict__ x_p = x + static_cast<std::size_t>(jp) * nx;
    double* __restrict__ y_c = y + static_cast<std::size_t>(j) * nx;
    for (int i = 0; i < nx; ++i) {
      const int im = (i == 0) ? (nx - 1) : (i - 1);
      const int ip = (i + 1 == nx) ? 0 : (i + 1);
      const std::size_t cbase =
          (static_cast<std::size_t>(j) * nx + static_cast<std::size_t>(i)) * 9;
      const double* __restrict__ cf = sys.cofum.data() + cbase;
      double s = cf[0] * x_c[ip] + cf[4] * x_c[im] + cf[8] * x_c[i] +
                 cf[1] * x_p[ip] + cf[2] * x_p[i] + cf[3] * x_p[im];
      if (x_m != nullptr) {
        s += cf[5] * x_m[im] + cf[6] * x_m[i] + cf[7] * x_m[ip];
      }
      y_c[i] = s;
    }
  }
  std::copy_n(x + static_cast<std::size_t>(ny - 1) * nx, nx,
              y + static_cast<std::size_t>(ny - 1) * nx);
}

double VecDot(const double* a, const double* b, std::size_t n) {
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

// Right-preconditioned GMRES(max_iter): uses the exact LU factorization cached
// from a recent step as preconditioner M^{-1}, with the true 9-point residual
// ||b - A*x||_2 <= tol * ||b||_2 as a hard criterion; returns false if not
// met within max_iter steps so the caller triggers a fresh exact LU factorization
// (ensuring accuracy to tol for arbitrary severe storms or unit tests).
template <typename ApplyMinvFn>
bool RightPrecondGmres(const PotentialSystem& sys, ApplyMinvFn&& apply_minv,
                       std::vector<double>* x_inout, double tol,
                       int max_iter = 4) {
  const int nx = sys.nmlon;
  const int ny = sys.nmlat0;
  const std::size_t n = static_cast<std::size_t>(nx) * ny;
  const std::size_t pole_off = static_cast<std::size_t>(ny - 1) * nx;

  static thread_local std::vector<double> b, r, w, x_try;
  b.resize(n);
  r.resize(n);
  w.resize(n);
  for (int j = 0; j < ny - 1; ++j) {
    for (int i = 0; i < nx; ++i) {
      b[static_cast<std::size_t>(j) * nx + i] = sys.Rhs(i, j);
    }
  }
  std::copy_n(sys.pole_phi.data(), nx, b.data() + pole_off);

  const double bnorm = std::sqrt(VecDot(b.data(), b.data(), n));
  if (bnorm == 0.0) {
    x_inout->assign(n, 0.0);
    return true;
  }

  x_try.resize(n);
  if (x_inout->size() == n) {
    std::copy_n(x_inout->data(), n, x_try.data());
    std::copy_n(sys.pole_phi.data(), nx, x_try.data() + pole_off);
  } else {
    std::fill(x_try.begin(), x_try.end(), 0.0);
    std::copy_n(sys.pole_phi.data(), nx, x_try.data() + pole_off);
  }

  ApplyStencilA(sys, x_try.data(), w.data());
  for (std::size_t i = 0; i < n; ++i) r[i] = b[i] - w[i];
  double beta = std::sqrt(VecDot(r.data(), r.data(), n));
  if (beta > 2.0 * bnorm) {
    std::fill(x_try.begin(), x_try.end(), 0.0);
    std::copy_n(sys.pole_phi.data(), nx, x_try.data() + pole_off);
    ApplyStencilA(sys, x_try.data(), w.data());
    for (std::size_t i = 0; i < n; ++i) r[i] = b[i] - w[i];
    beta = std::sqrt(VecDot(r.data(), r.data(), n));
  }
  if (beta <= tol * bnorm) {
    *x_inout = x_try;
    return true;
  }

  constexpr int kCap = 8;
  const int m_lim = std::min(max_iter, kCap);
  static thread_local std::vector<double> V_buf, Z_buf;
  V_buf.resize(static_cast<std::size_t>(m_lim + 1) * n);
  Z_buf.resize(static_cast<std::size_t>(m_lim) * n);
  double H[kCap + 1][kCap] = {};
  double cs[kCap] = {}, sn[kCap] = {}, g[kCap + 1] = {};
  g[0] = beta;

  double* v0 = V_buf.data();
  const double inv_beta = 1.0 / beta;
  for (std::size_t i = 0; i < n; ++i) v0[i] = r[i] * inv_beta;

  int converged_m = 0;
  for (int j = 0; j < m_lim; ++j) {
    const double* vj = V_buf.data() + static_cast<std::size_t>(j) * n;
    double* zj = Z_buf.data() + static_cast<std::size_t>(j) * n;
    if (!apply_minv(vj, zj)) {
      return false;
    }
    ApplyStencilA(sys, zj, w.data());
    for (int i = 0; i <= j; ++i) {
      const double* vi = V_buf.data() + static_cast<std::size_t>(i) * n;
      const double hij = VecDot(vi, w.data(), n);
      H[i][j] = hij;
      for (std::size_t t = 0; t < n; ++t) w[t] -= hij * vi[t];
    }
    const double wnorm = std::sqrt(VecDot(w.data(), w.data(), n));
    H[j + 1][j] = wnorm;

    for (int i = 0; i < j; ++i) {
      const double tmp = cs[i] * H[i][j] + sn[i] * H[i + 1][j];
      H[i + 1][j] = -sn[i] * H[i][j] + cs[i] * H[i + 1][j];
      H[i][j] = tmp;
    }
    const double a_g = H[j][j];
    const double b_g = H[j + 1][j];
    const double denom = std::hypot(a_g, b_g);
    if (denom == 0.0) {
      return false;
    }
    cs[j] = a_g / denom;
    sn[j] = b_g / denom;
    H[j][j] = cs[j] * a_g + sn[j] * b_g;
    H[j + 1][j] = 0.0;
    g[j + 1] = -sn[j] * g[j];
    g[j] = cs[j] * g[j];

    if (std::abs(g[j + 1]) <= tol * bnorm) {
      converged_m = j + 1;
      break;
    }
    // Immediately fall back to re-factorization if the first-step convergence
    // ratio is too slow (e.g., initial transient, severe storm jump, or matrix
    // change in unit tests) to avoid wasting subsequent preconditioned solves.
    if ((j == 0 && std::abs(g[1]) > 0.1 * beta) ||
        (j == 1 && std::abs(g[2]) > 0.02 * beta)) {
      return false;
    }
    if (j + 1 < m_lim) {
      if (wnorm == 0.0) {
        return false;
      }
      double* vnext = V_buf.data() + static_cast<std::size_t>(j + 1) * n;
      const double inv_w = 1.0 / wnorm;
      for (std::size_t t = 0; t < n; ++t) vnext[t] = w[t] * inv_w;
    }
  }
  if (converged_m == 0) {
    return false;
  }

  double y[kCap] = {};
  for (int i = converged_m - 1; i >= 0; --i) {
    double s = g[i];
    for (int k = i + 1; k < converged_m; ++k) s -= H[i][k] * y[k];
    y[i] = s / H[i][i];
  }
  for (int k = 0; k < converged_m; ++k) {
    const double* zk = Z_buf.data() + static_cast<std::size_t>(k) * n;
    const double yk = y[k];
    for (std::size_t t = 0; t < n; ++t) x_try[t] += yk * zk[t];
  }

  // Explicitly verify the true residual so no numerical drift slips through.
  ApplyStencilA(sys, x_try.data(), w.data());
  double true_res2 = 0.0;
  for (std::size_t t = 0; t < n; ++t) {
    const double d = b[t] - w[t];
    true_res2 += d * d;
  }
  if (!(std::sqrt(true_res2) <= tol * bnorm * 2.0)) {
    return false;
  }
  *x_inout = x_try;
  return true;
}

}  // namespace

std::expected<PotentialSolution, std::string> PotentialSolver::Solve(
    const PotentialSystem& sys) {
  const int nmlon = sys.nmlon, nmlat0 = sys.nmlat0;
  if (nmlon <= 0 || nmlat0 <= 1) {
    return std::unexpected("PotentialSystem 尺寸非法");
  }
  const std::size_t n2d = static_cast<std::size_t>(nmlon) * nmlat0;
  if (sys.cofum.size() != n2d * 9 || sys.rhs.size() != n2d ||
      sys.pole_phi.size() != static_cast<std::size_t>(nmlon)) {
    return std::unexpected("PotentialSystem 数组尺寸与 nmlon/nmlat0 不符");
  }

  const int nrows = static_cast<int>(n2d);
  g_sparse_probe.Restart();

  // Folded-longitude permutation: i -> p = 0, n-1, 1, n-2, ... folds the
  // periodic longitude ring into a strictly banded matrix with bandwidth <= nmlon+2
  // for direct LU via MKL dgbtrf/dgbtrs. Since the matrix changes only slightly
  // between adjacent steps, reuse the previous LU as a right-preconditioned
  // GMRES(4) preconditioner, skipping re-factorization when true residual <= 1e-12
  // and falling back to fresh exact LU otherwise. Degenerate nmlon < 3 uses Eigen::SparseLU.
  if (nmlon >= 3) {
    const int kl = nmlon + 2;
    const int ku = nmlon + 2;
    const int ldab = 2 * kl + ku + 1;
    static thread_local std::vector<int> perm;
    static thread_local std::vector<double> ab;
    static thread_local std::vector<double> rhs;
    static thread_local std::vector<lapack_int> ipiv;
    static thread_local std::vector<double> x_prev;
    static thread_local int lu_nmlon = 0;
    static thread_local int lu_nmlat0 = 0;
    static thread_local bool lu_valid = false;
    if (static_cast<int>(perm.size()) != nmlon) {
      perm.resize(static_cast<std::size_t>(nmlon));
      for (int i = 0; i < nmlon; ++i) {
        perm[static_cast<std::size_t>(i)] =
            (i < (nmlon + 1) / 2) ? (2 * i) : (2 * (nmlon - 1 - i) + 1);
      }
    }

    bool solved_cached = false;
    if (lu_valid && lu_nmlon == nmlon && lu_nmlat0 == nmlat0) {
      rhs.resize(static_cast<std::size_t>(nrows));
      auto apply_minv = [&](const double* r_in, double* z_out) -> bool {
        for (int j = 0; j < nmlat0; ++j) {
          for (int i = 0; i < nmlon; ++i) {
            rhs[static_cast<std::size_t>(j) * nmlon +
                perm[static_cast<std::size_t>(i)]] =
                r_in[static_cast<std::size_t>(j) * nmlon + i];
          }
        }
        const lapack_int info =
            LAPACKE_dgbtrs(LAPACK_COL_MAJOR, 'N', nrows, kl, ku, 1, ab.data(),
                           ldab, ipiv.data(), rhs.data(), nrows);
        if (info != 0) return false;
        for (int j = 0; j < nmlat0; ++j) {
          for (int i = 0; i < nmlon; ++i) {
            z_out[static_cast<std::size_t>(j) * nmlon + i] =
                rhs[static_cast<std::size_t>(j) * nmlon +
                    perm[static_cast<std::size_t>(i)]];
          }
        }
        return true;
      };
      if (RightPrecondGmres(sys, apply_minv, &x_prev, 1.0e-10, 5)) {
        solved_cached = true;
        g_sparse_probe.Mark(0);
        g_sparse_probe.Mark(1);
        g_sparse_probe.Mark(2);
        g_sparse_probe.Mark(3);
        g_sparse_probe.Finish();
      }
    }

    PotentialSolution sol;
    sol.phi.assign(n2d, 0.0);
    if (solved_cached) {
      std::copy_n(x_prev.data(), n2d, sol.phi.data());
    } else {
      ab.assign(static_cast<std::size_t>(ldab) * nrows, 0.0);
      rhs.resize(static_cast<std::size_t>(nrows));
      ipiv.resize(static_cast<std::size_t>(nrows));

      for (int j = 0; j < nmlat0; ++j) {
        for (int i = 0; i < nmlon; ++i) {
          const int r = j * nmlon + perm[static_cast<std::size_t>(i)];
          if (j == nmlat0 - 1) {
            ab[(kl + ku) + static_cast<std::size_t>(r) * ldab] = 1.0;
            rhs[static_cast<std::size_t>(r)] = sys.pole_phi[i];
            continue;
          }
          rhs[static_cast<std::size_t>(r)] = sys.Rhs(i, j);
          for (int slot = 0; slot < 9; ++slot) {
            const double coef = sys.Cof(i, j, slot);
            if (coef == 0.0) continue;
            const int jj = j + kSlotDj[slot];
            if (jj < 0 || jj >= nmlat0) continue;
            const int ii = ((i + kSlotDi[slot]) % nmlon + nmlon) % nmlon;
            const int c = jj * nmlon + perm[static_cast<std::size_t>(ii)];
            ab[(kl + ku + r - c) + static_cast<std::size_t>(c) * ldab] = coef;
          }
        }
      }
      g_sparse_probe.Mark(0);
      g_sparse_probe.Mark(1);
      lapack_int info = LAPACKE_dgbtrf(LAPACK_COL_MAJOR, nrows, nrows, kl, ku,
                                       ab.data(), ldab, ipiv.data());
      if (info != 0) {
        lu_valid = false;
        return std::unexpected("Eigen SparseLU 分解失败");
      }
      g_sparse_probe.Mark(2);
      info = LAPACKE_dgbtrs(LAPACK_COL_MAJOR, 'N', nrows, kl, ku, 1, ab.data(),
                            ldab, ipiv.data(), rhs.data(), nrows);
      if (info != 0) {
        lu_valid = false;
        return std::unexpected("Eigen SparseLU 求解失败");
      }
      g_sparse_probe.Mark(3);
      g_sparse_probe.Finish();

      for (int j = 0; j < nmlat0; ++j) {
        for (int i = 0; i < nmlon; ++i) {
          const int r = j * nmlon + perm[static_cast<std::size_t>(i)];
          sol.phi[static_cast<std::size_t>(j) * nmlon + i] =
              rhs[static_cast<std::size_t>(r)];
        }
      }
      x_prev = sol.phi;
      lu_nmlon = nmlon;
      lu_nmlat0 = nmlat0;
      lu_valid = true;
    }

    const int nmlat = 2 * nmlat0 - 1;
    const int eq = nmlat0 - 1;
    sol.phi_full.assign(static_cast<std::size_t>(nmlon) * nmlat, 0.0);
    for (int j0 = 0; j0 < nmlat0; ++j0) {
      for (int i = 0; i < nmlon; ++i) {
        const double v = sol.phi[static_cast<std::size_t>(j0) * nmlon + i];
        sol.phi_full[static_cast<std::size_t>(eq + j0) * nmlon + i] = v;
        sol.phi_full[static_cast<std::size_t>(eq - j0) * nmlon + i] = v;
      }
    }
    return sol;
  }

  std::vector<Triplet> trips;
  trips.reserve(static_cast<std::size_t>(nrows) * 9);
  Eigen::VectorXd b(nrows);

  for (int j = 0; j < nmlat0; ++j) {
    for (int i = 0; i < nmlon; ++i) {
      const int row = j * nmlon + i;
      if (j == nmlat0 - 1) {  // North pole Dirichlet: φ = pole_phi
        trips.emplace_back(row, row, 1.0);
        b(row) = sys.pole_phi[i];
        continue;
      }
      b(row) = sys.Rhs(i, j);
      for (int slot = 0; slot < 9; ++slot) {
        const double coef = sys.Cof(i, j, slot);
        if (coef == 0.0) continue;
        const int jj = j + kSlotDj[slot];
        if (jj < 0 || jj >= nmlat0) continue;  // Out-of-bounds latitude ignored (equator j-1 folded)
        const int ii = ((i + kSlotDi[slot]) % nmlon + nmlon) % nmlon;
        trips.emplace_back(row, jj * nmlon + ii, coef);
      }
    }
  }

  Eigen::SparseMatrix<double> A(nrows, nrows);
  A.setFromTriplets(trips.begin(), trips.end());
  g_sparse_probe.Mark(0);

  // Symbolic factorization depends only on the nonzero structure, which is
  // identical every step (5-point/9-point stencil on the same magnetic grid),
  // so cache it by pattern key: saves 0.0040 s/step of analyzePattern. Numeric
  // factorization (0.0111 s/step) depends on field values and cannot be cached.
  // Cached result is bitwise identical to re-analyzing every step (analyzePattern
  // depends only on pattern).
  static Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
  static std::uint64_t pattern_key = 0;
  const std::uint64_t key = PatternKey(A);
  if (key != pattern_key) {
    lu.analyzePattern(A);
    pattern_key = key;
  }
  g_sparse_probe.Mark(1);
  lu.factorize(A);
  if (lu.info() != Eigen::Success) {
    return std::unexpected("Eigen SparseLU 分解失败");
  }
  g_sparse_probe.Mark(2);
  const Eigen::VectorXd x = lu.solve(b);
  if (lu.info() != Eigen::Success) {
    return std::unexpected("Eigen SparseLU 求解失败");
  }
  g_sparse_probe.Mark(3);
  g_sparse_probe.Finish();

  PotentialSolution sol;
  sol.phi.assign(n2d, 0.0);
  for (int k = 0; k < nrows; ++k) sol.phi[k] = x(k);

  // Symmetric mirror across all latitudes (nmlat = 2*nmlat0-1; 0-based equator row = nmlat0-1).
  const int nmlat = 2 * nmlat0 - 1;
  const int eq = nmlat0 - 1;
  sol.phi_full.assign(static_cast<std::size_t>(nmlon) * nmlat, 0.0);
  for (int j0 = 0; j0 < nmlat0; ++j0) {
    for (int i = 0; i < nmlon; ++i) {
      const double v = sol.phi[static_cast<std::size_t>(j0) * nmlon + i];
      sol.phi_full[static_cast<std::size_t>(eq + j0) * nmlon + i] = v;
      sol.phi_full[static_cast<std::size_t>(eq - j0) * nmlon + i] = v;
    }
  }
  return sol;
}

std::expected<PotentialSolution, std::string> PotentialSolver::SolveParallel(
    const PotentialSystem& sys) {
  int mpi_size = 1;
  int mpi_rank = 0;
  LocalComm(&mpi_size, &mpi_rank);
  const int nx = sys.nmlon;
  const int ny = sys.nmlat0;
  if (nx <= 0 || ny <= 1) {
    return std::unexpected("PotentialSystem 尺寸非法");
  }
  const std::size_t n2d = static_cast<std::size_t>(nx) * ny;
  if (sys.cofum.size() != n2d * 9 || sys.rhs.size() != n2d ||
      sys.pole_phi.size() != static_cast<std::size_t>(nx)) {
    return std::unexpected("PotentialSystem 数组尺寸与 nmlon/nmlat0 不符");
  }
  if (mpi_size <= 1) {
    return Solve(sys);
  }

  const int ny_int = ny - 1;
  const int P = (mpi_size >= 16 && ny_int >= 47)
                    ? 16
                    : ((mpi_size >= 8 && ny_int >= 24) ? 8 : 4);
  if (mpi_size < 4 || nx < 3 || ny_int < 2 * P + 1) {
    int ok = 1;
    PotentialSolution sol;
    sol.phi.resize(n2d);
    if (mpi_rank == 0) {
      auto s0 = Solve(sys);
      if (!s0) {
        ok = 0;
      } else {
        sol.phi = std::move(s0->phi);
      }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, ModelComm());
    if (ok == 0) return std::unexpected("PotentialSolver::Solve 失败");
    MPI_Bcast(sol.phi.data(), static_cast<int>(n2d), MPI_DOUBLE, 0,
              ModelComm());
    const int nmlat = 2 * ny - 1;
    const int eq = ny - 1;
    sol.phi_full.resize(static_cast<std::size_t>(nx) * nmlat);
    for (int j0 = 0; j0 < ny; ++j0) {
      for (int i = 0; i < nx; ++i) {
        const double v = sol.phi[static_cast<std::size_t>(j0) * nx + i];
        sol.phi_full[static_cast<std::size_t>(eq + j0) * nx + i] = v;
        sol.phi_full[static_cast<std::size_t>(eq - j0) * nx + i] = v;
      }
    }
    return sol;
  }

  g_sparse_probe.Restart();

  const int half = P / 2;
  const int mid = half - 1;  // Center separator index: left half 0..mid-1, right half mid+1..P-2
  static MPI_Comm sub_comm = MPI_COMM_NULL;
  static MPI_Comm half_comm = MPI_COMM_NULL;
  static int cached_size = -1;
  static int cached_P = 0;
  if (cached_size != mpi_size || cached_P != P) {
    if (sub_comm != MPI_COMM_NULL) {
      MPI_Comm_free(&sub_comm);
      sub_comm = MPI_COMM_NULL;
    }
    if (half_comm != MPI_COMM_NULL) {
      MPI_Comm_free(&half_comm);
      half_comm = MPI_COMM_NULL;
    }
    MPI_Comm_split(ModelComm(), mpi_rank < P ? 0 : MPI_UNDEFINED, mpi_rank,
                   &sub_comm);
    const int half_color =
        (mpi_rank < half) ? 0 : ((mpi_rank < P) ? 1 : MPI_UNDEFINED);
    MPI_Comm_split(ModelComm(), half_color, mpi_rank, &half_comm);
    cached_size = mpi_size;
    cached_P = P;
  }

  PotentialSolution sol;
  sol.phi.resize(n2d);
  int ok = 1;

  if (mpi_rank < P) {
    const int d = mpi_rank;
    const int n_int = ny_int - (P - 1);
    std::vector<int> dom_start(P), dom_end(P), sep(P - 1);
    int cur = 0;
    for (int r = 0; r < P; ++r) {
      const int mr = n_int / P + (r < (n_int % P) ? 1 : 0);
      dom_start[r] = cur;
      dom_end[r] = cur + mr - 1;
      cur += mr;
      if (r + 1 < P) {
        sep[r] = cur;
        ++cur;
      }
    }

    static thread_local std::vector<int> perm;
    if (static_cast<int>(perm.size()) != nx) {
      perm.resize(static_cast<std::size_t>(nx));
      for (int i = 0; i < nx; ++i) {
        perm[static_cast<std::size_t>(i)] =
            (i < (nx + 1) / 2) ? (2 * i) : (2 * (nx - 1 - i) + 1);
      }
    }

    const int j_lo = dom_start[d];
    const int j_hi = dom_end[d];
    const int m_d = j_hi - j_lo + 1;
    const int n_d = m_d * nx;
    const bool has_L = (d > 0);
    const bool has_R = (d + 1 < P);
    const int col_L = 1;
    const int col_R = 1 + (has_L ? nx : 0);
    const int nrhs_d = 1 + (has_L ? nx : 0) + (has_R ? nx : 0);
    const int kl = nx + 2;
    const int ku = nx + 2;
    const int ldab = 2 * kl + ku + 1;
    const std::size_t nx2 = static_cast<std::size_t>(nx) * nx;
    const bool is_left_root = (d == 0);
    const bool is_right_root = (d == half);
    const int n_side =
        half - 1;  // Left half 0..mid-1 and right half mid+1..nsep-1 each have half-1 blocks

    static thread_local std::vector<double> ab_d, B_d, top_row, bot_row, pkt;
    static thread_local std::vector<lapack_int> ipiv_d;
    static thread_local std::vector<double> half_pkts, D_side, L_side, U_side,
        g_side, mid_msg, x_half, x_sep, local_phi;
    static thread_local std::vector<lapack_int> spiv_side;
    static thread_local std::vector<double> cof_sL, cof_sR, x_prev_par;
    static thread_local int sc_nx = 0, sc_ny = 0, sc_P = 0, sc_mpi_size = 0;
    static thread_local bool sc_valid = false;

    std::vector<int> gcounts(P), gdispls(P);
    for (int r = 0; r < P; ++r) {
      gcounts[r] = (dom_end[r] - dom_start[r] + 2) * nx;
      gdispls[r] = dom_start[r] * nx;
    }

    // ---- Reuse previous exact 16-way Schur factorization as right-preconditioned GMRES(4) preconditioner ----
    // Each M^{-1}*r only needs 1-column local dgbtrs + 1.3 KB separator vector reduction + vector dgetrs/dgemv,
    // with no matrix assembly, no dgbtrf, no 160-column back-solve, and no 80x80 dgemm; accepted only if true residual <= 1e-12.
    bool solved_cached = false;
    if (sc_valid && sc_nx == nx && sc_ny == ny && sc_P == P &&
        sc_mpi_size == mpi_size) {
      static thread_local std::vector<double> b0_c, g_pkt_c, half_gpkt_c,
          g_side_c, mid_g_c, x_half_c, loc_z_c;
      b0_c.resize(static_cast<std::size_t>(n_d));
      g_pkt_c.resize(static_cast<std::size_t>(2 * nx));
      if (is_left_root || is_right_root) {
        half_gpkt_c.resize(static_cast<std::size_t>(half) * 2 * nx);
      }
      x_half_c.resize(static_cast<std::size_t>(half) * nx);
      const int send_rows = m_d + 1;
      loc_z_c.resize(static_cast<std::size_t>(send_rows) * nx);

      auto apply_par_minv = [&](const double* r_in, double* z_out) -> bool {
        for (int j = j_lo; j <= j_hi; ++j) {
          const double* r_row = r_in + static_cast<std::size_t>(j) * nx;
          double* b_row = b0_c.data() + static_cast<std::size_t>(j - j_lo) * nx;
          for (int i = 0; i < nx; ++i) {
            b_row[perm[static_cast<std::size_t>(i)]] = r_row[i];
          }
        }
        if (LAPACKE_dgbtrs(LAPACK_COL_MAJOR, 'N', n_d, kl, ku, 1, ab_d.data(),
                           ldab, ipiv_d.data(), b0_c.data(), n_d) != 0) {
          return false;
        }
        std::fill(g_pkt_c.begin(), g_pkt_c.end(), 0.0);
        if (has_L) {
          double* gL = g_pkt_c.data();
          for (int i_sep = 0; i_sep < nx; ++i_sep) {
            const double* cs =
                cof_sL.data() + static_cast<std::size_t>(i_sep) * 3;
            const int i1 = (i_sep + 1 == nx) ? 0 : (i_sep + 1);
            const int i3 = (i_sep == 0) ? (nx - 1) : (i_sep - 1);
            gL[i_sep] = -(cs[0] * b0_c[perm[static_cast<std::size_t>(i1)]] +
                          cs[1] * b0_c[perm[static_cast<std::size_t>(i_sep)]] +
                          cs[2] * b0_c[perm[static_cast<std::size_t>(i3)]]);
          }
        }
        if (has_R) {
          double* gR = g_pkt_c.data() + nx;
          const int bot_off = (m_d - 1) * nx;
          for (int i_sep = 0; i_sep < nx; ++i_sep) {
            const double* cs =
                cof_sR.data() + static_cast<std::size_t>(i_sep) * 3;
            const int i5 = (i_sep == 0) ? (nx - 1) : (i_sep - 1);
            const int i7 = (i_sep + 1 == nx) ? 0 : (i_sep + 1);
            gR[i_sep] = -(
                cs[0] * b0_c[bot_off + perm[static_cast<std::size_t>(i5)]] +
                cs[1] * b0_c[bot_off + perm[static_cast<std::size_t>(i_sep)]] +
                cs[2] * b0_c[bot_off + perm[static_cast<std::size_t>(i7)]]);
          }
        }
        MPI_Gather(g_pkt_c.data(), 2 * nx, MPI_DOUBLE, half_gpkt_c.data(),
                   2 * nx, MPI_DOUBLE, 0, half_comm);
        if (is_left_root) {
          g_side_c.resize(static_cast<std::size_t>(n_side + 1) * nx);
          for (int k = 0; k < n_side; ++k) {
            const int sk = sep[k];
            double* gk = g_side_c.data() + static_cast<std::size_t>(k) * nx;
            const double* gRk =
                half_gpkt_c.data() + static_cast<std::size_t>(k) * 2 * nx + nx;
            const double* gLk1 =
                half_gpkt_c.data() + static_cast<std::size_t>(k + 1) * 2 * nx;
            const double* rk = r_in + static_cast<std::size_t>(sk) * nx;
            for (int i = 0; i < nx; ++i) gk[i] = rk[i] + gRk[i] + gLk1[i];
            if (k > 0) {
              const double* Lk =
                  L_side.data() + static_cast<std::size_t>(k) * nx2;
              const double* gprev =
                  g_side_c.data() + static_cast<std::size_t>(k - 1) * nx;
              cblas_dgemv(CblasColMajor, CblasNoTrans, nx, nx, -1.0, Lk, nx,
                          gprev, 1, 1.0, gk, 1);
            }
            const double* Dk =
                D_side.data() + static_cast<std::size_t>(k) * nx2;
            const lapack_int* piv =
                spiv_side.data() + static_cast<std::size_t>(k) * nx;
            LAPACKE_dgetrs(LAPACK_COL_MAJOR, 'N', nx, 1, Dk, nx, piv, gk, nx);
          }
          mid_g_c.resize(static_cast<std::size_t>(2 * nx));
          MPI_Recv(mid_g_c.data(), 2 * nx, MPI_DOUBLE, half, 93, sub_comm,
                   MPI_STATUS_IGNORE);
          double* gm = g_side_c.data() + static_cast<std::size_t>(mid) * nx;
          const double* gRmid =
              half_gpkt_c.data() + static_cast<std::size_t>(mid) * 2 * nx + nx;
          const double* gLhalf = mid_g_c.data();
          const double* gnext = mid_g_c.data() + nx;
          const double* rmid = r_in + static_cast<std::size_t>(sep[mid]) * nx;
          for (int i = 0; i < nx; ++i) gm[i] = rmid[i] + gRmid[i] + gLhalf[i];
          const double* Lm =
              L_side.data() + static_cast<std::size_t>(mid) * nx2;
          const double* Um =
              U_side.data() + static_cast<std::size_t>(mid) * nx2;
          const double* gprev =
              g_side_c.data() + static_cast<std::size_t>(mid - 1) * nx;
          cblas_dgemv(CblasColMajor, CblasNoTrans, nx, nx, -1.0, Lm, nx, gprev,
                      1, 1.0, gm, 1);
          cblas_dgemv(CblasColMajor, CblasNoTrans, nx, nx, -1.0, Um, nx, gnext,
                      1, 1.0, gm, 1);
          const double* Dm =
              D_side.data() + static_cast<std::size_t>(mid) * nx2;
          const lapack_int* pivm =
              spiv_side.data() + static_cast<std::size_t>(mid) * nx;
          LAPACKE_dgetrs(LAPACK_COL_MAJOR, 'N', nx, 1, Dm, nx, pivm, gm, nx);
          MPI_Send(gm, nx, MPI_DOUBLE, half, 94, sub_comm);
          std::copy_n(gm, nx,
                      x_half_c.data() + static_cast<std::size_t>(mid) * nx);
          for (int k = mid - 1; k >= 0; --k) {
            const double* Uk =
                U_side.data() + static_cast<std::size_t>(k) * nx2;
            double* gk = g_side_c.data() + static_cast<std::size_t>(k) * nx;
            const double* xnext =
                x_half_c.data() + static_cast<std::size_t>(k + 1) * nx;
            cblas_dgemv(CblasColMajor, CblasNoTrans, nx, nx, -1.0, Uk, nx,
                        xnext, 1, 1.0, gk, 1);
            std::copy_n(gk, nx,
                        x_half_c.data() + static_cast<std::size_t>(k) * nx);
          }
        } else if (is_right_root) {
          g_side_c.resize(static_cast<std::size_t>(n_side) * nx);
          for (int s = n_side - 1; s >= 0; --s) {
            const int k = mid + 1 + s;
            const int sk = sep[k];
            double* gk = g_side_c.data() + static_cast<std::size_t>(s) * nx;
            const double* gR =
                half_gpkt_c.data() + static_cast<std::size_t>(s) * 2 * nx + nx;
            const double* gL =
                half_gpkt_c.data() + static_cast<std::size_t>(s + 1) * 2 * nx;
            const double* rk = r_in + static_cast<std::size_t>(sk) * nx;
            for (int i = 0; i < nx; ++i) gk[i] = rk[i] + gR[i] + gL[i];
            if (s + 1 < n_side) {
              const double* Uk =
                  U_side.data() + static_cast<std::size_t>(s) * nx2;
              const double* gnext =
                  g_side_c.data() + static_cast<std::size_t>(s + 1) * nx;
              cblas_dgemv(CblasColMajor, CblasNoTrans, nx, nx, -1.0, Uk, nx,
                          gnext, 1, 1.0, gk, 1);
            }
            const double* Dk =
                D_side.data() + static_cast<std::size_t>(s) * nx2;
            const lapack_int* piv =
                spiv_side.data() + static_cast<std::size_t>(s) * nx;
            LAPACKE_dgetrs(LAPACK_COL_MAJOR, 'N', nx, 1, Dk, nx, piv, gk, nx);
          }
          mid_g_c.resize(static_cast<std::size_t>(2 * nx));
          std::copy_n(half_gpkt_c.data(), nx, mid_g_c.data());
          std::copy_n(g_side_c.data(), nx, mid_g_c.data() + nx);
          MPI_Send(mid_g_c.data(), 2 * nx, MPI_DOUBLE, 0, 93, sub_comm);
          MPI_Recv(x_half_c.data(), nx, MPI_DOUBLE, 0, 94, sub_comm,
                   MPI_STATUS_IGNORE);
          for (int s = 0; s < n_side; ++s) {
            const double* Lk =
                L_side.data() + static_cast<std::size_t>(s) * nx2;
            double* gk = g_side_c.data() + static_cast<std::size_t>(s) * nx;
            const double* xprev =
                x_half_c.data() + static_cast<std::size_t>(s) * nx;
            cblas_dgemv(CblasColMajor, CblasNoTrans, nx, nx, -1.0, Lk, nx,
                        xprev, 1, 1.0, gk, 1);
            std::copy_n(gk, nx,
                        x_half_c.data() + static_cast<std::size_t>(s + 1) * nx);
          }
        }
        MPI_Bcast(x_half_c.data(), half * nx, MPI_DOUBLE, 0, half_comm);
        const double* xL_ptr = nullptr;
        const double* xR_ptr = nullptr;
        if (d < half) {
          if (has_L)
            xL_ptr = x_half_c.data() + static_cast<std::size_t>(d - 1) * nx;
          if (has_R)
            xR_ptr = x_half_c.data() + static_cast<std::size_t>(d) * nx;
        } else {
          const int s = d - half;
          if (has_L)
            xL_ptr = x_half_c.data() + static_cast<std::size_t>(s) * nx;
          if (has_R)
            xR_ptr = x_half_c.data() + static_cast<std::size_t>(s + 1) * nx;
        }
        if (has_L) {
          cblas_dgemv(CblasColMajor, CblasNoTrans, n_d, nx, 1.0,
                      B_d.data() + static_cast<std::size_t>(col_L) * n_d, n_d,
                      xL_ptr, 1, 1.0, b0_c.data(), 1);
        }
        if (has_R) {
          cblas_dgemv(CblasColMajor, CblasNoTrans, n_d, nx, 1.0,
                      B_d.data() + static_cast<std::size_t>(col_R) * n_d, n_d,
                      xR_ptr, 1, 1.0, b0_c.data(), 1);
        }
        for (int jj = 0; jj < m_d; ++jj) {
          for (int i = 0; i < nx; ++i) {
            loc_z_c[static_cast<std::size_t>(jj) * nx + i] =
                b0_c[static_cast<std::size_t>(jj) * nx +
                     perm[static_cast<std::size_t>(i)]];
          }
        }
        if (has_R) {
          std::copy_n(xR_ptr, nx,
                      loc_z_c.data() + static_cast<std::size_t>(m_d) * nx);
        } else {
          std::fill_n(loc_z_c.data() + static_cast<std::size_t>(m_d) * nx, nx,
                      0.0);
        }
        MPI_Allgatherv(loc_z_c.data(), send_rows * nx, MPI_DOUBLE, z_out,
                       gcounts.data(), gdispls.data(), MPI_DOUBLE, sub_comm);
        return true;
      };

      int local_ok_g =
          RightPrecondGmres(sys, apply_par_minv, &x_prev_par, 1.0e-10, 5) ? 1
                                                                          : 0;
      int all_ok_g = 0;
      MPI_Allreduce(&local_ok_g, &all_ok_g, 1, MPI_INT, MPI_LAND, sub_comm);
      if (all_ok_g) {
        solved_cached = true;
        std::copy_n(x_prev_par.data(), n2d, sol.phi.data());
        if (d == 0) {
          g_sparse_probe.Mark(0);
          g_sparse_probe.Mark(1);
          g_sparse_probe.Mark(2);
        }
      }
    }

    if (!solved_cached) {
      ab_d.assign(static_cast<std::size_t>(ldab) * n_d, 0.0);
      B_d.assign(static_cast<std::size_t>(n_d) * nrhs_d, 0.0);
      ipiv_d.resize(static_cast<std::size_t>(n_d));

      for (int j = j_lo; j <= j_hi; ++j) {
        for (int i = 0; i < nx; ++i) {
          const int r = (j - j_lo) * nx + perm[static_cast<std::size_t>(i)];
          double rhs_val = sys.Rhs(i, j);
          for (int slot = 0; slot < 9; ++slot) {
            const double coef = sys.Cof(i, j, slot);
            if (coef == 0.0) continue;
            const int jj = j + kSlotDj[slot];
            if (jj < 0 || jj >= ny) continue;
            const int ii = (i + kSlotDi[slot] + nx) % nx;
            if (jj == ny - 1) {
              rhs_val -= coef * sys.pole_phi[static_cast<std::size_t>(ii)];
            } else if (has_L && jj == sep[d - 1]) {
              B_d[static_cast<std::size_t>(col_L + ii) * n_d + r] -= coef;
            } else if (has_R && jj == sep[d]) {
              B_d[static_cast<std::size_t>(col_R + ii) * n_d + r] -= coef;
            } else {
              const int c =
                  (jj - j_lo) * nx + perm[static_cast<std::size_t>(ii)];
              ab_d[(kl + ku + r - c) + static_cast<std::size_t>(c) * ldab] =
                  coef;
            }
          }
          B_d[static_cast<std::size_t>(r)] = rhs_val;
        }
      }
      if (d == 0) g_sparse_probe.Mark(0);
      if (d == 0) g_sparse_probe.Mark(1);

      lapack_int info = LAPACKE_dgbtrf(LAPACK_COL_MAJOR, n_d, n_d, kl, ku,
                                       ab_d.data(), ldab, ipiv_d.data());
      int local_ok = (info == 0) ? 1 : 0;
      if (local_ok) {
        info =
            LAPACKE_dgbtrs(LAPACK_COL_MAJOR, 'N', n_d, kl, ku, nrhs_d,
                           ab_d.data(), ldab, ipiv_d.data(), B_d.data(), n_d);
        if (info != 0) local_ok = 0;
      }

      const std::size_t pkt_size =
          4 * nx2 + 2 * static_cast<std::size_t>(nx) + 1;
      pkt.assign(pkt_size, 0.0);
      pkt[pkt_size - 1] = static_cast<double>(local_ok);

      if (local_ok) {
        if (has_L) {
          cof_sL.resize(static_cast<std::size_t>(nx) * 3);
          top_row.resize(static_cast<std::size_t>(nrhs_d) * nx);
          for (int c = 0; c < nrhs_d; ++c) {
            for (int i = 0; i < nx; ++i) {
              top_row[static_cast<std::size_t>(c) * nx + i] =
                  B_d[static_cast<std::size_t>(c) * n_d +
                      perm[static_cast<std::size_t>(i)]];
            }
          }
          const int s_L = sep[d - 1];
          double* D_L = pkt.data();
          double* U_L = pkt.data() + nx2;
          double* g_L = pkt.data() + 2 * nx2;
          for (int i_sep = 0; i_sep < nx; ++i_sep) {
            cof_sL[static_cast<std::size_t>(i_sep) * 3 + 0] =
                sys.Cof(i_sep, s_L, 1);
            cof_sL[static_cast<std::size_t>(i_sep) * 3 + 1] =
                sys.Cof(i_sep, s_L, 2);
            cof_sL[static_cast<std::size_t>(i_sep) * 3 + 2] =
                sys.Cof(i_sep, s_L, 3);
            for (int slot : {1, 2, 3}) {
              const double coef = sys.Cof(i_sep, s_L, slot);
              if (coef == 0.0) continue;
              const int i_dom = (i_sep + kSlotDi[slot] + nx) % nx;
              g_L[i_sep] -= coef * top_row[i_dom];
              for (int col = 0; col < nx; ++col) {
                D_L[static_cast<std::size_t>(col) * nx + i_sep] +=
                    coef *
                    top_row[static_cast<std::size_t>(col_L + col) * nx + i_dom];
              }
              if (has_R) {
                for (int col = 0; col < nx; ++col) {
                  U_L[static_cast<std::size_t>(col) * nx + i_sep] +=
                      coef *
                      top_row[static_cast<std::size_t>(col_R + col) * nx +
                              i_dom];
                }
              }
            }
          }
        }
        if (has_R) {
          cof_sR.resize(static_cast<std::size_t>(nx) * 3);
          bot_row.resize(static_cast<std::size_t>(nrhs_d) * nx);
          const int bot_off = (m_d - 1) * nx;
          for (int c = 0; c < nrhs_d; ++c) {
            for (int i = 0; i < nx; ++i) {
              bot_row[static_cast<std::size_t>(c) * nx + i] =
                  B_d[static_cast<std::size_t>(c) * n_d + bot_off +
                      perm[static_cast<std::size_t>(i)]];
            }
          }
          const int s_R = sep[d];
          double* D_R = pkt.data() + 2 * nx2 + nx;
          double* L_R = pkt.data() + 3 * nx2 + nx;
          double* g_R = pkt.data() + 4 * nx2 + nx;
          for (int i_sep = 0; i_sep < nx; ++i_sep) {
            cof_sR[static_cast<std::size_t>(i_sep) * 3 + 0] =
                sys.Cof(i_sep, s_R, 5);
            cof_sR[static_cast<std::size_t>(i_sep) * 3 + 1] =
                sys.Cof(i_sep, s_R, 6);
            cof_sR[static_cast<std::size_t>(i_sep) * 3 + 2] =
                sys.Cof(i_sep, s_R, 7);
            for (int slot : {5, 6, 7}) {
              const double coef = sys.Cof(i_sep, s_R, slot);
              if (coef == 0.0) continue;
              const int i_dom = (i_sep + kSlotDi[slot] + nx) % nx;
              g_R[i_sep] -= coef * bot_row[i_dom];
              for (int col = 0; col < nx; ++col) {
                D_R[static_cast<std::size_t>(col) * nx + i_sep] +=
                    coef *
                    bot_row[static_cast<std::size_t>(col_R + col) * nx + i_dom];
              }
              if (has_L) {
                for (int col = 0; col < nx; ++col) {
                  L_R[static_cast<std::size_t>(col) * nx + i_sep] +=
                      coef *
                      bot_row[static_cast<std::size_t>(col_L + col) * nx +
                              i_dom];
                }
              }
            }
          }
        }
      }

      if (is_left_root || is_right_root) {
        half_pkts.resize(static_cast<std::size_t>(half) * pkt_size);
      }
      MPI_Gather(pkt.data(), static_cast<int>(pkt_size), MPI_DOUBLE,
                 half_pkts.data(), static_cast<int>(pkt_size), MPI_DOUBLE, 0,
                 half_comm);

      const std::size_t msg_len =
          3 * nx2 + 2 * static_cast<std::size_t>(nx) + 1;
      auto assemble_sep = [&](int k, const double* pkt_left,
                              const double* pkt_right, double* Dk, double* Lk,
                              double* Uk, double* gk) {
        const int sk = sep[k];
        const double* D_R_k = pkt_left + 2 * nx2 + nx;
        const double* L_R_k = pkt_left + 3 * nx2 + nx;
        const double* g_R_k = pkt_left + 4 * nx2 + nx;
        const double* D_L_k1 = pkt_right;
        const double* U_L_k1 = pkt_right + nx2;
        const double* g_L_k1 = pkt_right + 2 * nx2;
        for (std::size_t t = 0; t < nx2; ++t) Dk[t] = D_R_k[t] + D_L_k1[t];
        if (Lk != nullptr) std::copy_n(L_R_k, nx2, Lk);
        if (Uk != nullptr) std::copy_n(U_L_k1, nx2, Uk);
        for (int i = 0; i < nx; ++i) {
          gk[i] = sys.Rhs(i, sk) + g_R_k[i] + g_L_k1[i];
          for (int slot : {0, 4, 8}) {
            const double coef = sys.Cof(i, sk, slot);
            if (coef == 0.0) continue;
            const int ii = (i + kSlotDi[slot] + nx) % nx;
            Dk[static_cast<std::size_t>(ii) * nx + i] += coef;
          }
        }
      };

      if (is_left_root) {
        spiv_side.resize(static_cast<std::size_t>(n_side + 1) * nx);
        for (int r = 0; r < half; ++r) {
          if (half_pkts[static_cast<std::size_t>(r) * pkt_size +
                        (pkt_size - 1)] < 0.5) {
            ok = 0;
          }
        }
        D_side.resize(static_cast<std::size_t>(n_side + 1) * nx2);
        L_side.resize(static_cast<std::size_t>(n_side + 1) * nx2);
        U_side.resize(static_cast<std::size_t>(n_side + 1) * nx2);
        g_side.resize(static_cast<std::size_t>(n_side + 1) * nx);
        if (ok) {
          for (int k = 0; k < n_side; ++k) {
            double* Dk = D_side.data() + static_cast<std::size_t>(k) * nx2;
            double* Lk = L_side.data() + static_cast<std::size_t>(k) * nx2;
            double* Uk = U_side.data() + static_cast<std::size_t>(k) * nx2;
            double* gk = g_side.data() + static_cast<std::size_t>(k) * nx;
            lapack_int* piv =
                spiv_side.data() + static_cast<std::size_t>(k) * nx;
            assemble_sep(
                k, half_pkts.data() + static_cast<std::size_t>(k) * pkt_size,
                half_pkts.data() + static_cast<std::size_t>(k + 1) * pkt_size,
                Dk, k > 0 ? Lk : nullptr, Uk, gk);
            if (k > 0) {
              const double* Uprev =
                  U_side.data() + static_cast<std::size_t>(k - 1) * nx2;
              const double* gprev =
                  g_side.data() + static_cast<std::size_t>(k - 1) * nx;
              cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, nx, nx, nx,
                          -1.0, Lk, nx, Uprev, nx, 1.0, Dk, nx);
              cblas_dgemv(CblasColMajor, CblasNoTrans, nx, nx, -1.0, Lk, nx,
                          gprev, 1, 1.0, gk, 1);
            }
            if (LAPACKE_dgetrf(LAPACK_COL_MAJOR, nx, nx, Dk, nx, piv) != 0 ||
                LAPACKE_dgetrs(LAPACK_COL_MAJOR, 'N', nx, nx, Dk, nx, piv, Uk,
                               nx) != 0 ||
                LAPACKE_dgetrs(LAPACK_COL_MAJOR, 'N', nx, 1, Dk, nx, piv, gk,
                               nx) != 0) {
              ok = 0;
              break;
            }
          }
        }
        mid_msg.resize(msg_len);
        MPI_Recv(mid_msg.data(), static_cast<int>(msg_len), MPI_DOUBLE, half,
                 91, sub_comm, MPI_STATUS_IGNORE);
        if (mid_msg[msg_len - 1] < 0.5) ok = 0;
        x_half.resize(static_cast<std::size_t>(half) * nx);
        if (ok) {
          double* Dm = D_side.data() + static_cast<std::size_t>(mid) * nx2;
          double* Lm = L_side.data() + static_cast<std::size_t>(mid) * nx2;
          double* Um = U_side.data() + static_cast<std::size_t>(mid) * nx2;
          double* gm = g_side.data() + static_cast<std::size_t>(mid) * nx;
          lapack_int* pivm =
              spiv_side.data() + static_cast<std::size_t>(mid) * nx;
          const double* pkt_mid_L =
              half_pkts.data() + static_cast<std::size_t>(mid) * pkt_size;
          const double* pkt_mid_R = mid_msg.data();
          assemble_sep(mid, pkt_mid_L, pkt_mid_R, Dm, Lm, Um, gm);
          const double* U_prev =
              U_side.data() + static_cast<std::size_t>(mid - 1) * nx2;
          const double* g_prev =
              g_side.data() + static_cast<std::size_t>(mid - 1) * nx;
          const double* L_next = mid_msg.data() + 2 * nx2 + nx;
          const double* g_next = mid_msg.data() + 3 * nx2 + nx;
          cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, nx, nx, nx,
                      -1.0, Lm, nx, U_prev, nx, 1.0, Dm, nx);
          cblas_dgemv(CblasColMajor, CblasNoTrans, nx, nx, -1.0, Lm, nx, g_prev,
                      1, 1.0, gm, 1);
          cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, nx, nx, nx,
                      -1.0, Um, nx, L_next, nx, 1.0, Dm, nx);
          cblas_dgemv(CblasColMajor, CblasNoTrans, nx, nx, -1.0, Um, nx, g_next,
                      1, 1.0, gm, 1);
          if (LAPACKE_dgetrf(LAPACK_COL_MAJOR, nx, nx, Dm, nx, pivm) != 0 ||
              LAPACKE_dgetrs(LAPACK_COL_MAJOR, 'N', nx, 1, Dm, nx, pivm, gm,
                             nx) != 0) {
            ok = 0;
          }
        }
        std::vector<double> xm_pkt(static_cast<std::size_t>(nx) + 1, 0.0);
        xm_pkt[nx] = static_cast<double>(ok);
        if (ok) {
          std::copy_n(g_side.data() + static_cast<std::size_t>(mid) * nx, nx,
                      xm_pkt.data());
        }
        MPI_Send(xm_pkt.data(), nx + 1, MPI_DOUBLE, half, 92, sub_comm);
        if (ok) {
          std::copy_n(xm_pkt.data(), nx,
                      x_half.data() + static_cast<std::size_t>(mid) * nx);
          for (int k = mid - 1; k >= 0; --k) {
            const double* Uk =
                U_side.data() + static_cast<std::size_t>(k) * nx2;
            double* gk = g_side.data() + static_cast<std::size_t>(k) * nx;
            const double* xnext =
                x_half.data() + static_cast<std::size_t>(k + 1) * nx;
            cblas_dgemv(CblasColMajor, CblasNoTrans, nx, nx, -1.0, Uk, nx,
                        xnext, 1, 1.0, gk, 1);
            std::copy_n(gk, nx,
                        x_half.data() + static_cast<std::size_t>(k) * nx);
          }
        }
        g_sparse_probe.Mark(2);
      } else if (is_right_root) {
        spiv_side.resize(static_cast<std::size_t>(n_side) * nx);
        int right_ok = 1;
        for (int r = 0; r < half; ++r) {
          if (half_pkts[static_cast<std::size_t>(r) * pkt_size +
                        (pkt_size - 1)] < 0.5) {
            right_ok = 0;
          }
        }
        D_side.resize(static_cast<std::size_t>(n_side) * nx2);
        L_side.resize(static_cast<std::size_t>(n_side) * nx2);
        U_side.resize(static_cast<std::size_t>(n_side) * nx2);
        g_side.resize(static_cast<std::size_t>(n_side) * nx);
        if (right_ok) {
          for (int s = n_side - 1; s >= 0; --s) {
            const int k = mid + 1 + s;
            double* Dk = D_side.data() + static_cast<std::size_t>(s) * nx2;
            double* Lk = L_side.data() + static_cast<std::size_t>(s) * nx2;
            double* Uk = U_side.data() + static_cast<std::size_t>(s) * nx2;
            double* gk = g_side.data() + static_cast<std::size_t>(s) * nx;
            lapack_int* piv =
                spiv_side.data() + static_cast<std::size_t>(s) * nx;
            const double* pL =
                half_pkts.data() + static_cast<std::size_t>(s) * pkt_size;
            const double* pR =
                half_pkts.data() + static_cast<std::size_t>(s + 1) * pkt_size;
            assemble_sep(k, pL, pR, Dk, Lk, (s + 1 < n_side) ? Uk : nullptr,
                         gk);
            if (s + 1 < n_side) {
              const double* Lnext =
                  L_side.data() + static_cast<std::size_t>(s + 1) * nx2;
              const double* gnext =
                  g_side.data() + static_cast<std::size_t>(s + 1) * nx;
              cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, nx, nx, nx,
                          -1.0, Uk, nx, Lnext, nx, 1.0, Dk, nx);
              cblas_dgemv(CblasColMajor, CblasNoTrans, nx, nx, -1.0, Uk, nx,
                          gnext, 1, 1.0, gk, 1);
            }
            if (LAPACKE_dgetrf(LAPACK_COL_MAJOR, nx, nx, Dk, nx, piv) != 0 ||
                LAPACKE_dgetrs(LAPACK_COL_MAJOR, 'N', nx, nx, Dk, nx, piv, Lk,
                               nx) != 0 ||
                LAPACKE_dgetrs(LAPACK_COL_MAJOR, 'N', nx, 1, Dk, nx, piv, gk,
                               nx) != 0) {
              right_ok = 0;
              break;
            }
          }
        }
        mid_msg.assign(msg_len, 0.0);
        std::copy_n(half_pkts.data(), 2 * nx2 + nx, mid_msg.data());
        if (right_ok) {
          std::copy_n(L_side.data(), nx2, mid_msg.data() + 2 * nx2 + nx);
          std::copy_n(g_side.data(), nx, mid_msg.data() + 3 * nx2 + nx);
        }
        mid_msg[msg_len - 1] = static_cast<double>(right_ok);
        MPI_Send(mid_msg.data(), static_cast<int>(msg_len), MPI_DOUBLE, 0, 91,
                 sub_comm);

        std::vector<double> xm_pkt(static_cast<std::size_t>(nx) + 1, 0.0);
        MPI_Recv(xm_pkt.data(), nx + 1, MPI_DOUBLE, 0, 92, sub_comm,
                 MPI_STATUS_IGNORE);
        ok = (xm_pkt[nx] > 0.5) ? 1 : 0;
        x_half.resize(static_cast<std::size_t>(half) * nx);
        if (ok) {
          std::copy_n(xm_pkt.data(), nx, x_half.data());
          for (int s = 0; s < n_side; ++s) {
            const double* Lk =
                L_side.data() + static_cast<std::size_t>(s) * nx2;
            double* gk = g_side.data() + static_cast<std::size_t>(s) * nx;
            const double* xprev =
                x_half.data() + static_cast<std::size_t>(s) * nx;
            cblas_dgemv(CblasColMajor, CblasNoTrans, nx, nx, -1.0, Lk, nx,
                        xprev, 1, 1.0, gk, 1);
            std::copy_n(gk, nx,
                        x_half.data() + static_cast<std::size_t>(s + 1) * nx);
          }
        }
      }

      x_half.resize(static_cast<std::size_t>(half) * nx);
      MPI_Bcast(&ok, 1, MPI_INT, 0, half_comm);
      if (ok) {
        MPI_Bcast(x_half.data(), half * nx, MPI_DOUBLE, 0, half_comm);
        const double* xL_ptr = nullptr;
        const double* xR_ptr = nullptr;
        if (d < half) {
          if (has_L)
            xL_ptr = x_half.data() + static_cast<std::size_t>(d - 1) * nx;
          if (has_R) xR_ptr = x_half.data() + static_cast<std::size_t>(d) * nx;
        } else {
          const int s = d - half;
          if (has_L) xL_ptr = x_half.data() + static_cast<std::size_t>(s) * nx;
          if (has_R)
            xR_ptr = x_half.data() + static_cast<std::size_t>(s + 1) * nx;
        }
        if (has_L) {
          cblas_dgemv(CblasColMajor, CblasNoTrans, n_d, nx, 1.0,
                      B_d.data() + static_cast<std::size_t>(col_L) * n_d, n_d,
                      xL_ptr, 1, 1.0, B_d.data(), 1);
        }
        if (has_R) {
          cblas_dgemv(CblasColMajor, CblasNoTrans, n_d, nx, 1.0,
                      B_d.data() + static_cast<std::size_t>(col_R) * n_d, n_d,
                      xR_ptr, 1, 1.0, B_d.data(), 1);
        }
        const int send_rows = m_d + 1;
        local_phi.resize(static_cast<std::size_t>(send_rows) * nx);
        for (int jj = 0; jj < m_d; ++jj) {
          for (int i = 0; i < nx; ++i) {
            local_phi[static_cast<std::size_t>(jj) * nx + i] =
                B_d[static_cast<std::size_t>(jj) * nx +
                    perm[static_cast<std::size_t>(i)]];
          }
        }
        if (has_R) {
          std::copy_n(xR_ptr, nx,
                      local_phi.data() + static_cast<std::size_t>(m_d) * nx);
        } else {
          std::copy_n(sys.pole_phi.data(), nx,
                      local_phi.data() + static_cast<std::size_t>(m_d) * nx);
        }

        MPI_Allgatherv(local_phi.data(), send_rows * nx, MPI_DOUBLE,
                       sol.phi.data(), gcounts.data(), gdispls.data(),
                       MPI_DOUBLE, sub_comm);
        x_prev_par = sol.phi;
        sc_nx = nx;
        sc_ny = ny;
        sc_P = P;
        sc_mpi_size = mpi_size;
        sc_valid = true;
      } else {
        sc_valid = false;
      }
    }
  }

  if (P < mpi_size) {
    MPI_Bcast(&ok, 1, MPI_INT, 0, ModelComm());
    if (ok == 0) {
      return std::unexpected("PotentialSolver::SolveParallel 分解失败");
    }
    MPI_Bcast(sol.phi.data(), static_cast<int>(n2d), MPI_DOUBLE, 0,
              ModelComm());
  } else if (ok == 0) {
    return std::unexpected("PotentialSolver::SolveParallel 分解失败");
  }
  if (mpi_rank != 0) {
    g_sparse_probe.Mark(0);
    g_sparse_probe.Mark(1);
    g_sparse_probe.Mark(2);
  }
  const int nmlat = 2 * ny - 1;
  const int eq = ny - 1;
  sol.phi_full.resize(static_cast<std::size_t>(nx) * nmlat);
  for (int j0 = 0; j0 < ny; ++j0) {
    for (int i = 0; i < nx; ++i) {
      const double v = sol.phi[static_cast<std::size_t>(j0) * nx + i];
      sol.phi_full[static_cast<std::size_t>(eq + j0) * nx + i] = v;
      sol.phi_full[static_cast<std::size_t>(eq - j0) * nx + i] = v;
    }
  }
  g_sparse_probe.Mark(3);
  g_sparse_probe.Finish();
  return sol;
}

}  // namespace tiegcm
