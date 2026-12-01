#include "dynamo.h"

#include <mpi.h>

#include <cstddef>
#include <utility>
#include <vector>

#include "current_density.h"
#include "local_comm.h"
#include "phase_timing.h"

namespace tiegcm {

// Phase timing for RunPdynamo (TIEGCM_PHASE_TIMING=1). The `sparse` bucket is
// a single full-domain 7760x7760 direct solve, duplicated on every rank;
// `pthreed` is distributed across magnetic latitude.
PhaseProbe g_solve_probe("solve", {"integrals", "rhs", "assemble", "system",
                                   "sparse", "blend", "pthreed"});

namespace {

// Assemble output with the periodic column (nmlon0=nmlon+1). The solver wraps
// periodically over nmlon and drops the last column. The north-pole Dirichlet
// condition takes the north-pole row of phihm (excluding the periodic point).
std::expected<PotentialSystem, std::string> SystemFromCoefficients(
    const DynamoCoeffOutput& coef, const std::vector<double>& phihm) {
  const int nmlon0 = coef.nmlon0;
  const int nmlat0 = coef.nmlat0;
  const int nmlat = coef.nmlat;
  const int nmlon = nmlon0 - 1;
  if (nmlon <= 1 || nmlat0 <= 1 || nmlat != 2 * nmlat0 - 1 ||
      coef.nmlonp1 != nmlon0) {
    return std::unexpected("SystemFromCoefficients: 系数网格尺寸非法");
  }
  const std::size_t nhem = static_cast<std::size_t>(nmlon0) * nmlat0;
  if (coef.cofum.size() != nhem * 9 || coef.c0rhs.size() != nhem ||
      phihm.size() != static_cast<std::size_t>(nmlon0) * nmlat) {
    return std::unexpected("SystemFromCoefficients: cofum/rhs/phihm 尺寸不符");
  }

  PotentialSystem sys;
  sys.nmlon = nmlon;
  sys.nmlat0 = nmlat0;
  sys.cofum.resize(static_cast<std::size_t>(nmlon) * nmlat0 * 9);
  sys.rhs.resize(static_cast<std::size_t>(nmlon) * nmlat0);
  sys.pole_phi.resize(nmlon);
  for (int j = 0; j < nmlat0; ++j) {
    for (int i = 0; i < nmlon; ++i) {
      for (int slot = 0; slot < 9; ++slot) {
        sys.cofum[(static_cast<std::size_t>(j) * nmlon + i) * 9 + slot] =
            coef.cofum[(static_cast<std::size_t>(j) * nmlon0 + i) * 9 + slot];
      }
      sys.rhs[static_cast<std::size_t>(j) * nmlon + i] =
          coef.c0rhs[static_cast<std::size_t>(j) * nmlon0 + i];
    }
  }
  const std::size_t pole_row = static_cast<std::size_t>(nmlat - 1) * nmlon0;
  for (int i = 0; i < nmlon; ++i) sys.pole_phi[i] = phihm[pole_row + i];
  return sys;
}

// phi_full lacks the periodic column. Append column nmlon+1 = column 1 for
// highlat_poten / pthreed.
std::vector<double> ExpandPhiFull(const std::vector<double>& phi_full,
                                  int nmlat, int nmlon) {
  const int nmlonp1 = nmlon + 1;
  std::vector<double> rim(static_cast<std::size_t>(nmlonp1) * nmlat);
  for (int j = 0; j < nmlat; ++j) {
    for (int i = 0; i < nmlon; ++i) {
      rim[static_cast<std::size_t>(j) * nmlonp1 + i] =
          phi_full[static_cast<std::size_t>(j) * nmlon + i];
    }
    rim[static_cast<std::size_t>(j) * nmlonp1 + nmlon] =
        rim[static_cast<std::size_t>(j) * nmlonp1];
  }
  return rim;
}

}  // namespace

std::expected<std::vector<double>, std::string> BlendHighLatPotential(
    const int nmlat, const int nmlon, const std::vector<double>& rim,
    const std::vector<double>& pfrac, const std::vector<double>& phihm) {
  if (nmlat < 3 || nmlat % 2 == 0 || nmlon < 2) {
    return std::unexpected("BlendHighLatPotential: nmlat 须为 >=3 的奇数");
  }
  const int nmlath = (nmlat + 1) / 2;
  const int nmlonp1 = nmlon + 1;
  const std::size_t n2 = static_cast<std::size_t>(nmlonp1) * nmlat;
  const std::size_t np = static_cast<std::size_t>(nmlonp1) * nmlath;
  if (rim.size() != n2 || phihm.size() != n2 || pfrac.size() != np) {
    return std::unexpected("BlendHighLatPotential: rim/phihm/pfrac 尺寸不符");
  }

  auto at = [&](const std::vector<double>& v, int i, int j) -> double {
    return v[static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)];
  };

  std::vector<double> phim2d(n2, 0.0);
  for (int j = 1; j <= nmlat; ++j) {
    for (int i = 1; i <= nmlonp1; ++i) {
      const std::size_t idx =
          static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
      if (j > nmlath) {
        phim2d[idx] = at(rim, i, j);
        continue;
      }
      const int jn = nmlat - j + 1;
      const int js = nmlath - j + 1;
      const double pf =
          pfrac[static_cast<std::size_t>(js - 1) * nmlonp1 + (i - 1)];
      phim2d[idx] =
          at(rim, i, j) + (1.0 - pf) * (at(phihm, i, j) - at(phihm, i, jn));
    }
  }
  return phim2d;
}

// Reassemble 3D fields from magnetic-latitude windows into the full domain. A
// band is a contiguous slice of global rows; the equatorial row outside the
// band is appended at the end, and its owner already has it in its own band so
// it is not sent twice.
std::vector<double> FullWindow3d(const MagWindow& window, int nmlonp1,
                                 int nmlat, int nmlev,
                                 const std::vector<double>& local) {
  const std::size_t row =
      static_cast<std::size_t>(nmlonp1) * static_cast<std::size_t>(nmlev);
  const std::size_t n3 = row * static_cast<std::size_t>(nmlat);
  if (local.size() == n3) {
    return local;
  }
  std::vector<double> full(n3, 0.0);
  int size = 1;
  int rank = 0;
  LocalComm(&size, &rank);
  std::vector<int> counts(static_cast<std::size_t>(size), 0);
  std::vector<int> displs(static_cast<std::size_t>(size), 0);
  for (int r = 0; r < size; ++r) {
    const DynamoMagBand band = DynamoMagBandFor(size, r, nmlat);
    const int rows =
        band.j_last >= band.j_first ? band.j_last - band.j_first + 1 : 0;
    counts[static_cast<std::size_t>(r)] = static_cast<int>(rows * row);
    displs[static_cast<std::size_t>(r)] =
        static_cast<int>(static_cast<std::size_t>(band.j_first - 1) * row);
  }
  const int mine = counts[static_cast<std::size_t>(rank)];
  const double empty = 0.0;
  const double* send = local.empty() ? &empty : local.data();
  MPI_Allgatherv(send, mine, MPI_DOUBLE, full.data(), counts.data(),
                 displs.data(), MPI_DOUBLE, ModelComm());
  (void)window;
  return full;
}

std::expected<void, std::string> RunPdynamoInto(
    const MagneticGrid& grid, const PdynamoInput& in,
    const bool magnetic_electric, PdynamoOutput* out,
    const bool allow_shared_phim3d) {
  if (out == nullptr) {
    return std::unexpected("RunPdynamoInto: out 为空");
  }
  const int nmlat = in.integrals.nmlat;
  const int nmlon = in.integrals.nmlon;
  if (grid.nmlat != nmlat || grid.nmlon != nmlon) {
    return std::unexpected("RunPdynamo: 磁网格与积分输入的 nmlat/nmlon 不一致");
  }
  if (static_cast<int>(in.dt0dts.size()) != nmlat) {
    return std::unexpected("RunPdynamo: dt0dts 尺寸应为 nmlat");
  }
  if (grid.table2.size() != 91) {
    return std::unexpected("RunPdynamo: grid.table2 应有 91 项");
  }
  const std::size_t n2 = static_cast<std::size_t>(nmlon + 1) * nmlat;
  if (in.phihm.size() != n2) {
    return std::unexpected("RunPdynamo: phihm 尺寸应为 (nmlon+1)*nmlat");
  }

  g_solve_probe.Restart();
  static thread_local DynamoIntegralFields before_fold;
  auto fields = DynamoFieldlineIntegrals(in.integrals, &before_fold);
  g_solve_probe.Mark(0);
  if (!fields) return std::unexpected(fields.error());
  auto nsrhs = MageNeutralCurrent(before_fold.rim1, before_fold.rim2, nmlon,
                                  nmlat, in.integrals.r0, 1.0e3);
  if (!nsrhs) return std::unexpected(nsrhs.error());
  out->zigm1 = std::move(before_fold.zigm1);
  out->zigm2 = std::move(before_fold.zigm2);

  static thread_local DynamoRhsInput rhs_in;
  rhs_in.nmlat = nmlat;
  rhs_in.nmlon = nmlon;
  rhs_in.r0 = in.integrals.r0;
  rhs_in.rim1 = std::move(fields->rim1);
  rhs_in.rim2 = std::move(fields->rim2);
  rhs_in.feq_jpm1 = std::move(fields->feq_jpm1);
  rhs_in.fpole_jpm2 = std::move(fields->fpole_jpm2);
  rhs_in.rcos0s = in.integrals.rcos0s;
  rhs_in.dt1dts = in.integrals.dt1dts;
  auto rhs_nhem = DynamoRhs(rhs_in);
  g_solve_probe.Mark(1);
  if (!rhs_nhem) return std::unexpected(rhs_nhem.error());

  static thread_local DynamoCoeffInput coef_in;
  coef_in.zigm11_glb = std::move(fields->zigm11);
  coef_in.zigm22_glb = std::move(fields->zigm22);
  coef_in.zigmc_glb = std::move(fields->zigmc);
  coef_in.zigm2_glb = std::move(fields->zigm2);
  coef_in.rhs_glb = RhsNhemToGlb(*rhs_nhem, nmlat, nmlon);
  coef_in.phihm = in.phihm;
  auto coef = AssembleDynamoCoefficients(grid, coef_in, in.sunlon_rad, in.oval);
  g_solve_probe.Mark(2);
  if (!coef) return std::unexpected(coef.error());

  auto system = SystemFromCoefficients(*coef, in.phihm);
  g_solve_probe.Mark(3);
  if (!system) return std::unexpected(system.error());
  int mpi_size = 1, mpi_rank = 0;
  LocalComm(&mpi_size, &mpi_rank);
  (void)mpi_rank;
  if (mpi_size <= 1) {
    auto sol = PotentialSolver::Solve(*system);
    if (!sol) {
      g_solve_probe.Mark(4);
      return std::unexpected(sol.error());
    }
    out->potential = std::move(*sol);
  } else {
    auto sol = PotentialSolver::SolveParallel(*system);
    if (!sol) {
      g_solve_probe.Mark(4);
      return std::unexpected(sol.error());
    }
    out->potential = std::move(*sol);
  }
  g_solve_probe.Mark(4);

  const std::vector<double> rim =
      ExpandPhiFull(out->potential.phi_full, nmlat, nmlon);
  auto phim2d = BlendHighLatPotential(nmlat, nmlon, rim, coef->pfrac, in.phihm);
  g_solve_probe.Mark(5);
  if (!phim2d) return std::unexpected(phim2d.error());

  static thread_local PthreedInput pth;
  pth.nmlat = nmlat;
  pth.nmlon = nmlon;
  pth.nmlev = in.integrals.nmlev;
  pth.re = in.integrals.re;
  pth.r0 = in.integrals.r0 * 1.0e5;
  pth.phim2d = std::move(*phim2d);
  const std::vector<double>& zsrc =
      in.zpotm3d.empty() ? in.integrals.zpot_mag : in.zpotm3d;
  pth.zpotm3d.assign(zsrc.begin(), zsrc.end());
  pth.zpot_window = in.integrals.mag_window;
  pth.ylatm.assign(in.integrals.ylatm.begin(), in.integrals.ylatm.end());
  pth.dt0dts.assign(in.dt0dts.begin(), in.dt0dts.end());
  pth.dt1dts.assign(in.integrals.dt1dts.begin(), in.integrals.dt1dts.end());
  pth.rcos0s.assign(in.integrals.rcos0s.begin(), in.integrals.rcos0s.end());
  pth.table2 = grid.table2;
  const bool keep_electric = magnetic_electric || in.current_kq;
  auto pth_ok = DynamoPthreedDistributedInto(pth, keep_electric, &out->pthreed,
                                             allow_shared_phim3d);
  g_solve_probe.Mark(6);
  g_solve_probe.Finish();
  if (!pth_ok) return std::unexpected(pth_ok.error());

  out->coeffs = std::move(*coef);
  out->phim2d = std::move(pth.phim2d);
  if (magnetic_electric || in.current_kq) {
    out->zmag = FullWindow3d(in.integrals.mag_window, nmlon + 1, nmlat,
                             in.integrals.nmlev, in.integrals.zpot_mag);
  } else {
    out->zmag.clear();
  }
  out->nsrhs = std::move(*nsrhs);
  if (in.current_kq) {
    const int nmlonp1 = nmlon + 1;
    const int nmlev = in.integrals.nmlev;
    ConductanceCurrentInput conductance;
    conductance.nmlat = nmlat;
    conductance.nmlon = nmlon;
    conductance.r0 = in.integrals.r0;
    conductance.length_to_m = 1.0e3;
    conductance.zigm11 = std::move(before_fold.zigm11);
    conductance.zigm22 = std::move(before_fold.zigm22);
    conductance.zigmc = std::move(before_fold.zigmc);
    conductance.zigm2 = std::move(before_fold.zigm2);
    conductance.rim1 = std::move(before_fold.rim1);
    conductance.rim2 = std::move(before_fold.rim2);
    conductance.phim = out->phim2d;
    conductance.ylatm = in.integrals.ylatm;
    conductance.dt0dts = in.dt0dts;
    conductance.rcos0s = in.integrals.rcos0s;
    auto upward = ConductanceCurrentFromPotential(conductance);
    if (!upward) return std::unexpected(upward.error());
    const MagWindow& window = in.integrals.mag_window;
    ShellCurrentInput shell;
    shell.nmlat = nmlat;
    shell.nmlon = nmlon;
    shell.nmlev = nmlev;
    shell.r0 = in.integrals.r0;
    shell.re = in.integrals.re;
    shell.h0 = 90.0;
    shell.length_to_m = 1.0e3;
    shell.current_pg = in.integrals.current_pg;
    shell.jqr = upward->jqr;
    shell.ped =
        FullWindow3d(window, nmlonp1, nmlat, nmlev, in.integrals.ped_mag);
    shell.hall =
        FullWindow3d(window, nmlonp1, nmlat, nmlev, in.integrals.hal_mag);
    shell.adotv1 =
        FullWindow3d(window, nmlonp1, nmlat, nmlev, in.integrals.adotv1_mag);
    shell.adotv2 =
        FullWindow3d(window, nmlonp1, nmlat, nmlev, in.integrals.adotv2_mag);
    shell.je1pg =
        FullWindow3d(window, nmlonp1, nmlat, nmlev, in.integrals.je1pg_mag);
    shell.zpot = FullWindow3d(window, nmlonp1, nmlat, nmlev, pth.zpotm3d);
    shell.ed1 = out->pthreed.ed13d;
    shell.ed2 = out->pthreed.ed23d;
    shell.adota1 = in.integrals.adota1_mag;
    shell.a1dta2 = in.integrals.a1dta2_mag;
    shell.be3 = in.integrals.be3_mag;
    shell.sini = in.integrals.sini_mag;
    shell.ylatm = in.integrals.ylatm;
    auto shell_current = ShellCurrentDensity(shell);
    if (!shell_current) return std::unexpected(shell_current.error());
    out->jqr = std::move(upward->jqr);
    out->je1 = std::move(shell_current->je1);
    out->je2 = std::move(shell_current->je2);
    out->kqphi = std::move(shell_current->kqphi);
    out->kqlam = std::move(shell_current->kqlam);
  }
  return {};
}

std::expected<PdynamoOutput, std::string> RunPdynamo(const MagneticGrid& grid,
                                                     const PdynamoInput& in,
                                                     bool magnetic_electric) {
  PdynamoOutput out;
  if (auto ok = RunPdynamoInto(grid, in, magnetic_electric, &out); !ok) {
    return std::unexpected(ok.error());
  }
  return out;
}

}  // namespace tiegcm
