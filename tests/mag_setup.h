// Shared one-time magdyn setup for tests, corresponding to Fortran tgcm.F:91
// apxparm + tgcm.F:125 magdyn. AdvanceDynamics now requires it (lamdas is wired
// up and refuses to run when DynamicsStepConfig::magnetic is null), so every
// test running a full dynamics step must set up an instance first. apxparm
// takes ~0.9 s on the 72x144 magnetic grid.
#ifndef TIEGCM_TESTS_MAG_SETUP_H_
#define TIEGCM_TESTS_MAG_SETUP_H_

#include <expected>
#include <string>

#include "apex.h"
#include "grid.h"
#include "mag_geometry.h"
#include "mag_grid.h"
#include "magfield.h"

namespace tiegcm::testing {

// magdyn derived magnetic field for the one-day case. `date` is year +
// fractional year, matching Fortran's start_year+start_day/366 (starts at day
// 81 of 2002). dynamo=0: degraded E=0 config skips dynamo, while the derived
// quantities used by lamdas are independent of the consdyn switch.
inline std::expected<tiegcm::MagFieldDerived, std::string> OneDayMagField(
    const tiegcm::Grid& grid, const double date = 2002.0 + 81.0 / 366.0) {
  tiegcm::ApexFortranBackend apex;
  const tiegcm::MagneticGrid mgrid = tiegcm::MagneticGrid::FromGrid(grid);
  auto geom =
      tiegcm::SetupMagneticGeometry(date, grid, mgrid, apex, /*dynamo=*/0);
  if (!geom) {
    return std::unexpected(geom.error());
  }
  return tiegcm::DeriveMagField(*geom);
}

// Same as above, cached per process: under np=16 every rank must run it once, so
// sharing one instance across tests in a binary avoids slowing the suite. The
// cache is built on the first call and subsequent grid/date arguments are
// ignored -- callers guarantee all tests use the same one-day case setup.
inline const std::expected<tiegcm::MagFieldDerived, std::string>&
CachedMagField(const tiegcm::Grid& grid, const double date) {
  static const std::expected<tiegcm::MagFieldDerived, std::string> cached =
      OneDayMagField(grid, date);
  return cached;
}

}  // namespace tiegcm::testing

#endif  // TIEGCM_TESTS_MAG_SETUP_H_
