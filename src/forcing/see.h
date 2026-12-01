#ifndef TIEGCM_FORCING_SEE_H_
#define TIEGCM_FORCING_SEE_H_

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

// rd_soldata / get_soldata from soldata.F. When `see_ncfile` is non-empty,
// solar flux at each step skips EUVAC (ssflux) and time-interpolates this
// table instead (the `else` branch of `init_sflux` in qrj.F). Note that the
// Fortran SEE branch does **not** multiply by the Sun-Earth distance factor
// `sfeps`, which must be preserved verbatim when assembling the spectrum.
struct SeeTable {
  static constexpr int kBins = 37;
  int ndate = 0;
  int nwave = 0;
  // DATE (integer yyyydoy.frac), used only for error reporting, not interpolation.
  std::vector<std::int32_t> date;
  // YFRAC(:,1) (istruct=1 in soldata.F, i.e., column 0). Only column 0 is used;
  // other structures are read and ignored — matching Fortran reading all and
  // using only istruct=1.
  std::vector<double> yfrac;
  // SP_FLUX(:, :, 1), stored as [d * nwave + w] (Fortran stride; see see.cc).
  std::vector<double> spflux;
};

[[nodiscard]] std::expected<SeeTable, std::string> LoadSee(
    const std::filesystem::path& path);

// get_soldata from soldata.F: rejects out-of-range iyfrac, failed bsearch,
// and all-zero spectra on either side (matching Fortran shutdown). Skipping
// zero spectra uses exact == 0.0 comparison, not a tolerance.
// Rejects nwave != 37 (lmax=37 in qrj.F; init_sflux calls shutdown).
[[nodiscard]] std::expected<std::array<double, SeeTable::kBins>, std::string>
SampleSee(const SeeTable& table, int year, int day, int ut_sec);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_SEE_H_
