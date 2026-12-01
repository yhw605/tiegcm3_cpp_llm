#ifndef TIEGCM_ELECTRODYNAMICS_IGRF_H_
#define TIEGCM_ELECTRODYNAMICS_IGRF_H_

#include <array>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace tiegcm {

// ncoef in apex.F90: 13^2+2*13+1 = 196 for nmax=13. gb/gv each have this
// length; index 0 corresponds to Fortran gb(1) (placeholder, always 0).
inline constexpr int kApexMaxDegree = 13;
inline constexpr int kApexCoefSize =
    kApexMaxDegree * kApexMaxDegree + 2 * kApexMaxDegree + 1;

// Spherical harmonic coefficient table for one IGRF generation, loaded from
// IAGA V-MOD's official text file (igrfNNcoeffs.txt). Stores only raw
// Schmidt quasi-normalized coefficients: main field in nT, secular variation
// in nT/yr, without apex scaling.
class IgrfTable {
 public:
  // Read official coefficient file. Returns reason on failure (cannot open,
  // unrecognized header, or row/column mismatch).
  [[nodiscard]] static std::expected<IgrfTable, std::string> Load(
      const std::filesystem::path& file);

  [[nodiscard]] int nmax() const { return nmax_; }
  [[nodiscard]] std::span<const double> epochs() const { return epochs_; }
  [[nodiscard]] bool has_secular_variation() const { return has_sv_; }
  // Generation name inferred from the last epoch, for logging only (2025.0 -> "IGRF-14").
  [[nodiscard]] const std::string& generation() const { return generation_; }
  [[nodiscard]] double first_epoch() const { return epochs_.front(); }
  [[nodiscard]] double last_epoch() const { return epochs_.back(); }

  // Coefficient (nT) for epoch index e, degree n, order m. Caller must ensure
  // e < epochs().size(), 1 <= n <= nmax(), 0 <= m <= n for g, 1 <= m <= n for h.
  [[nodiscard]] double g(std::size_t e, int n, int m) const {
    return g_[e * stride_ + n * n + m];
  }
  [[nodiscard]] double h(std::size_t e, int n, int m) const {
    return h_[e * stride_ + n * n + m];
  }
  // Secular variation after the last epoch (nT/yr); all zeros if absent.
  [[nodiscard]] double sv_g(int n, int m) const { return sv_g_[n * n + m]; }
  [[nodiscard]] double sv_h(int n, int m) const { return sv_h_[n * n + m]; }

  // Highest degree actually populated for this epoch. Pre-1995 IGRF only goes
  // up to degree 10 and SV up to degree 8; inferred from non-zero coefficients
  // rather than hardcoding years.
  [[nodiscard]] int epoch_nmax(std::size_t e) const { return epoch_nmax_[e]; }
  [[nodiscard]] int sv_nmax() const { return sv_nmax_; }

 private:
  int nmax_ = 0;
  std::size_t stride_ = 0;
  std::vector<double> epochs_;
  std::vector<int> epoch_nmax_;
  std::vector<double> g_, h_, sv_g_, sv_h_;
  int sv_nmax_ = 0;
  bool has_sv_ = false;
  std::string generation_;
};

// gb/gv produced by cofrm in apex.F90 (already multiplied by apex field-coefficient normalization factors).
struct ApexFieldCoefficients {
  std::array<double, kApexCoefSize> gb{};
  std::array<double, kApexCoefSize> gv{};
  int nmax = 0;       // Highest populated degree; higher-degree terms are 0
  std::string note;   // Notice such as extrapolation; empty if normal
};

// Decimal year date -> gb/gv, corresponding to apex.F90::cofrm:
//   first_epoch <= date <= last_epoch  linear interpolation between adjacent epochs;
//   date > last_epoch                  linear extrapolation using secular variation
//                                      (Fortran warns and continues here, rejecting
//                                      only dates earlier than first_epoch where no
//                                      constraints exist for extrapolation).
// Returns an error if date is earlier than first_epoch.
[[nodiscard]] std::expected<ApexFieldCoefficients, std::string> ApexCoefficients(
    const IgrfTable& table, double date);

// Absolute path to the official coefficient file pinned in the repo (baked in
// at build time: cpp/data/igrf/igrf14coeffs.txt). Default generation when
// magnetic.igrf_coeffs is unset.
[[nodiscard]] const std::filesystem::path& DefaultIgrfCoeffsPath();

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_IGRF_H_
