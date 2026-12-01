#ifndef TIEGCM_FORCING_NUDGE_H_
#define TIEGCM_FORCING_NUDGE_H_

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

#include "input.h"

namespace tiegcm {

// Model coordinates on this process's subdomain. glon0/glat/zpmid/zpint are
// 1-indexed (index 0 unused). glon0 is the full global longitude array with 2
// halo points per side from advance.F, not just this task's slice.
struct NudgeAxes {
  int lon0 = 1;
  int lon1 = 1;
  int lat0 = 1;
  int lat1 = 1;
  int nlevp1 = 1;
  std::vector<double> glon0;
  std::vector<double> glat;
  std::vector<double> zpmid;
  std::vector<double> zpint;
};

// After Prepare, points inside the time window and horizontal overlap have
// applied=true and value = wt*external + (1-wt)*model. Outside the window,
// value returns the original model value with applied=false.
struct NudgeSample {
  bool applied = false;
  double value = 0;
};

// Reads nudge_ncfile, interpolates external fields onto the model grid, and
// blends them back with advance.F weights. Each process reads its own files;
// not constructed by default, so single-step paths never enter here.
class NudgeSession {
 public:
  NudgeSession(const NudgeSession&) = delete;
  NudgeSession& operator=(const NudgeSession&) = delete;
  NudgeSession(NudgeSession&& other) noexcept;
  NudgeSession& operator=(NudgeSession&& other) noexcept;
  ~NudgeSession();

  [[nodiscard]] static std::expected<NudgeSession, std::string> Open(
      const NudgeSpec& spec, const NudgeAxes& axes);

  // Re-entering with the same modelsec does not advance the time cursor twice.
  [[nodiscard]] std::expected<void, std::string> Prepare(std::int64_t modelsec);

  [[nodiscard]] NudgeSample Lower(std::string_view name, int i, int j,
                                  double model) const;
  [[nodiscard]] NudgeSample Volume(std::string_view name, int k, int i, int j,
                                   double model) const;

  [[nodiscard]] const std::vector<NudgeFieldSpec>& Fields() const {
    return spec_.fields;
  }
  [[nodiscard]] int MaxLevel() const { return maxlev_; }

 private:
  NudgeSession() = default;
  void Close() noexcept;

  struct FileSpan {
    std::filesystem::path path;
    int nt = 0;
    int t0 = 1;
    int t1 = 0;
  };

  [[nodiscard]] std::expected<void, std::string> ReadMetadata();
  [[nodiscard]] std::expected<void, std::string> SetupGrid();
  [[nodiscard]] std::expected<void, std::string> OpenFile(int file_index);
  [[nodiscard]] std::expected<void, std::string> ReadSlot(int itime, int slot);
  [[nodiscard]] std::expected<void, std::string> Update(std::int64_t modelsec);
  [[nodiscard]] bool Overlap(int i) const;
  [[nodiscard]] int FieldIndex(std::string_view name) const;

  NudgeSpec spec_;
  NudgeAxes axes_;
  std::vector<FileSpan> files_;
  std::vector<int> time_;
  std::vector<double> lon_;
  std::vector<double> lat_;
  std::vector<double> lev_;
  std::vector<double> ilev_;
  std::vector<char> midpoint_;
  std::vector<int> varid_;
  std::vector<double> hori_;
  std::vector<double> vert_;
  std::vector<double> lbc_;
  std::vector<double> volume_;
  int nlon_ = 0;
  int nlat_ = 0;
  int nlev_ = 0;
  int nilev_ = 0;
  int maxlev_ = 0;
  int latbeg_ = 1;
  int latend_ = 0;
  int lonbeg_ = 999;
  int lonend_ = 999;
  int offbeg_ = 999;
  int offend_ = 999;
  int lonbeg1_ = 999;
  int lonend1_ = 999;
  bool wrap_ = false;
  bool overlap_ = false;
  int ifile_ = 0;
  int itime_ = 1;
  int ncid_ = -1;
  bool prepared_ = false;
  bool active_ = false;
  std::int64_t prepared_sec_ = 0;
  double fac1_ = 1;
  double fac2_ = 0;
};

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_NUDGE_H_
