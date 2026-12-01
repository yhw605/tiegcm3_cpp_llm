#ifndef TIEGCM_IO_DISPOSE_H_
#define TIEGCM_IO_DISPOSE_H_

#include <expected>
#include <string>

namespace tiegcm {

// HPSS archival script from dispose.F (init_dispose/add_dispose): when hpss_path
// is non-empty, rank 0 creates dispose_<pid8>.hsi (#!/bin/csh + executable bit),
// and after each history volume is written appends a line
// `hsi put [-P] <disk> : <hpss>/<disk>` followed by
// `hsi annotate -A "<annotation>" <hpss_file>` (dispose.F:146-195).
// -P is added iff hpss_path != "/home/<logname>" (omitted when there is no
// subdirectory, dispose.F:153).
// Deduplication matches isput_in_script: a line containing both 'hsi put' and
// the filename counts as already recorded.
class DisposeScript {
 public:
  // pid comes from ::getpid(), zero-padded to 8 digits (matches Fortran i8.8).
  // logname is only used to decide -P (default "" always adds -P; omitted per
  // the rule only when logname is provided).
  [[nodiscard]] static std::expected<DisposeScript, std::string> Open(
      int pid, const std::string& hpss_path, const std::string& logname = "");
  // Called once after each primary/secondary volume is flushed to disk;
  // annotation is the contents string built by nc_fileinfo. Idempotent
  // (repeated calls for the same file record it only once).
  [[nodiscard]] std::expected<void, std::string> Add(
      const std::string& diskfile, const std::string& annotation);
  [[nodiscard]] const std::string& path() const { return path_; }

 private:
  std::string path_;
  std::string hpss_path_;
  std::string opt_;
};

}  // namespace tiegcm

#endif  // TIEGCM_IO_DISPOSE_H_
