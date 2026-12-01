#ifndef TIEGCM_IO_DISPOSE_H_
#define TIEGCM_IO_DISPOSE_H_

#include <expected>
#include <string>

namespace tiegcm {

// dispose.F 的 HPSS 归档脚本（init_dispose/add_dispose）：hpss_path 非空时
// 0 号秩建 dispose_<pid8>.hsi（#!/bin/csh + 可执行位），每写完一卷历史追加
// 一行 `hsi put [-P] <disk> : <hpss>/<disk>` 与下一行的
// `hsi annotate -A "<annotation>" <hpss_file>`（dispose.F:146-195）。
// -P 当且仅当 hpss_path != "/home/<logname>"（无子目录时不加，dispose.F:153）。
// 去重规则同 isput_in_script：含 'hsi put' 且含该文件名即视为已记。
class DisposeScript {
 public:
  // pid 用 ::getpid()，8 位零填充（Fortran i8.8 同格式）。logname 只用于 -P
  // 判定（缺省 "" 即总加 -P；有 logname 才按规则省）。
  [[nodiscard]] static std::expected<DisposeScript, std::string> Open(
      int pid, const std::string& hpss_path, const std::string& logname = "");
  // primary/secondary 每卷落盘后调一次；annotation 是 nc_fileinfo 拼好的
  // contents 串。幂等（同文件重复调只记一次）。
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
