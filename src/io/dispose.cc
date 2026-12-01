#include "dispose.h"

#include <sys/stat.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace tiegcm {
namespace {

std::string ScriptName(int pid) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "dispose_%08d.hsi", pid);
  return buf;
}

bool HasPutLine(const std::string& path, const std::string& diskfile) {
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    if (line.find("hsi put") != std::string::npos &&
        line.find(diskfile) != std::string::npos) {
      return true;
    }
  }
  return false;
}

}  // namespace

std::expected<DisposeScript, std::string> DisposeScript::Open(
    int pid, const std::string& hpss_path, const std::string& logname) {
  DisposeScript script;
  script.path_ = ScriptName(pid);
  script.hpss_path_ = hpss_path;
  // dispose.F:146-158: omit -P when hpss_path == '/home/<logname>' (no subdir).
  const std::string bare = logname.empty() ? "" : "/home/" + logname;
  script.opt_ = (!bare.empty() && hpss_path == bare) ? "" : "-P ";
  std::ofstream out(script.path_, std::ios::trunc);
  if (!out) {
    return std::unexpected("无法创建 dispose 脚本 " + script.path_);
  }
  out << "#!/bin/csh\n";
  out.close();
  if (::chmod(script.path_.c_str(), 0755) != 0) {
    return std::unexpected("无法 chmod dispose 脚本 " + script.path_);
  }
  return script;
}

std::expected<void, std::string> DisposeScript::Add(
    const std::string& diskfile, const std::string& annotation) {
  if (HasPutLine(path_, diskfile)) {
    return {};
  }
  // hpss_file = hpss_path/diskfile (basename only; Fortran passes just the filename).
  const std::string base = std::filesystem::path(diskfile).filename().string();
  const std::string hpss_file = hpss_path_ + "/" + base;
  std::ostringstream put;
  put << "hsi put " << opt_ << diskfile << " : " << hpss_file << "\n";
  put << "hsi annotate -A \"" << annotation << "\" " << hpss_file << "\n";
  std::ofstream out(path_, std::ios::app);
  if (!out) {
    return std::unexpected("无法追加 dispose 脚本 " + path_);
  }
  out << "\n" << put.str();
  return {};
}

}  // namespace tiegcm
