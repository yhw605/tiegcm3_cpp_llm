#include "see.h"

#include <netcdf.h>

namespace tiegcm {
namespace {

struct NcFile {
  int id = -1;
  explicit NcFile(const std::filesystem::path& path) {
    if (nc_open(path.c_str(), NC_NOWRITE, &id) != NC_NOERR) id = -1;
  }
  ~NcFile() {
    if (id >= 0) nc_close(id);
  }
  NcFile(const NcFile&) = delete;
  NcFile& operator=(const NcFile&) = delete;
};

std::expected<void, std::string> ReadVar(int ncid, const char* name,
                                         std::vector<double>* out) {
  int var_id = 0;
  if (nc_inq_varid(ncid, name, &var_id) != NC_NOERR) {
    return std::unexpected(std::string("SEE 文件缺少变量 ") + name);
  }
  if (nc_get_var_double(ncid, var_id, out->data()) != NC_NOERR) {
    return std::unexpected(std::string("无法读取 SEE 变量 ") + name);
  }
  return {};
}

std::expected<void, std::string> ReadVarInt(int ncid, const char* name,
                                            std::vector<std::int32_t>* out) {
  int var_id = 0;
  if (nc_inq_varid(ncid, name, &var_id) != NC_NOERR) {
    return std::unexpected(std::string("SEE 文件缺少变量 ") + name);
  }
  if (nc_get_var_int(ncid, var_id, out->data()) != NC_NOERR) {
    return std::unexpected(std::string("无法读取 SEE 变量 ") + name);
  }
  return {};
}

std::expected<std::size_t, std::string> DimLen(int ncid, const char* name) {
  int dim_id = 0;
  if (nc_inq_dimid(ncid, name, &dim_id) != NC_NOERR) {
    return std::unexpected(std::string("SEE 文件缺少维度 ") + name);
  }
  std::size_t len = 0;
  if (nc_inq_dimlen(ncid, dim_id, &len) != NC_NOERR) {
    return std::unexpected(std::string("无法读取 SEE 维度 ") + name);
  }
  return len;
}

// soldata.F:236-240 的 iyfrac。注意这里是文件里写死的 year%4 规则，
// 不是公历（与 imf.cc 的 ModelYearFraction 同一公式）。
double ModelYearFraction(int year, int day, int ut_sec) {
  const double ut_hr = static_cast<double>(ut_sec) / 3600.0;
  const double length = (year % 4 == 0) ? 366.0 : 365.0;
  return year + (static_cast<double>(day - 1) + ut_hr / 24.0) / length;
}

// util.F real_bsearch。返回 1-based 下标；范围外返回 -1。
int RealBsearch(const std::vector<double>& values, double key) {
  const int last = static_cast<int>(values.size());
  if (last < 1 || key < values.front() || key > values.back()) return -1;
  int nmin = 1;
  int nmax = last;
  while (true) {
    if (nmin > nmax) return nmin - 1;
    const int nmid = (nmin + nmax) / 2;
    const double mid = values[static_cast<std::size_t>(nmid - 1)];
    if (key > mid) {
      nmin = nmid + 1;
    } else if (key < mid) {
      nmax = nmid - 1;
    } else {
      return nmid;
    }
  }
}

}  // namespace

std::expected<SeeTable, std::string> LoadSee(
    const std::filesystem::path& path) {
  NcFile file(path);
  if (file.id < 0) {
    return std::unexpected("无法打开 SEE 文件 " + path.string());
  }
  // 无限维即 nstruct（soldata.F:77）。
  int unlim_id = -1;
  if (nc_inq_unlimdim(file.id, &unlim_id) != NC_NOERR || unlim_id < 0) {
    return std::unexpected("SEE 文件缺少无限维 nstruct");
  }
  std::size_t nstruct = 0;
  if (nc_inq_dimlen(file.id, unlim_id, &nstruct) != NC_NOERR || nstruct < 1) {
    return std::unexpected("SEE 文件的 nstruct 为空");
  }
  auto ndate = DimLen(file.id, "dim1_DATE");
  if (!ndate) return std::unexpected(ndate.error());
  auto nuttime = DimLen(file.id, "dim1_UTTIME");
  if (!nuttime) return std::unexpected(nuttime.error());
  auto nyfrac = DimLen(file.id, "dim1_YFRAC");
  if (!nyfrac) return std::unexpected(nyfrac.error());
  auto nwave1 = DimLen(file.id, "dim1_WAVE1");
  if (!nwave1) return std::unexpected(nwave1.error());
  auto nwave2 = DimLen(file.id, "dim1_WAVE2");
  if (!nwave2) return std::unexpected(nwave2.error());
  auto nwaveflux = DimLen(file.id, "dim1_SP_FLUX");
  if (!nwaveflux) return std::unexpected(nwaveflux.error());
  auto ndateflux = DimLen(file.id, "dim2_SP_FLUX");
  if (!ndateflux) return std::unexpected(ndateflux.error());
  // soldata.F:110-135 的五组一致性检查。
  if (*ndate != *ndateflux) return std::unexpected("SEE 的 ndate != ndateflux");
  if (*nwave1 != *nwave2) return std::unexpected("SEE 的 nwave1 != nwave2");
  if (*nwaveflux != *nwave1)
    return std::unexpected("SEE 的 nwaveflux != nwave");
  if (*nuttime != *ndate) return std::unexpected("SEE 的 nuttime != ndate");
  if (*nyfrac != *ndate) return std::unexpected("SEE 的 nyfrac != ndate");

  SeeTable table;
  table.ndate = static_cast<int>(*ndate);
  table.nwave = static_cast<int>(*nwave1);
  const std::size_t ns = nstruct;
  const std::size_t nd = *ndate;
  const std::size_t nw = *nwave1;
  table.date.assign(nd, 0);
  if (auto err = ReadVarInt(file.id, "DATE", &table.date); !err) {
    return std::unexpected(err.error());
  }
  // YFRAC(ndate,nstruct) 全读，只用第 0 列（istruct=1）。
  // 步幅是 Fortran 的：F77 整块读是线性拷贝（见 21 号文档），文件字节是
  // Fortran 序，元素 (d,s) 在 linear[d + ndate*s]（本段下面 spflux 同）。
  std::vector<double> yfrac_full(nd * ns, 0.0);
  if (auto err = ReadVar(file.id, "YFRAC", &yfrac_full); !err) {
    return std::unexpected(err.error());
  }
  table.yfrac.assign(nd, 0.0);
  for (std::size_t d = 0; d < nd; ++d) table.yfrac[d] = yfrac_full[d];
  // SP_FLUX(nwave,ndate,nstruct) 全读，只用第 0 个结构，紧凑存成 [d * nwave + w]。
  std::vector<double> sp_full(nw * nd * ns, 0.0);
  if (auto err = ReadVar(file.id, "SP_FLUX", &sp_full); !err) {
    return std::unexpected(err.error());
  }
  table.spflux.assign(nw * nd, 0.0);
  for (std::size_t w = 0; w < nw; ++w) {
    for (std::size_t d = 0; d < nd; ++d) {
      table.spflux[d * nw + w] = sp_full[(w + nw * d)];
    }
  }
  return table;
}

std::expected<std::array<double, SeeTable::kBins>, std::string> SampleSee(
    const SeeTable& table, int year, int day, int ut_sec) {
  if (table.nwave != SeeTable::kBins) {
    return std::unexpected("SEE 的 nwave 不是 37（qrj.F lmax），无法装进光谱");
  }
  const double iyfrac = ModelYearFraction(year, day, ut_sec);
  if (table.yfrac.empty() || iyfrac < table.yfrac.front() ||
      iyfrac > table.yfrac.back()) {
    return std::unexpected("SEE 文件里没有所要日期的数据");
  }
  const int index = RealBsearch(table.yfrac, iyfrac);
  if (index < 1) {
    return std::unexpected("SEE 的日期二分查找落空");
  }
  const int ndate = table.ndate;
  const int nwave = table.nwave;
  if (ndate < 2) {
    return std::unexpected("SEE 文件至少需要两个日期才能插值");
  }
  auto col_max = [&](int d) {
    double m = 0.0;
    for (int w = 0; w < nwave; ++w) {
      const double v = table.spflux[static_cast<std::size_t>(d) * nwave + w];
      if (v > m) m = v;
    }
    return m;
  };
  // 两侧为零的谱跳过（soldata.F:264-289）。下标是 1-based，与原文一致。
  // 偏离一处：iyfrac 恰好等于末日期时 Fortran 的 index2 会读出界（未定义），
  // 这里把括号收成 [ndate-1, ndate]。真实文件都远长于一次积分，不会走到这里。
  int index1 = index;
  int bracket2 = index + 1;
  if (bracket2 > ndate) {
    index1 = ndate - 1;
    bracket2 = ndate;
  }
  while (col_max(index1 - 1) == 0.0) {
    --index1;
    if (index1 < 1) return std::unexpected("SEE 内插没有可用的非零光谱");
  }
  int index2 = bracket2;
  while (col_max(index2 - 1) == 0.0) {
    ++index2;
    if (index2 > ndate) return std::unexpected("SEE 内插没有可用的非零光谱");
  }
  // finterpb（util.F:1123）：逐波段线性插值。
  const double x0 = table.yfrac[static_cast<std::size_t>(index1 - 1)];
  const double x1 = table.yfrac[static_cast<std::size_t>(index2 - 1)];
  std::array<double, SeeTable::kBins> out{};
  for (int w = 0; w < nwave; ++w) {
    const double f0 =
        table.spflux[static_cast<std::size_t>(index1 - 1) * nwave + w];
    const double f1 =
        table.spflux[static_cast<std::size_t>(index2 - 1) * nwave + w];
    out[static_cast<std::size_t>(w)] =
        f0 + (f1 - f0) * (iyfrac - x0) / (x1 - x0);
  }
  return out;
}

}  // namespace tiegcm
