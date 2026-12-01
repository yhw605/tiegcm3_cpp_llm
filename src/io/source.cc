#include "source.h"

#include <netcdf.h>

#include <array>
#include <iterator>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace tiegcm {
namespace {

class NetcdfFile {
 public:
  explicit NetcdfFile(const std::filesystem::path& path) {
    if (nc_open(path.c_str(), NC_NOWRITE, &ncid_) != NC_NOERR) {
      error_ = "无法打开 " + path.string();
      ncid_ = -1;
    }
  }
  ~NetcdfFile() {
    if (ncid_ >= 0) {
      nc_close(ncid_);
    }
  }

  NetcdfFile(const NetcdfFile&) = delete;
  NetcdfFile& operator=(const NetcdfFile&) = delete;

  [[nodiscard]] bool Ok() const { return ncid_ >= 0; }
  [[nodiscard]] const std::string& Error() const { return error_; }
  [[nodiscard]] int Id() const { return ncid_; }

 private:
  int ncid_ = -1;
  std::string error_;
};

struct NamedField {
  const char* name;
  Field<4>* field;
  // 非空表示这个变量受该开关门控：开关为假时 Fortran 不读文件、整块置 0
  // （nchist.F:1053-1069）。
  bool PhysicsSpec::* gated_by = nullptr;
};

void CollectFields(State* state, std::vector<NamedField>* fields) {
  const NamedField table[] = {
      {"TN", &state->tn},
      {"UN", &state->un},
      {"VN", &state->vn},
      {"O2", &state->o2},
      {"O1", &state->o1},
      {"HE", &state->he},
      {"OP", &state->op},
      {"N2D", &state->n2d},
      {"N4S", &state->n4s},
      {"NO", &state->no},
      {"AR", &state->ar},
      {"TI", &state->ti},
      {"TE", &state->te},
      {"NE", &state->ne},
      {"OMEGA", &state->omega},
      {"O2P", &state->o2p},
      {"Z", &state->z},
      {"POTEN", &state->poten, &PhysicsSpec::dynamo},
      {"TN_NM", &state->tn_nm},
      {"UN_NM", &state->un_nm},
      {"VN_NM", &state->vn_nm},
      {"O2_NM", &state->o2_nm},
      {"O1_NM", &state->o1_nm},
      {"HE_NM", &state->he_nm},
      {"OP_NM", &state->op_nm},
      {"N2D_NM", &state->n2d_nm},
      {"N4S_NM", &state->n4s_nm},
      {"NO_NM", &state->no_nm},
      {"AR_NM", &state->ar_nm},
      {"MBAR", &state->mbar},
      {"BARM", &state->barm},
      {"XNMBAR", &state->xnmbar},
      {"XNMBARI", &state->xnmbari},
      {"SCHT", &state->scht},
      {"SCHTI", &state->schti},
      {"VC", &state->vc},
  };
  fields->assign(std::begin(table), std::end(table));
}

std::expected<std::size_t, std::string> FindTime(int ncid, ModelTime wanted) {
  int var_id = 0;
  if (nc_inq_varid(ncid, "mtime", &var_id) != NC_NOERR) {
    return std::unexpected("源历史缺少 mtime");
  }
  int dim_ids[2] = {};
  if (nc_inq_vardimid(ncid, var_id, dim_ids) != NC_NOERR) {
    return std::unexpected("无法读取 mtime 的维度");
  }
  size_t lengths[2] = {};
  char names[2][NC_MAX_NAME + 1] = {};
  for (int axis = 0; axis < 2; ++axis) {
    nc_inq_dimlen(ncid, dim_ids[axis], &lengths[axis]);
    nc_inq_dimname(ncid, dim_ids[axis], names[axis]);
  }
  const bool time_first = std::string(names[0]) == "time";
  const size_t ntime = time_first ? lengths[0] : lengths[1];
  const size_t ncomponent = time_first ? lengths[1] : lengths[0];
  if (ncomponent != 4 || ntime == 0) {
    return std::unexpected("mtime 的形状应为 (time, 4)");
  }
  std::vector<int> values(ntime * ncomponent);
  if (nc_get_var_int(ncid, var_id, values.data()) != NC_NOERR) {
    return std::unexpected("无法读取 mtime");
  }
  for (size_t itime = 0; itime < ntime; ++itime) {
    const int* frame = values.data() + itime * 4;
    if (frame[0] == wanted.day && frame[1] == wanted.hour &&
        frame[2] == wanted.minute && frame[3] == wanted.second) {
      return itime;
    }
  }
  return std::unexpected("源历史中没有时刻 " + wanted.ToString());
}

std::expected<void, std::string> ReadField(int ncid, const char* name,
                                           size_t itime, const Grid& grid,
                                           const Domain& domain, int time_level,
                                           bool from_file, Field<4>* field) {
  int var_id = 0;
  if (nc_inq_varid(ncid, name, &var_id) != NC_NOERR) {
    return {};
  }
  int ndims = 0;
  nc_inq_varndims(ncid, var_id, &ndims);
  if (ndims != 4) {
    return std::unexpected(std::string(name) + " 不是四维场");
  }
  int dim_ids[4] = {};
  nc_inq_vardimid(ncid, var_id, dim_ids);
  char dim_name[NC_MAX_NAME + 1] = {};
  nc_inq_dimname(ncid, dim_ids[3], dim_name);
  if (std::string(dim_name) != "lon") {
    return std::unexpected(std::string(name) + " 的最后一维不是 lon");
  }
  size_t nlev = 0;
  nc_inq_dimlen(ncid, dim_ids[1], &nlev);
  if (static_cast<int>(nlev) != grid.Nlevp1()) {
    return std::unexpected(std::string(name) + " 的垂直层数与网格不一致");
  }

  const int lon0 = domain.ReadLon0();
  const int lon1 = domain.ReadLon1(grid.Nlonp4());
  const int lat0 = domain.Lat0();
  const int lat1 = domain.Lat1();
  const int nlon = lon1 - lon0 + 1;
  const int nlat = lat1 - lat0 + 1;
  const size_t start[4] = {itime, 0, static_cast<size_t>(lat0 - 1),
                           static_cast<size_t>(lon0 - 3)};
  const size_t count[4] = {1, nlev, static_cast<size_t>(nlat),
                           static_cast<size_t>(nlon)};
  std::vector<double> buffer(nlev * static_cast<size_t>(nlat * nlon));
  // 开关关掉时 Fortran 根本不读文件、把缓冲清零后返回（nchist.F:1053-1069），
  // 于是写进 State 的就是 0。vector 本身就是零初始化的，跳过读取即等价。
  if (from_file && nc_get_vara_double(ncid, var_id, start, count,
                                      buffer.data()) != NC_NOERR) {
    return std::unexpected(std::string("无法读取 ") + name);
  }
  for (int k = 1; k <= grid.Nlevp1(); ++k) {
    for (int j = lat0; j <= lat1; ++j) {
      for (int i = lon0; i <= lon1; ++i) {
        const size_t jk =
            static_cast<size_t>(k - 1) * static_cast<size_t>(nlat) +
            static_cast<size_t>(j - lat0);
        const size_t index =
            jk * static_cast<size_t>(nlon) + static_cast<size_t>(i - lon0);
        (*field)(k, i, j, time_level) = buffer[index];
      }
    }
  }
  return {};
}

// 六个下边界面之一，(time,lat,lon) 三维。整圈经度一次读满，再按
// gindex=(i-3) mod nlon 取列：模型列 3..nlon+2 是真实格点，1、2 是 nlon-1、nlon
// 的周期复制，nlonp3、nlonp4 是 3、4 的复制——这与 Fortran 先 rdlbc 读子域、再
// mp_periodic_f2d 换周期点（rdsource.F:120-140）的结果逐位相同，但每个任务读的
// 都是同一份全局数据，所以不需要 MPI，也不管任务怎么切。
std::expected<void, std::string> ReadBoundary(int ncid, const char* name,
                                              size_t itime, const Grid& grid,
                                              const Domain& domain,
                                              Surface* surface) {
  if (surface == nullptr) {
    return std::unexpected(std::string(name) + " 的目标面为空指针");
  }
  int var_id = 0;
  if (nc_inq_varid(ncid, name, &var_id) != NC_NOERR) {
    return std::unexpected(
        std::string(name) +
        " 不在源历史里：这份历史没有独立的下边界变量（nchist.F:816-828 的 "
        "rdlbc 无从执行），Fortran 的 tlbc/ulbc/vlbc 会是 0 或不确定值");
  }
  int ndims = 0;
  nc_inq_varndims(ncid, var_id, &ndims);
  if (ndims != 3) {
    return std::unexpected(std::string(name) + " 不是三维面");
  }
  int dim_ids[3] = {};
  nc_inq_vardimid(ncid, var_id, dim_ids);
  char dim_name[NC_MAX_NAME + 1] = {};
  nc_inq_dimname(ncid, dim_ids[2], dim_name);
  if (std::string(dim_name) != "lon") {
    return std::unexpected(std::string(name) + " 的最后一维不是 lon");
  }
  size_t nlon_file = 0;
  nc_inq_dimlen(ncid, dim_ids[2], &nlon_file);
  if (static_cast<int>(nlon_file) != grid.Nlon()) {
    return std::unexpected(std::string(name) + " 的经度数与网格不一致");
  }

  const int lat0 = domain.Lat0();
  const int lat1 = domain.Lat1();
  const int nlat = lat1 - lat0 + 1;
  const std::size_t nlon = static_cast<std::size_t>(grid.Nlon());
  const size_t start[3] = {itime, static_cast<size_t>(lat0 - 1), 0};
  const size_t count[3] = {1, static_cast<size_t>(nlat), nlon};
  std::vector<double> buffer(nlon * static_cast<std::size_t>(nlat));
  if (nc_get_vara_double(ncid, var_id, start, count, buffer.data()) !=
      NC_NOERR) {
    return std::unexpected(std::string("无法读取 ") + name);
  }
  for (int j = lat0; j <= lat1; ++j) {
    for (int i = domain.Lon0(); i <= domain.Lon1(); ++i) {
      const std::size_t index =
          static_cast<std::size_t>(j - lat0) * nlon +
          static_cast<std::size_t>(SourceBoundaryColumn(i, grid.Nlon()));
      (*surface)(i, j) = buffer[index];
    }
  }
  return {};
}

}  // namespace

int SourceBoundaryColumn(const int model_lon, const int nlon) {
  // ((model_lon-3) mod nlon + nlon) mod nlon：C++ 的 %
  // 对负数是余数，所以要补一次。
  const int shifted = ((model_lon - 3) % nlon + nlon) % nlon;
  return shifted;
}

namespace {

// Fortran 的兜底判据是全数组值等于 field_initval（0）——两个时间层一起看，
// 但只看本任务读到的内部格点：晕区在 ReadSource 之后才填，且 Fortran 的 all()
// 同样只覆盖本任务那一份。
bool AllZeroInterior(const Field<4>& field, const Grid& grid,
                     const Domain& domain) {
  const int lon0 = domain.ReadLon0();
  const int lon1 = domain.ReadLon1(grid.Nlonp4());
  for (int t = 0; t <= 1; ++t) {
    for (int k = 1; k <= grid.Nlevp1(); ++k) {
      for (int j = domain.Lat0(); j <= domain.Lat1(); ++j) {
        for (int i = lon0; i <= lon1; ++i) {
          if (field(k, i, j, t) != 0.0) {
            return false;
          }
        }
      }
    }
  }
  return true;
}

// `ar = ar_glbm` / `ar_nm = ar_glbm` 是 Fortran 的整数组赋值：晕区、两个时间层
// 一起写。廓线按层号索引，与 field 的第 0 维原点无关之外没有别的映射。
void FillWithProfile(Field<4>* field, std::span<const double> profile) {
  const auto& origin = field->Origin();
  const auto& extent = field->Extent();
  for (int t = origin[3]; t < origin[3] + static_cast<int>(extent[3]); ++t) {
    for (int j = origin[2]; j < origin[2] + static_cast<int>(extent[2]); ++j) {
      for (int i = origin[1]; i < origin[1] + static_cast<int>(extent[1]);
           ++i) {
        for (int k = origin[0]; k < origin[0] + static_cast<int>(extent[0]);
             ++k) {
          (*field)(k, i, j, t) =
              profile[static_cast<std::size_t>(k - origin[0])];
        }
      }
    }
  }
}

}  // namespace

std::expected<void, std::string> ReadSource(
    const std::filesystem::path& path, ModelTime source_start,
    const PhysicsSpec& physics, const Grid& grid, const Domain& domain,
    State* state, const SourceBoundaries& boundaries,
    std::span<const double> argon_glbm) {
  NetcdfFile file(path);
  if (!file.Ok()) {
    return std::unexpected(file.Error());
  }
  const auto itime = FindTime(file.Id(), source_start);
  if (!itime) {
    return std::unexpected(itime.error());
  }
  std::vector<NamedField> fields;
  CollectFields(state, &fields);
  for (const NamedField& named : fields) {
    const bool from_file =
        named.gated_by == nullptr || physics.*(named.gated_by);
    auto read = ReadField(file.Id(), named.name, *itime, grid, domain,
                          state->itp, from_file, named.field);
    if (!read) {
      return read;
    }
  }
  // 六个下边界面。Fortran 在 nc_rdhist 里读子域、再在 rdsource 里换周期点，
  // 我们一次读满整圈经度，所以这两步合并成一次读。
  const std::array<std::pair<const char*, Surface*>, 6> kSurfaces = {{
      {"TLBC", boundaries.tlbc},
      {"ULBC", boundaries.ulbc},
      {"VLBC", boundaries.vlbc},
      {"TLBC_NM", boundaries.tlbc_nm},
      {"ULBC_NM", boundaries.ulbc_nm},
      {"VLBC_NM", boundaries.vlbc_nm},
  }};
  for (const auto& [name, target] : kSurfaces) {
    auto read = ReadBoundary(file.Id(), name, *itime, grid, domain, target);
    if (!read) {
      return read;
    }
  }
  // 读取器的三条兜底，按 Fortran 的次序（rdsource.F:156-183）。每一条都只在
  // 「整块仍是 field_initval（0）」时生效——不是「变量不存在」才生效；文件里
  // 有这一列但全是 0，走的是同一条路径。
  if (AllZeroInterior(state->n2d_nm, grid, domain)) {
    state->n2d_nm = state->n2d;
  }
  if (AllZeroInterior(state->ar, grid, domain)) {
    if (argon_glbm.empty()) {
      return std::unexpected(
          "源历史的 AR 全为 0，但调用方没有传 ar_glbm "
          "廓线（rdsource.F:165-172）");
    }
    if (argon_glbm.size() != static_cast<std::size_t>(grid.Nlevp1())) {
      return std::unexpected("ar_glbm 廓线的层数与网格不一致");
    }
    FillWithProfile(&state->ar, argon_glbm);
    FillWithProfile(&state->ar_nm, argon_glbm);
  }
  // 氦：rdf4d 在 calc_helium<=0 时不读文件、整块清零（nchist.F:1059-1070），
  // readsource 随后看到全数组还是 0 就把 he 与 he_nm 填成 pshelb
  // （rdsource.F:178-183，全数组，两个时间层与晕区都算）。两步都写出来，
  // 于是「开关关掉」与「文件里没有氦」共用同一道判据。少这一步的话降级位形
  // 顶层多出的氦会把 cpktkm 的 cp/kt 抬高 1.4 倍（氦的系数 5/4 与 299 是各自
  // 式子里最大的），而四个系数几乎相等的 km 完全看不出异常。
  if (!physics.calc_helium) {
    state->he.Fill(0.0);
    state->he_nm.Fill(0.0);
  }
  if (AllZeroInterior(state->he, grid, domain)) {
    constexpr double kPshelb = 0.1154e-5;  // lbc.F:36
    state->he.Fill(kPshelb);
    state->he_nm.Fill(kPshelb);
  }
  return {};
}

}  // namespace tiegcm
