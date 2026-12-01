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
  // Non-null means gated by this switch: when false, Fortran skips reading the
  // file and zeros the array (nchist.F:1053-1069).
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
  // When the switch is off, Fortran skips reading and returns a zeroed buffer
  // (nchist.F:1053-1069), writing 0 into State. vector is zero-initialized, so
  // skipping the read is equivalent.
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

// One of the six lower-boundary surfaces, 3D (time,lat,lon). Reads the full
// longitude ring at once and indexes columns by gindex=(i-3) mod nlon: model
// columns 3..nlon+2 are physical points, 1..2 copy nlon-1..nlon, and
// nlonp3..nlonp4 copy 3..4. Bit-identical to Fortran calling rdlbc per
// subdomain followed by mp_periodic_f2d (rdsource.F:120-140), while letting
// every task read global data independently without MPI or decomposition
// coupling.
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
  // ((model_lon-3) mod nlon + nlon) mod nlon: C++ % can be negative, so add
  // nlon and reduce again.
  const int shifted = ((model_lon - 3) % nlon + nlon) % nlon;
  return shifted;
}

namespace {

// Fortran's fallback check tests whether the entire array equals
// field_initval (0) across both time levels, restricted to this task's
// interior points: halos are filled after ReadSource, and Fortran's all()
// likewise covers only the task's own slice.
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

// `ar = ar_glbm` / `ar_nm = ar_glbm` are whole-array assignments in Fortran,
// covering halos and both time levels. Profiles are indexed by level offset
// from dim-0 origin with no other mapping.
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
  // Six lower-boundary surfaces. Fortran reads subdomains in nc_rdhist and
  // exchanges periodic points in rdsource; we read the full longitude ring at
  // once, combining both steps into a single read.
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
  // Three reader fallbacks in Fortran order (rdsource.F:156-183). Each triggers
  // whenever the array is still all field_initval (0) -- not only when the
  // variable is missing; a file variable filled with zeros takes the same path.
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
  // Helium: rdf4d skips reading and zeros the array when calc_helium<=0
  // (nchist.F:1059-1070); readsource then sees all-zeros and fills both he and
  // he_nm with pshelb (rdsource.F:178-183, full array including both time
  // levels and halos). Implementing both steps shares the same check for
  // "switch off" and "helium absent from file". Omitting this leaves excess
  // helium at the top in degraded configs, inflating cp/kt in cpktkm by 1.4x
  // (helium's coefficients 5/4 and 299 are the largest in their formulas), while
  // km has four nearly equal coefficients and hides the error.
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
