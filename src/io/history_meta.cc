#include "history_meta.h"

#include <mpi.h>
#include <netcdf.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include "calendar.h"
#include "local_comm.h"
#include "mag_grid.h"

namespace tiegcm {
namespace {

// Slab precision dispatch (secondary uses double for sech_nbyte=8; primary always uses float).
// Matches Fortran's deflbc secondary history branch (nchist.F:2388-2396).
inline MPI_Datatype MpiReal(const float*) { return MPI_FLOAT; }
inline MPI_Datatype MpiReal(const double*) { return MPI_DOUBLE; }

inline int PutVara(int ncid, int var_id, const size_t* start,
                   const size_t* count, const float* data) {
  return nc_put_vara_float(ncid, var_id, start, count, data);
}
inline int PutVara(int ncid, int var_id, const size_t* start,
                   const size_t* count, const double* data) {
  return nc_put_vara_double(ncid, var_id, start, count, data);
}

constexpr const char* kLbcNames[] = {"TLBC",    "ULBC",    "VLBC",
                                     "TLBC_NM", "ULBC_NM", "VLBC_NM"};
constexpr const char* kLbcLong[] = {
    "Lower boundary condition of TN",
    "Lower boundary condition of UN",
    "Lower boundary condition of VN",
    "Lower boundary condition of TN (TIME N-1)",
    "Lower boundary condition of UN (TIME N-1)",
    "Lower boundary condition of VN (TIME N-1)",
};
constexpr const char* kLbcUnits[] = {"K", "cm/s", "cm/s", "K", "cm/s", "cm/s"};

// nchist.F define_ncfile: 14 filename variables; empty string is written as "[none]".
struct FileVar {
  const char* name;
  const char* long_name;
  const char* data;
  std::string HistoryNotes::FilePaths::* value;
};
constexpr FileVar kFileVars[] = {
    {"ncep_ncfile", "ncep data file", "10 mb lower boundary for TN and Z",
     &HistoryNotes::FilePaths::ncep},
    {"gpi_ncfile", "GeoPhysical Indices data file",
     "Kp, f107, f107a, ctpoten, power", &HistoryNotes::FilePaths::gpi},
    {"saber_ncfile", "SABER lbc data file", "T,Z",
     &HistoryNotes::FilePaths::saber},
    {"tidi_ncfile", "TIDI lbc data file", "U,V",
     &HistoryNotes::FilePaths::tidi},
    {"bgrddata_ncfile", "background lbc data file", "T,U,Z",
     &HistoryNotes::FilePaths::bgrddata},
    {"ctmt_ncfile", "CTMT lbc data file", "U,V, T, Z",
     &HistoryNotes::FilePaths::ctmt},
    {"amienh_ncfile", "AMIE NH data file", "potential,energy flux, mean energy",
     &HistoryNotes::FilePaths::amienh},
    {"amiesh_ncfile", "AMIE SH data file", "potential,energy flux, mean energy",
     &HistoryNotes::FilePaths::amiesh},
    {"see_ncfile", "TIMED SEE data file", "Solar flux data",
     &HistoryNotes::FilePaths::see},
    {"imf_ncfile", "IMF data file", "Bx,By,Bz,Swvel,Swden,Kp,f107,f107a",
     &HistoryNotes::FilePaths::imf},
    {"gswm_mi_di_ncfile", "GSWM migrating diurnal tides data file",
     "lower boundary perturbations for TN, UN, VN, and Z",
     &HistoryNotes::FilePaths::gswm_mi_di},
    {"gswm_mi_sdi_ncfile", "GSWM migrating semi-diurnal tides data file",
     "lower boundary perturbations for TN, UN, VN, and Z",
     &HistoryNotes::FilePaths::gswm_mi_sdi},
    {"gswm_nm_di_ncfile", "GSWM non-migrating diurnal tides data file",
     "lower boundary perturbations for TN, UN, VN, and Z",
     &HistoryNotes::FilePaths::gswm_nm_di},
    {"gswm_nm_sdi_ncfile", "GSWM non-migrating semi-diurnal tides data file",
     "lower boundary perturbations for TN, UN, VN, and Z",
     &HistoryNotes::FilePaths::gswm_nm_sdi},
};

struct TimeScalar {
  const char* name;
  const char* long_name;
  const char* units;
  double HistoryNotes::* value;
};
constexpr TimeScalar kAuroraScalars[] = {
    {"e1", "Peak energy flux in noon sector of the aurora", "ergs/cm2/s",
     &HistoryNotes::e1},
    {"e2", "Peak energy flux in midnight sector of the aurora", "ergs/cm2/s",
     &HistoryNotes::e2},
    {"h1", "Gaussian half-width of the noon auroral oval", "degrees",
     &HistoryNotes::h1},
    {"h2", "Gaussian half-width of the midnight auroral oval", "degrees",
     &HistoryNotes::h2},
    {"alfac", "Characteristic Maxwellian energy of polar cusp electrons", "keV",
     &HistoryNotes::alfac},
    {"ec", "Column energy input of polar cusp electrons", "ergs/cm**2/s",
     &HistoryNotes::ec},
    {"alfad", "Characteristic Maxwellian energy of drizzle electrons", "keV",
     &HistoryNotes::alfad},
    {"ed", "Column energy input of drizzle electrons", "ergs/cm**2/s",
     &HistoryNotes::ed},
    {"crit1", "critical cross-over latitude 1", "deg", &HistoryNotes::crit1},
    {"crit2", "critical cross-over latitude 2", "deg", &HistoryNotes::crit2},
};

struct ConstantScalar {
  const char* name;
  const char* long_name;
  const char* units;
  const char* info;
  double HistoryNotes::* value;
};
constexpr ConstantScalar kConstantScalars[] = {
    {"p0", "Reference pressure", "millibars", nullptr, &HistoryNotes::p0},
    {"p0_model", "Reference pressure (as used by the model)", "microbars",
     nullptr, &HistoryNotes::p0_model},
    {"grav", "gravitational acceleration", "cm/s",
     "constant used in the model, independent of height", &HistoryNotes::grav},
};

// Fixed length of filename fields. Reference files use filelen=1024 (mxlen_filename in nchist.F).
constexpr std::size_t kFileLen = 1024;

std::string EnsureDim(const int ncid, const char* name,
                      const std::size_t length, int* id) {
  if (nc_inq_dimid(ncid, name, id) == NC_NOERR) {
    std::size_t existing = 0;
    if (nc_inq_dimlen(ncid, *id, &existing) != NC_NOERR || existing != length) {
      return std::string("已有维度 ") + name + " 的长度不符";
    }
    return {};
  }
  if (nc_def_dim(ncid, name, length, id) != NC_NOERR) {
    return std::string("无法定义维度 ") + name;
  }
  return {};
}

void PutText(int ncid, int var, const char* name, const char* text) {
  nc_put_att_text(ncid, var, name, std::char_traits<char>::length(text), text);
}

std::string PutFileName(const int ncid, const int var, const std::size_t record,
                        const std::string& text) {
  std::vector<char> buffer(kFileLen, ' ');
  const std::string value = text.empty() ? "[none]" : text;
  std::memcpy(buffer.data(), value.data(),
              std::min(value.size(), buffer.size()));
  const std::size_t start[2] = {record, 0};
  const std::size_t count[2] = {1, kFileLen};
  if (nc_put_vara_text(ncid, var, start, count, buffer.data()) != NC_NOERR) {
    return "写出文件名变量失败";
  }
  return {};
}

// util.F datetime: formats date_and_time YYYYMMDD / HHMMSS as MM/DD/YY HH:MM:SS.
std::string WriteStamp() {
  const std::time_t now = std::time(nullptr);
  std::tm local{};
  localtime_r(&now, &local);
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%02d/%02d/%02d %02d:%02d:%02d",
                local.tm_mon + 1, local.tm_mday, local.tm_year % 100,
                local.tm_hour, local.tm_min, local.tm_sec);
  return buf;
}

std::string AttributeText(int ncid, int var, const char* name) {
  size_t length = 0;
  if (nc_inq_attlen(ncid, var, name, &length) != NC_NOERR || length == 0) {
    return {};
  }
  std::string text(length, '\0');
  if (nc_get_att_text(ncid, var, name, text.data()) != NC_NOERR) {
    return {};
  }
  while (!text.empty() && (text.back() == '\0' || text.back() == ' ')) {
    text.pop_back();
  }
  return text;
}

// nchist.F nc_fileinfo: re-enters define mode per frame and builds contents from first/last frame year/day/mtime.
std::string UpdateContents(int ncid, size_t record) {
  int year_var = -1;
  int day_var = -1;
  int mtime_var = -1;
  if (nc_inq_varid(ncid, "year", &year_var) != NC_NOERR ||
      nc_inq_varid(ncid, "day", &day_var) != NC_NOERR ||
      nc_inq_varid(ncid, "mtime", &mtime_var) != NC_NOERR) {
    return "写 contents 时缺 year/day/mtime";
  }
  const size_t first = 0;
  int year0 = 0;
  int day0 = 0;
  int year1 = 0;
  int day1 = 0;
  int mtime0[4] = {};
  int mtime1[4] = {};
  const size_t start0[2] = {0, 0};
  const size_t start1[2] = {record, 0};
  const size_t count[2] = {1, 4};
  if (nc_get_var1_int(ncid, year_var, &first, &year0) != NC_NOERR ||
      nc_get_var1_int(ncid, day_var, &first, &day0) != NC_NOERR ||
      nc_get_var1_int(ncid, year_var, &record, &year1) != NC_NOERR ||
      nc_get_var1_int(ncid, day_var, &record, &day1) != NC_NOERR ||
      nc_get_vara_int(ncid, mtime_var, start0, count, mtime0) != NC_NOERR ||
      nc_get_vara_int(ncid, mtime_var, start1, count, mtime1) != NC_NOERR) {
    return "读 contents 用的时钟失败";
  }
  int delhist = 0;
  nc_get_att_int(ncid, NC_GLOBAL, "delhist_secs", &delhist);
  const std::string version = AttributeText(ncid, NC_GLOBAL, "model_version");
  const std::string htype = AttributeText(ncid, NC_GLOBAL, "history_type");
  const int begin = (year0 % 100) * 1000 + day0;
  const int end = (year1 % 100) * 1000 + day1;
  char contents[160];
  std::snprintf(contents, sizeof(contents),
                "%05d %3d %2d %2d %2d to %05d %3d %2d %2d %2d by %6d %s %s",
                begin, mtime0[0], mtime0[1], mtime0[2], mtime0[3], end,
                mtime1[0], mtime1[1], mtime1[2], mtime1[3], delhist,
                version.c_str(), htype.c_str());
  if (nc_redef(ncid) != NC_NOERR) {
    return "无法重进 define 写 contents";
  }
  PutText(ncid, NC_GLOBAL, "contents", contents);
  PutText(ncid, NC_GLOBAL, "contents_desc",
          "yyddd day hour min sec to yyddd day hour min sec by delta_secs");
  if (nc_enddef(ncid) != NC_NOERR) {
    return "无法结束 contents 的 define";
  }
  return {};
}

template <typename Real>
std::vector<Real> PackSurface(const Surface& surface, const Domain& domain,
                              int nlonp4) {
  const int lon0 = domain.ReadLon0();
  const int lon1 = domain.ReadLon1(nlonp4);
  const int lat0 = domain.Lat0();
  const int lat1 = domain.Lat1();
  const int nlon = lon1 - lon0 + 1;
  const int nlat = lat1 - lat0 + 1;
  std::vector<Real> buffer(static_cast<size_t>(nlat * nlon));
  for (int j = lat0; j <= lat1; ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      const size_t index =
          static_cast<size_t>(j - lat0) * static_cast<size_t>(nlon) +
          static_cast<size_t>(i - lon0);
      buffer[index] = static_cast<Real>(surface(i, j));
    }
  }
  return buffer;
}

template <typename Real>
std::string PutSurface(int ncid, int var_id, const Domain& domain, int nlonp4,
                       size_t record, const std::vector<Real>& slab) {
  const int lon0 = domain.ReadLon0();
  const int lon1 = domain.ReadLon1(nlonp4);
  const size_t start[3] = {record, static_cast<size_t>(domain.Lat0() - 1),
                           static_cast<size_t>(lon0 - 3)};
  const size_t count[3] = {
      1, static_cast<size_t>(domain.Lat1() - domain.Lat0() + 1),
      static_cast<size_t>(lon1 - lon0 + 1)};
  if (PutVara(ncid, var_id, start, count, slab.data()) != NC_NOERR) {
    return "写入下边界失败";
  }
  return {};
}

const Surface* SurfaceAt(const LowerBoundaries& lower, int index) {
  const Surface* surfaces[] = {lower.tlbc,    lower.ulbc,    lower.vlbc,
                               lower.tlbc_nm, lower.ulbc_nm, lower.vlbc_nm};
  return surfaces[index];
}

}  // namespace

std::string DefineFixedHistory(const int ncid, const Grid& grid,
                               const char* history_type,
                               const HistoryNotes& notes,
                               const LowerBoundaries* lower, int lbc_ids[6],
                               int sech_nbyte) {
  int mlon_id = 0;
  int mlat_id = 0;
  int mlev_id = 0;
  int imlev_id = 0;
  if (nc_def_dim(ncid, "mlon", static_cast<size_t>(grid.Nmlonp1()), &mlon_id) !=
          NC_NOERR ||
      nc_def_dim(ncid, "mlat", static_cast<size_t>(grid.Nmlat()), &mlat_id) !=
          NC_NOERR ||
      nc_def_dim(ncid, "mlev", static_cast<size_t>(grid.Nmlevp1()), &mlev_id) !=
          NC_NOERR ||
      nc_def_dim(ncid, "imlev", static_cast<size_t>(grid.Nmlevp1()),
                 &imlev_id) != NC_NOERR) {
    return "无法定义磁网格维度";
  }
  int var = 0;
  nc_def_var(ncid, "mlon", NC_DOUBLE, 1, &mlon_id, &var);
  PutText(ncid, var, "long_name", "magnetic longitude (-west, +east)");
  PutText(ncid, var, "units", "degrees_east");
  nc_def_var(ncid, "mlat", NC_DOUBLE, 1, &mlat_id, &var);
  PutText(ncid, var, "long_name", "magnetic latitude (-south, +north)");
  PutText(ncid, var, "units", "degrees_north");
  nc_def_var(ncid, "mlev", NC_DOUBLE, 1, &mlev_id, &var);
  PutText(ncid, var, "long_name", "magnetic midpoint levels");
  PutText(ncid, var, "short_name", "ln(p0/p)");
  PutText(ncid, var, "units", "");
  PutText(ncid, var, "positive", "up");
  nc_def_var(ncid, "imlev", NC_DOUBLE, 1, &imlev_id, &var);
  PutText(ncid, var, "long_name", "magnetic interface levels");
  PutText(ncid, var, "short_name", "ln(p0/p)");
  PutText(ncid, var, "units", "");
  PutText(ncid, var, "positive", "up");

  if (lower != nullptr) {
    int lat_id = 0;
    int lon_id = 0;
    int time_id = 0;
    if (nc_inq_dimid(ncid, "time", &time_id) != NC_NOERR ||
        nc_inq_dimid(ncid, "lat", &lat_id) != NC_NOERR ||
        nc_inq_dimid(ncid, "lon", &lon_id) != NC_NOERR) {
      return "定义下边界时缺 time/lat/lon";
    }
    // deflbc: primary history always uses double; secondary uses float for sech_nbyte=4 and double for 8.
    // Primary history ignores sech_nbyte (Fortran def_lbc primary branch always uses NF_DOUBLE).
    const bool is_secondary = std::strcmp(history_type, "secondary") == 0;
    const int lbc_type =
        (!is_secondary || sech_nbyte == 8) ? NC_DOUBLE : NC_FLOAT;
    const int dims[3] = {time_id, lat_id, lon_id};
    for (int i = 0; i < 6; ++i) {
      if (SurfaceAt(*lower, i) == nullptr) {
        return "下边界六个面必须一起给出";
      }
      if (nc_def_var(ncid, kLbcNames[i], lbc_type, 3, dims, &lbc_ids[i]) !=
          NC_NOERR) {
        return std::string("无法定义 ") + kLbcNames[i];
      }
      PutText(ncid, lbc_ids[i], "long_name", kLbcLong[i]);
      PutText(ncid, lbc_ids[i], "units", kLbcUnits[i]);
      PutText(ncid, lbc_ids[i], "coordinates", "LBC");
    }
    // deflbc returns immediately for these three names without writing long_name. Type matches the six LBC fields:
    // always double for primary history, following sech_nbyte for secondary history.
    if (lower->gzigm1 != nullptr || lower->gzigm2 != nullptr ||
        lower->gnsrhs != nullptr) {
      if (lower->gzigm1 == nullptr || lower->gzigm2 == nullptr ||
          lower->gnsrhs == nullptr) {
        return "gzigm1/gzigm2/gnsrhs 必须一起给出";
      }
      const char* mage_names[] = {"gzigm1", "gzigm2", "gnsrhs"};
      for (const char* name : mage_names) {
        if (nc_def_var(ncid, name, lbc_type, 3, dims, &var) != NC_NOERR) {
          return std::string("无法定义 ") + name;
        }
      }
    }
    if (nc_def_var(ncid, "LBC", NC_DOUBLE, 0, nullptr, &var) != NC_NOERR) {
      return "无法定义 LBC";
    }
    PutText(ncid, var, "long_name",
            "Interface level of t,u,v lower boundary condition");
  }

  PutText(ncid, NC_GLOBAL, "Conventions", "CF-1.0");
  PutText(ncid, NC_GLOBAL, "history_type", history_type);
  PutText(ncid, NC_GLOBAL, "model_name", "tiegcm");
  PutText(ncid, NC_GLOBAL, "model_version", "tiegcm_trunk");
  PutText(ncid, NC_GLOBAL, "lev_to_hPa_method1", "p0*exp(-lev(k))");
  PutText(ncid, NC_GLOBAL, "lev_to_hPa_method2", "p0_model*1.e-3*exp(-lev(k))");
  const double missing = 1.0e36;
  nc_put_att_double(ncid, NC_GLOBAL, "missing_value", NC_DOUBLE, 1, &missing);
  if (notes.delhist_secs >= 0) {
    nc_put_att_int(ncid, NC_GLOBAL, "delhist_secs", NC_INT, 1,
                   &notes.delhist_secs);
  }
  if (!notes.potential_model.empty()) {
    PutText(ncid, NC_GLOBAL, "potential_model", notes.potential_model.c_str());
  }
  // Skip these path and date attributes for short test files without a clock so we don't fabricate a hostname.
  if (notes.step_seconds > 0) {
    PutText(ncid, NC_GLOBAL, "create_date", WriteStamp().c_str());
    PutText(ncid, NC_GLOBAL, "run_type", "initial");
    const char* logname = std::getenv("LOGNAME");
    if (logname == nullptr || logname[0] == '\0') {
      logname = std::getenv("USER");
    }
    if (logname != nullptr && logname[0] != '\0') {
      PutText(ncid, NC_GLOBAL, "logname", logname);
    }
    char host[64] = {};
    if (gethostname(host, sizeof(host) - 1) == 0 && host[0] != '\0') {
      PutText(ncid, NC_GLOBAL, "host", host);
    }
    PutText(ncid, NC_GLOBAL, "system", "Linux");
    if (!notes.output_file.empty()) {
      PutText(ncid, NC_GLOBAL, "output_file", notes.output_file.c_str());
    }
    if (!notes.source_file.empty()) {
      const std::string tagged = notes.source_file + " (initial)";
      PutText(ncid, NC_GLOBAL, "source_file", tagged.c_str());
      PutText(ncid, NC_GLOBAL, "initial_file", notes.source_file.c_str());
    }
    const int source_mtime[4] = {notes.start.day, notes.start.hour,
                                 notes.start.minute, notes.start.second};
    nc_put_att_int(ncid, NC_GLOBAL, "source_mtime", NC_INT, 4, source_mtime);
  }
  return {};
}

std::string WriteFixedHistory(const int ncid, const Grid& grid,
                              const Domain& domain,
                              const LowerBoundaries* lower,
                              const int lbc_ids[6], const size_t record) {
  (void)domain;
  (void)lbc_ids;
  (void)record;
  const MagneticHistoryAxes axes = MagneticHistoryAxes::FromGrid(grid);
  int var = 0;
  if (nc_inq_varid(ncid, "mlon", &var) != NC_NOERR ||
      nc_put_var_double(ncid, var, axes.mlon.data()) != NC_NOERR ||
      nc_inq_varid(ncid, "mlat", &var) != NC_NOERR ||
      nc_put_var_double(ncid, var, axes.mlat.data()) != NC_NOERR ||
      nc_inq_varid(ncid, "mlev", &var) != NC_NOERR ||
      nc_put_var_double(ncid, var, axes.mlev.data()) != NC_NOERR ||
      nc_inq_varid(ncid, "imlev", &var) != NC_NOERR ||
      nc_put_var_double(ncid, var, axes.imlev.data()) != NC_NOERR) {
    return "写出磁坐标失败";
  }
  if (lower == nullptr) {
    return {};
  }
  const double lbc = grid.Zpint(1);
  if (nc_inq_varid(ncid, "LBC", &var) != NC_NOERR ||
      nc_put_var_double(ncid, var, &lbc) != NC_NOERR) {
    return "写出 LBC 失败";
  }
  return {};
}

std::string LookupLowerBoundaries(const int ncid, int lbc_ids[6]) {
  for (int i = 0; i < 6; ++i) {
    if (nc_inq_varid(ncid, kLbcNames[i], &lbc_ids[i]) != NC_NOERR) {
      return std::string("历史文件里没有 ") + kLbcNames[i];
    }
  }
  return {};
}

template <typename Real>
std::string ExchangeLowerBoundariesAs(const int ncid, const int rank,
                                      const int size, const int ntask_lon,
                                      const int ntask_lat, const Grid& grid,
                                      const Domain& domain,
                                      const LowerBoundaries* lower,
                                      const int lbc_ids[6],
                                      const size_t record) {
  if (lower == nullptr) {
    return {};
  }
  std::string error;
  for (int i = 0; i < 6; ++i) {
    const std::vector<Real> slab =
        PackSurface<Real>(*SurfaceAt(*lower, i), domain, grid.Nlonp4());
    if (rank == 0) {
      if (error.empty()) {
        error =
            PutSurface(ncid, lbc_ids[i], domain, grid.Nlonp4(), record, slab);
      }
      for (int source = 1; source < size; ++source) {
        const int rank_lon = source % ntask_lon;
        const int rank_lat = source / ntask_lon;
        auto remote =
            Domain::Create(grid, ntask_lon, ntask_lat, rank_lon, rank_lat);
        const int nlon =
            remote->ReadLon1(grid.Nlonp4()) - remote->ReadLon0() + 1;
        const int nlat = remote->Lat1() - remote->Lat0() + 1;
        std::vector<Real> incoming(static_cast<size_t>(nlon * nlat));
        MPI_Recv(incoming.data(), static_cast<int>(incoming.size()), MpiReal(incoming.data()),
                 source, 2000 + i, ModelComm(), MPI_STATUS_IGNORE);
        if (error.empty()) {
          error = PutSurface(ncid, lbc_ids[i], *remote, grid.Nlonp4(), record,
                             incoming);
        }
      }
    } else {
      MPI_Send(slab.data(), static_cast<int>(slab.size()), MpiReal(slab.data()), 0,
               2000 + i, ModelComm());
    }
  }
  if (lower->gzigm1 == nullptr && lower->gzigm2 == nullptr &&
      lower->gnsrhs == nullptr) {
    return error;
  }
  if (lower->gzigm1 == nullptr || lower->gzigm2 == nullptr ||
      lower->gnsrhs == nullptr) {
    return "gzigm1/gzigm2/gnsrhs 必须一起给出";
  }
  const Surface* mage[] = {lower->gzigm1, lower->gzigm2, lower->gnsrhs};
  const char* mage_names[] = {"gzigm1", "gzigm2", "gnsrhs"};
  int mage_ids[3] = {};
  int missing = 0;
  if (rank == 0) {
    for (int i = 0; i < 3; ++i) {
      if (nc_inq_varid(ncid, mage_names[i], &mage_ids[i]) != NC_NOERR) {
        missing = 1;
        if (error.empty()) {
          error = std::string("历史文件里没有 ") + mage_names[i];
        }
      }
    }
  }
  MPI_Bcast(&missing, 1, MPI_INT, 0, ModelComm());
  if (missing != 0) {
    return rank == 0 ? error
                     : std::string("历史文件里没有 gzigm1/gzigm2/gnsrhs");
  }
  for (int i = 0; i < 3; ++i) {
    const std::vector<Real> slab =
        PackSurface<Real>(*mage[i], domain, grid.Nlonp4());
    if (rank == 0) {
      if (error.empty()) {
        error =
            PutSurface(ncid, mage_ids[i], domain, grid.Nlonp4(), record, slab);
      }
      for (int source = 1; source < size; ++source) {
        const int rank_lon = source % ntask_lon;
        const int rank_lat = source / ntask_lon;
        auto remote =
            Domain::Create(grid, ntask_lon, ntask_lat, rank_lon, rank_lat);
        const int nlon =
            remote->ReadLon1(grid.Nlonp4()) - remote->ReadLon0() + 1;
        const int nlat = remote->Lat1() - remote->Lat0() + 1;
        std::vector<Real> incoming(static_cast<size_t>(nlon * nlat));
        MPI_Recv(incoming.data(), static_cast<int>(incoming.size()), MpiReal(incoming.data()),
                 source, 2100 + i, ModelComm(), MPI_STATUS_IGNORE);
        if (error.empty()) {
          error = PutSurface(ncid, mage_ids[i], *remote, grid.Nlonp4(), record,
                             incoming);
        }
      }
    } else {
      MPI_Send(slab.data(), static_cast<int>(slab.size()), MpiReal(slab.data()), 0,
               2100 + i, ModelComm());
    }
  }
  return error;
}

std::string ExchangeLowerBoundaries(const int ncid, const int rank,
                                    const int size, const int ntask_lon,
                                    const int ntask_lat, const Grid& grid,
                                    const Domain& domain,
                                    const LowerBoundaries* lower,
                                    const int lbc_ids[6], const size_t record,
                                    int sech_nbyte) {
  if (sech_nbyte == 8) {
    return ExchangeLowerBoundariesAs<double>(ncid, rank, size, ntask_lon,
                                             ntask_lat, grid, domain, lower,
                                             lbc_ids, record);
  }
  return ExchangeLowerBoundariesAs<float>(ncid, rank, size, ntask_lon,
                                          ntask_lat, grid, domain, lower,
                                          lbc_ids, record);
}

std::string DefineHistoryClock(const int ncid, const int time_dim,
                               const HistoryNotes& notes) {
  if (notes.step_seconds <= 0) {
    return {};
  }
  int time_var = -1;
  if (nc_def_var(ncid, "time", NC_DOUBLE, 1, &time_dim, &time_var) !=
      NC_NOERR) {
    return "无法定义 time";
  }
  PutText(ncid, time_var, "long_name", "time");
  int month = 1;
  int day = 1;
  MonthDay(notes.start_year, notes.start.day, &month, &day);
  char units[64];
  std::snprintf(units, sizeof(units), "seconds since %d-%d-%d %d:%d:%d",
                notes.start_year, month, day, notes.start.hour,
                notes.start.minute, notes.start.second);
  PutText(ncid, time_var, "units", units);
  const int initial_year = notes.start_year;
  const int initial_day = notes.start.day;
  const int initial_mtime[4] = {notes.start.day, notes.start.hour,
                                notes.start.minute, notes.start.second};
  nc_put_att_int(ncid, time_var, "initial_year", NC_INT, 1, &initial_year);
  nc_put_att_int(ncid, time_var, "initial_day", NC_INT, 1, &initial_day);
  nc_put_att_int(ncid, time_var, "initial_mtime", NC_INT, 4, initial_mtime);

  int year_var = -1;
  int day_var = -1;
  int iter_var = -1;
  int ut_var = -1;
  if (nc_def_var(ncid, "year", NC_INT, 1, &time_dim, &year_var) != NC_NOERR ||
      nc_def_var(ncid, "day", NC_INT, 1, &time_dim, &day_var) != NC_NOERR ||
      nc_def_var(ncid, "iter", NC_INT, 1, &time_dim, &iter_var) != NC_NOERR ||
      nc_def_var(ncid, "ut", NC_DOUBLE, 1, &time_dim, &ut_var) != NC_NOERR) {
    return "无法定义时钟变量";
  }
  PutText(ncid, year_var, "long_name", "calendar year");
  PutText(ncid, day_var, "long_name", "calendar day");
  PutText(ncid, iter_var, "long_name",
          "number of time steps from model time 0,0,0,0");
  PutText(ncid, ut_var, "long_name",
          "universal time (from model time hour, minute and second)");
  PutText(ncid, ut_var, "units", "hours");

  int step_var = -1;
  int cal_var = -1;
  int ntask_var = -1;
  int mage_var = -1;
  if (nc_def_var(ncid, "timestep", NC_INT, 0, nullptr, &step_var) != NC_NOERR ||
      nc_def_var(ncid, "calendar_advance", NC_INT, 1, &time_dim, &cal_var) !=
          NC_NOERR ||
      nc_def_var(ncid, "ntask_mpi", NC_INT, 1, &time_dim, &ntask_var) !=
          NC_NOERR ||
      nc_def_var(ncid, "coupled_mage", NC_INT, 1, &time_dim, &mage_var) !=
          NC_NOERR) {
    return "无法定义溯源标量";
  }
  PutText(ncid, step_var, "long_name", "timestep");
  PutText(ncid, step_var, "units", "seconds");
  PutText(ncid, cal_var, "long_name",
          "calendar advance flag (1 if advancing calendar time)");
  PutText(ncid, ntask_var, "long_name", "Number of MPI tasks");
  PutText(ncid, mage_var, "long_name", "1 if coupled with MAGE, 0 otherwise");

  // nchist.F:1618-1745. First dimension of write_date in C order is time (slowest), datelen is 24.
  // When no tide namelist is attached, dtide/sdtide default to 0 per input.F.
  int datelen = 0;
  int dtide_dim = 0;
  int sdtide_dim = 0;
  if (nc_def_dim(ncid, "datelen", 24, &datelen) != NC_NOERR ||
      nc_def_dim(ncid, "dtidedim", 2, &dtide_dim) != NC_NOERR ||
      nc_def_dim(ncid, "sdtidedim", 10, &sdtide_dim) != NC_NOERR) {
    return "无法定义溯源维度";
  }
  const int date_dims[2] = {time_dim, datelen};
  int date_var = -1;
  if (nc_def_var(ncid, "write_date", NC_CHAR, 2, date_dims, &date_var) !=
      NC_NOERR) {
    return "无法定义 write_date";
  }
  PutText(ncid, date_var, "long_name",
          "Date and time each history was written");

  int filelen_dim = -1;
  int latlon_dim = -1;
  if (std::string error = EnsureDim(ncid, "filelen", kFileLen, &filelen_dim);
      !error.empty()) {
    return error;
  }
  if (std::string error = EnsureDim(ncid, "latlon", 2, &latlon_dim);
      !error.empty()) {
    return error;
  }
  const int file_dims[2] = {time_dim, filelen_dim};
  for (const FileVar& file : kFileVars) {
    int var = -1;
    if (nc_def_var(ncid, file.name, NC_CHAR, 2, file_dims, &var) != NC_NOERR) {
      return std::string("无法定义 ") + file.name;
    }
    PutText(ncid, var, "long_name", file.long_name);
    PutText(ncid, var, "data", file.data);
  }
  for (const TimeScalar& scalar : kAuroraScalars) {
    int var = -1;
    if (nc_def_var(ncid, scalar.name, NC_DOUBLE, 1, &time_dim, &var) !=
        NC_NOERR) {
      return std::string("无法定义 ") + scalar.name;
    }
    PutText(ncid, var, "long_name", scalar.long_name);
    PutText(ncid, var, "units", scalar.units);
  }
  for (const ConstantScalar& scalar : kConstantScalars) {
    int var = -1;
    if (nc_def_var(ncid, scalar.name, NC_DOUBLE, 0, nullptr, &var) !=
        NC_NOERR) {
      return std::string("无法定义 ") + scalar.name;
    }
    PutText(ncid, var, "long_name", scalar.long_name);
    PutText(ncid, var, "units", scalar.units);
    if (scalar.info != nullptr) {
      PutText(ncid, var, "info", scalar.info);
    }
  }
  const int mag_dims[2] = {latlon_dim, latlon_dim};
  int mag_var = -1;
  if (nc_def_var(ncid, "mag", NC_DOUBLE, 2, mag_dims, &mag_var) != NC_NOERR) {
    return "无法定义 mag";
  }
  PutText(ncid, mag_var, "long_name",
          "lat,lon coordinates of S,N magnetic poles");
  PutText(ncid, mag_var, "units", "degrees");

  struct Scalar {
    const char* name;
    const char* long_name;
    const char* units;
  };
  const Scalar scalars[] = {
      {"f107d", "Daily 10.7 cm solar flux", "1.e-22 W/m2/Hz"},
      {"f107a", "81-day average 10.7 cm solar flux", "1.e-22 W/m2/Hz"},
      {"hpower", "Hemispheric power", "GW"},
      {"ctpoten", "Cross-tail potential", "kV"},
      {"Kp", "Kp index", " "},
      {"bximf", "BX component of IMF", "nT"},
      {"byimf", "BY component of IMF", "nT"},
      {"bzimf", "BZ component of IMF", "nT"},
      {"swvel", "Solar wind velocity", "km/s"},
      {"swden", "Solar wind density", "cm3"},
      {"al", "Lower magnetic auroral activity index", "nT"},
      {"colfac", "ion/neutral collision factor", " "},
      {"joulefac", "joule heating factor", " "},
  };
  for (const Scalar& scalar : scalars) {
    int var = -1;
    if (nc_def_var(ncid, scalar.name, NC_DOUBLE, 1, &time_dim, &var) !=
        NC_NOERR) {
      return std::string("无法定义 ") + scalar.name;
    }
    PutText(ncid, var, "long_name", scalar.long_name);
    PutText(ncid, var, "units", scalar.units);
  }
  int kp_var = -1;
  if (nc_inq_varid(ncid, "Kp", &kp_var) != NC_NOERR) {
    return "无法定义 Kp";
  }
  PutText(ncid, kp_var, "data_source",
          notes.kp < 1.0e35 ? "namelist" : "[none]");

  const int dtide_dims[2] = {time_dim, dtide_dim};
  const int sdtide_dims[2] = {time_dim, sdtide_dim};
  int dtide_var = -1;
  int sdtide_var = -1;
  if (nc_def_var(ncid, "dtide", NC_DOUBLE, 2, dtide_dims, &dtide_var) !=
          NC_NOERR ||
      nc_def_var(ncid, "sdtide", NC_DOUBLE, 2, sdtide_dims, &sdtide_var) !=
          NC_NOERR) {
    return "无法定义 dtide/sdtide";
  }
  PutText(ncid, dtide_var, "long_name",
          "amplitude and phase of diurnal tide mode (1,1)");
  PutText(ncid, sdtide_var, "long_name",
          "amplitudes and phases of semi-diurnal tide");
  return {};
}

std::string WriteHistoryClock(const int ncid, const std::size_t record,
                              const ModelTime when, const HistoryNotes& notes) {
  if (notes.step_seconds <= 0) {
    return {};
  }
  int time_var = -1;
  int year_var = -1;
  int day_var = -1;
  int iter_var = -1;
  int ut_var = -1;
  int step_var = -1;
  int cal_var = -1;
  int ntask_var = -1;
  int mage_var = -1;
  if (nc_inq_varid(ncid, "time", &time_var) != NC_NOERR ||
      nc_inq_varid(ncid, "year", &year_var) != NC_NOERR ||
      nc_inq_varid(ncid, "day", &day_var) != NC_NOERR ||
      nc_inq_varid(ncid, "iter", &iter_var) != NC_NOERR ||
      nc_inq_varid(ncid, "ut", &ut_var) != NC_NOERR ||
      nc_inq_varid(ncid, "timestep", &step_var) != NC_NOERR ||
      nc_inq_varid(ncid, "calendar_advance", &cal_var) != NC_NOERR ||
      nc_inq_varid(ncid, "ntask_mpi", &ntask_var) != NC_NOERR ||
      nc_inq_varid(ncid, "coupled_mage", &mage_var) != NC_NOERR) {
    return "历史文件里没有时钟变量";
  }
  const std::int64_t seconds = when.Seconds() - notes.start.Seconds();
  if (seconds < 0) {
    return "历史帧早于运行起点";
  }
  const double time_value = static_cast<double>(seconds);
  // §7-13: main loop already folds year into ModelTime.year (loop.cc), use it directly when non-zero;
  // day still uses CalendarOf's folded value (ModelTime.day stays unwrapped so grid/iter remain untouched);
  // falls back to recomputing year when ModelTime.year==0 from legacy hand-constructed unit tests (unchanged behavior).
  const CalendarState cal =
      CalendarOf(CalendarState{notes.start_year, notes.start.day}, when.day,
                 notes.calendar_advance != 0);
  const int year = when.year != 0 ? when.year : cal.year;
  const int day = cal.day;
  const int iter = static_cast<int>(when.Seconds() / notes.step_seconds);
  const double ut = when.hour + when.minute / 60.0 + when.second / 3600.0;
  const int step = notes.step_seconds;
  const int advance = notes.calendar_advance != 0 ? 1 : 0;
  int tasks = 1;
  MPI_Comm_size(ModelComm(), &tasks);
  const int mage = notes.coupled_mage;
  if (nc_put_var1_double(ncid, time_var, &record, &time_value) != NC_NOERR ||
      nc_put_var1_int(ncid, year_var, &record, &year) != NC_NOERR ||
      nc_put_var1_int(ncid, day_var, &record, &day) != NC_NOERR ||
      nc_put_var1_int(ncid, iter_var, &record, &iter) != NC_NOERR ||
      nc_put_var1_double(ncid, ut_var, &record, &ut) != NC_NOERR ||
      nc_put_var_int(ncid, step_var, &step) != NC_NOERR ||
      nc_put_var1_int(ncid, cal_var, &record, &advance) != NC_NOERR ||
      nc_put_var1_int(ncid, ntask_var, &record, &tasks) != NC_NOERR ||
      nc_put_var1_int(ncid, mage_var, &record, &mage) != NC_NOERR) {
    return "写出时钟变量失败";
  }

  char stamp[24];
  std::memset(stamp, ' ', sizeof(stamp));
  const std::string written = WriteStamp();
  std::memcpy(stamp, written.data(), written.size());
  int date_var = -1;
  const size_t date_start[2] = {record, 0};
  const size_t date_count[2] = {1, 24};
  if (nc_inq_varid(ncid, "write_date", &date_var) != NC_NOERR ||
      nc_put_vara_text(ncid, date_var, date_start, date_count, stamp) !=
          NC_NOERR) {
    return "写出 write_date 失败";
  }

  struct Scalar {
    const char* name;
    double HistoryNotes::* value;
  };
  const Scalar scalars[] = {
      {"f107d", &HistoryNotes::f107},
      {"f107a", &HistoryNotes::f107a},
      {"hpower", &HistoryNotes::hpower},
      {"ctpoten", &HistoryNotes::ctpoten},
      {"Kp", &HistoryNotes::kp},
      {"bximf", &HistoryNotes::bximf},
      {"byimf", &HistoryNotes::byimf},
      {"bzimf", &HistoryNotes::bzimf},
      {"swvel", &HistoryNotes::swvel},
      {"swden", &HistoryNotes::swden},
      {"al", &HistoryNotes::al},
      {"colfac", &HistoryNotes::colfac},
      {"joulefac", &HistoryNotes::joulefac},
  };
  for (const Scalar& scalar : scalars) {
    int var = -1;
    const double value = notes.*(scalar.value);
    if (nc_inq_varid(ncid, scalar.name, &var) != NC_NOERR ||
        nc_put_var1_double(ncid, var, &record, &value) != NC_NOERR) {
      return std::string("写出 ") + scalar.name + " 失败";
    }
  }
  for (const TimeScalar& scalar : kAuroraScalars) {
    int var = -1;
    const double value = notes.*(scalar.value);
    if (nc_inq_varid(ncid, scalar.name, &var) != NC_NOERR ||
        nc_put_var1_double(ncid, var, &record, &value) != NC_NOERR) {
      return std::string("写出 ") + scalar.name + " 失败";
    }
  }
  for (const ConstantScalar& scalar : kConstantScalars) {
    int var = -1;
    const double value = notes.*(scalar.value);
    if (nc_inq_varid(ncid, scalar.name, &var) != NC_NOERR ||
        nc_put_var_double(ncid, var, &value) != NC_NOERR) {
      return std::string("写出 ") + scalar.name + " 失败";
    }
  }
  for (const FileVar& file : kFileVars) {
    int var = -1;
    if (nc_inq_varid(ncid, file.name, &var) != NC_NOERR) {
      return std::string("历史文件里没有 ") + file.name;
    }
    if (std::string error =
            PutFileName(ncid, var, record, notes.files.*(file.value));
        !error.empty()) {
      return error;
    }
  }
  const size_t tide_start[2] = {record, 0};
  const size_t dtide_count[2] = {1, 2};
  const size_t sdtide_count[2] = {1, 10};
  int dtide_var = -1;
  int sdtide_var = -1;
  if (nc_inq_varid(ncid, "dtide", &dtide_var) != NC_NOERR ||
      nc_inq_varid(ncid, "sdtide", &sdtide_var) != NC_NOERR ||
      nc_put_vara_double(ncid, dtide_var, tide_start, dtide_count,
                         notes.dtide.data()) != NC_NOERR ||
      nc_put_vara_double(ncid, sdtide_var, tide_start, sdtide_count,
                         notes.sdtide.data()) != NC_NOERR) {
    return "写出 dtide/sdtide 失败";
  }
  return UpdateContents(ncid, record);
}

}  // namespace tiegcm