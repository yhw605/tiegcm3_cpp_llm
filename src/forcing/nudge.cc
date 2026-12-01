#include "nudge.h"

#include <netcdf.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace tiegcm {
namespace {

constexpr int kMissing = 999;
constexpr double kClose = 1.0e-9;
constexpr const char* kLowerNames[] = {"TN", "UN", "VN", "Z"};

bool IsClose(double a, double b) {
  const double d = std::abs(a - b);
  return d < kClose || (d < kClose * std::abs(a) && d < kClose * std::abs(b));
}

bool IsLeap(int year) {
  return year % 400 == 0 || (year % 4 == 0 && year % 100 != 0);
}

int ToDoy(int year, int month, int day) {
  int days[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  if (IsLeap(year)) days[1] = 29;
  int doy = 0;
  for (int month_index = 1; month_index < month; ++month_index) {
    doy += days[month_index - 1];
  }
  return doy + day;
}

int ToDatenum(int year, int day) {
  int datenum = 0;
  for (int yr = 1970; yr < year; ++yr) {
    datenum += IsLeap(yr) ? 366 : 365;
  }
  return datenum + day;
}

bool MidpointOf(std::string_view name, bool* midpoint) {
  struct Item {
    const char* name;
    bool midpoint;
  };
  constexpr Item kItems[] = {
      {"TN", true},       {"UN", true},     {"VN", true},     {"O2", true},
      {"O1", true},       {"HE", true},     {"OP", true},     {"N2D", true},
      {"N4S", true},      {"NO", true},     {"AR", true},     {"TI", true},
      {"TE", true},       {"NE", false},    {"OMEGA", false}, {"O2P", true},
      {"Z", false},       {"POTEN", false}, {"TN_NM", true},  {"UN_NM", true},
      {"VN_NM", true},    {"O2_NM", true},  {"O1_NM", true},  {"HE_NM", true},
      {"OP_NM", true},    {"N2D_NM", true}, {"N4S_NM", true}, {"NO_NM", true},
      {"AR_NM", true},    {"MBAR", true},   {"BARM", false},  {"XNMBAR", true},
      {"XNMBARI", false}, {"SCHT", true},   {"SCHTI", false}, {"VC", true},
  };
  for (const Item& item : kItems) {
    if (name == item.name) {
      *midpoint = item.midpoint;
      return true;
    }
  }
  return false;
}

int LowerIndex(std::string_view name) {
  for (int index = 0; index < 4; ++index) {
    if (name == kLowerNames[index]) return index;
  }
  return -1;
}

int FindIndex(const std::vector<double>& xp, double x0) {
  const int nx = static_cast<int>(xp.size());
  if (x0 < xp.front()) return 0;
  if (x0 >= xp.back()) return nx;
  int i0 = 1;
  int i1 = nx;
  while (i0 + 1 < i1) {
    const int i = (i0 + i1) / 2;
    if (xp[static_cast<std::size_t>(i - 1)] <= x0) {
      i0 = i;
    } else {
      i1 = i;
    }
  }
  return (i0 + i1) / 2;
}

std::vector<double> Interp1d(const std::vector<double>& x,
                             const std::vector<double>& xp,
                             const std::vector<double>& fp) {
  const int nxp = static_cast<int>(xp.size());
  std::vector<double> out(x.size());
  for (std::size_t n = 0; n < x.size(); ++n) {
    int i0 = FindIndex(xp, x[n]);
    int i1 = i0 + 1;
    if (i0 <= 0) {
      i0 = 1;
      i1 = 2;
    }
    if (i1 >= nxp + 1) {
      i0 = nxp - 1;
      i1 = nxp;
    }
    const double x0 = xp[static_cast<std::size_t>(i0 - 1)];
    const double x1 = xp[static_cast<std::size_t>(i1 - 1)];
    const double f0 = fp[static_cast<std::size_t>(i0 - 1)];
    const double f1 = fp[static_cast<std::size_t>(i1 - 1)];
    out[n] = ((x1 - x[n]) * f0 + (x[n] - x0) * f1) / (x1 - x0);
  }
  return out;
}

// fp is indexed (iz, ix, iy) with iz fastest. Returns f(i, j) over output z levels (k fastest, i next).
std::vector<double> Interp3d(const std::vector<double>& z,
                             const std::vector<double>& x,
                             const std::vector<double>& y,
                             const std::vector<double>& zp,
                             const std::vector<double>& xp,
                             const std::vector<double>& yp,
                             const std::vector<double>& fp) {
  const int nzp = static_cast<int>(zp.size());
  const int nxp = static_cast<int>(xp.size());
  const int nyp = static_cast<int>(yp.size());
  const int nx = static_cast<int>(x.size());
  const int ny = static_cast<int>(y.size());
  std::vector<double> aux(static_cast<std::size_t>(nzp * nx * ny));
  for (int iz = 0; iz < nzp; ++iz) {
    std::vector<double> plane(static_cast<std::size_t>(nxp * nyp));
    for (int iy = 0; iy < nyp; ++iy) {
      for (int ix = 0; ix < nxp; ++ix) {
        plane[static_cast<std::size_t>(iy * nxp + ix)] =
            fp[static_cast<std::size_t>((iy * nxp + ix) * nzp + iz)];
      }
    }
    std::vector<double> row(static_cast<std::size_t>(nxp * ny));
    for (int ix = 0; ix < nxp; ++ix) {
      std::vector<double> src(static_cast<std::size_t>(nyp));
      for (int iy = 0; iy < nyp; ++iy) {
        src[static_cast<std::size_t>(iy)] =
            plane[static_cast<std::size_t>(iy * nxp + ix)];
      }
      const std::vector<double> along = Interp1d(y, yp, src);
      for (int j = 0; j < ny; ++j) {
        row[static_cast<std::size_t>(j * nxp + ix)] =
            along[static_cast<std::size_t>(j)];
      }
    }
    for (int j = 0; j < ny; ++j) {
      std::vector<double> src(static_cast<std::size_t>(nxp));
      for (int ix = 0; ix < nxp; ++ix) {
        src[static_cast<std::size_t>(ix)] =
            row[static_cast<std::size_t>(j * nxp + ix)];
      }
      const std::vector<double> along = Interp1d(x, xp, src);
      for (int i = 0; i < nx; ++i) {
        aux[static_cast<std::size_t>((j * nx + i) * nzp + iz)] =
            along[static_cast<std::size_t>(i)];
      }
    }
  }
  std::vector<double> out(static_cast<std::size_t>(z.size() * nx * ny));
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      std::vector<double> src(static_cast<std::size_t>(nzp));
      for (int iz = 0; iz < nzp; ++iz) {
        src[static_cast<std::size_t>(iz)] =
            aux[static_cast<std::size_t>((j * nx + i) * nzp + iz)];
      }
      const std::vector<double> along = Interp1d(z, zp, src);
      for (std::size_t k = 0; k < z.size(); ++k) {
        out[static_cast<std::size_t>((j * nx + i) * z.size() + k)] = along[k];
      }
    }
  }
  return out;
}

std::string NcError(int status, const std::string& where) {
  return std::string(nc_strerror(status)) + " " + where;
}

}  // namespace

NudgeSession::NudgeSession(NudgeSession&& other) noexcept
    : spec_(std::move(other.spec_)),
      axes_(std::move(other.axes_)),
      files_(std::move(other.files_)),
      time_(std::move(other.time_)),
      lon_(std::move(other.lon_)),
      lat_(std::move(other.lat_)),
      lev_(std::move(other.lev_)),
      ilev_(std::move(other.ilev_)),
      midpoint_(std::move(other.midpoint_)),
      varid_(std::move(other.varid_)),
      hori_(std::move(other.hori_)),
      vert_(std::move(other.vert_)),
      lbc_(std::move(other.lbc_)),
      volume_(std::move(other.volume_)),
      nlon_(other.nlon_),
      nlat_(other.nlat_),
      nlev_(other.nlev_),
      nilev_(other.nilev_),
      maxlev_(other.maxlev_),
      latbeg_(other.latbeg_),
      latend_(other.latend_),
      lonbeg_(other.lonbeg_),
      lonend_(other.lonend_),
      offbeg_(other.offbeg_),
      offend_(other.offend_),
      lonbeg1_(other.lonbeg1_),
      lonend1_(other.lonend1_),
      wrap_(other.wrap_),
      overlap_(other.overlap_),
      ifile_(other.ifile_),
      itime_(other.itime_),
      ncid_(other.ncid_),
      prepared_(other.prepared_),
      active_(other.active_),
      prepared_sec_(other.prepared_sec_),
      fac1_(other.fac1_),
      fac2_(other.fac2_) {
  other.ncid_ = -1;
}

NudgeSession& NudgeSession::operator=(NudgeSession&& other) noexcept {
  if (this != &other) {
    Close();
    spec_ = std::move(other.spec_);
    axes_ = std::move(other.axes_);
    files_ = std::move(other.files_);
    time_ = std::move(other.time_);
    lon_ = std::move(other.lon_);
    lat_ = std::move(other.lat_);
    lev_ = std::move(other.lev_);
    ilev_ = std::move(other.ilev_);
    midpoint_ = std::move(other.midpoint_);
    varid_ = std::move(other.varid_);
    hori_ = std::move(other.hori_);
    vert_ = std::move(other.vert_);
    lbc_ = std::move(other.lbc_);
    volume_ = std::move(other.volume_);
    nlon_ = other.nlon_;
    nlat_ = other.nlat_;
    nlev_ = other.nlev_;
    nilev_ = other.nilev_;
    maxlev_ = other.maxlev_;
    latbeg_ = other.latbeg_;
    latend_ = other.latend_;
    lonbeg_ = other.lonbeg_;
    lonend_ = other.lonend_;
    offbeg_ = other.offbeg_;
    offend_ = other.offend_;
    lonbeg1_ = other.lonbeg1_;
    lonend1_ = other.lonend1_;
    wrap_ = other.wrap_;
    overlap_ = other.overlap_;
    ifile_ = other.ifile_;
    itime_ = other.itime_;
    ncid_ = other.ncid_;
    prepared_ = other.prepared_;
    active_ = other.active_;
    prepared_sec_ = other.prepared_sec_;
    fac1_ = other.fac1_;
    fac2_ = other.fac2_;
    other.ncid_ = -1;
  }
  return *this;
}

NudgeSession::~NudgeSession() { Close(); }

void NudgeSession::Close() noexcept {
  if (ncid_ >= 0) {
    nc_close(ncid_);
    ncid_ = -1;
  }
}

std::expected<NudgeSession, std::string> NudgeSession::Open(
    const NudgeSpec& spec, const NudgeAxes& axes) {
  if (spec.files.empty()) {
    return std::unexpected("nudge_ncfile 为空");
  }
  if (spec.fields.empty()) {
    return std::unexpected("nudge_flds 为空");
  }
  if (spec.delta_deg <= 0 || spec.delta_lev <= 0) {
    return std::unexpected("NUDGE_DELTA 必须为正");
  }
  if (spec.power_h <= 0 || spec.power_v <= 0) {
    return std::unexpected("NUDGE_POWER 必须为正");
  }
  if (spec.alpha < 0 || spec.sponge_deg < 0 || spec.sponge_lev < 0) {
    return std::unexpected("NUDGE_ALPHA 与 NUDGE_SPONGE 不能为负");
  }
  NudgeSession session;
  session.spec_ = spec;
  session.axes_ = axes;
  if (auto read = session.ReadMetadata(); !read)
    return std::unexpected(read.error());
  if (auto grid = session.SetupGrid(); !grid)
    return std::unexpected(grid.error());
  if (!session.overlap_) return session;
  const int ni = axes.lon1 - axes.lon0 + 1;
  const int nj = session.latend_ - session.latbeg_ + 1;
  const int nfield = static_cast<int>(spec.fields.size());
  session.lbc_.assign(static_cast<std::size_t>(2 * 4 * nj * ni), 0.0);
  if (session.maxlev_ > 0) {
    session.volume_.assign(
        static_cast<std::size_t>(2 * nfield * nj * ni * session.maxlev_), 0.0);
    session.vert_.assign(static_cast<std::size_t>(nfield * session.maxlev_),
                         0.0);
    for (int field = 0; field < nfield; ++field) {
      bool midpoint = false;
      MidpointOf(spec.fields[static_cast<std::size_t>(field)].name, &midpoint);
      for (int k = 1; k <= session.maxlev_; ++k) {
        const double zout = midpoint ? axes.zpmid[static_cast<std::size_t>(k)]
                                     : axes.zpint[static_cast<std::size_t>(k)];
        const double ratio = (zout - spec.zibot) / spec.delta_lev;
        session.vert_[static_cast<std::size_t>(field * session.maxlev_ +
                                               (k - 1))] =
            std::exp(-std::pow(ratio, spec.power_v));
      }
    }
  }
  if (auto opened = session.OpenFile(0); !opened)
    return std::unexpected(opened.error());
  if (auto left = session.ReadSlot(1, 0); !left)
    return std::unexpected(left.error());
  if (auto right = session.ReadSlot(2, 1); !right)
    return std::unexpected(right.error());
  return session;
}

std::expected<void, std::string> NudgeSession::ReadMetadata() {
  files_.resize(spec_.files.size());
  int ntime = 0;
  std::vector<std::vector<int>> dates;
  std::vector<std::vector<int>> seconds;
  std::vector<std::vector<int>> times;
  for (std::size_t file = 0; file < spec_.files.size(); ++file) {
    int ncid = -1;
    int status = nc_open(spec_.files[file].c_str(), NC_NOWRITE, &ncid);
    if (status != NC_NOERR) {
      return std::unexpected(NcError(status, spec_.files[file].string()));
    }
    auto fail = [&](int code, const std::string& where) {
      nc_close(ncid);
      return std::unexpected(NcError(code, where));
    };
    if (file == 0) {
      int dim = 0;
      if ((status = nc_inq_dimid(ncid, "lon", &dim)) != NC_NOERR)
        return fail(status, "lon");
      std::size_t len = 0;
      if ((status = nc_inq_dimlen(ncid, dim, &len)) != NC_NOERR)
        return fail(status, "lon");
      nlon_ = static_cast<int>(len);
      if ((status = nc_inq_dimid(ncid, "lat", &dim)) != NC_NOERR)
        return fail(status, "lat");
      if ((status = nc_inq_dimlen(ncid, dim, &len)) != NC_NOERR)
        return fail(status, "lat");
      nlat_ = static_cast<int>(len);
      if ((status = nc_inq_dimid(ncid, "lev", &dim)) != NC_NOERR)
        return fail(status, "lev");
      if ((status = nc_inq_dimlen(ncid, dim, &len)) != NC_NOERR)
        return fail(status, "lev");
      nlev_ = static_cast<int>(len);
      if ((status = nc_inq_dimid(ncid, "ilev", &dim)) != NC_NOERR)
        return fail(status, "ilev");
      if ((status = nc_inq_dimlen(ncid, dim, &len)) != NC_NOERR)
        return fail(status, "ilev");
      nilev_ = static_cast<int>(len);
      if (nlon_ < 2 || nlat_ < 2 || nlev_ < 2 || nilev_ < 2) {
        nc_close(ncid);
        return std::unexpected("nudge 的经纬和垂直坐标至少要有两个点");
      }
      lon_.resize(static_cast<std::size_t>(nlon_));
      lat_.resize(static_cast<std::size_t>(nlat_));
      lev_.resize(static_cast<std::size_t>(nlev_));
      ilev_.resize(static_cast<std::size_t>(nilev_));
      int var = 0;
      if ((status = nc_inq_varid(ncid, "lon", &var)) != NC_NOERR)
        return fail(status, "lon");
      if ((status = nc_get_var_double(ncid, var, lon_.data())) != NC_NOERR)
        return fail(status, "lon");
      if ((status = nc_inq_varid(ncid, "lat", &var)) != NC_NOERR)
        return fail(status, "lat");
      if ((status = nc_get_var_double(ncid, var, lat_.data())) != NC_NOERR)
        return fail(status, "lat");
      if ((status = nc_inq_varid(ncid, "lev", &var)) != NC_NOERR)
        return fail(status, "lev");
      if ((status = nc_get_var_double(ncid, var, lev_.data())) != NC_NOERR)
        return fail(status, "lev");
      if ((status = nc_inq_varid(ncid, "ilev", &var)) != NC_NOERR)
        return fail(status, "ilev");
      if ((status = nc_get_var_double(ncid, var, ilev_.data())) != NC_NOERR)
        return fail(status, "ilev");
      if (lev_.front() > spec_.zibot || lev_.back() < spec_.zibot ||
          ilev_.front() > spec_.zibot || ilev_.back() < spec_.zibot) {
        nc_close(ncid);
        return std::unexpected("nudge 的 lev 和 ilev 必须盖住模式的 zibot");
      }
      const double span_h =
          std::max(lon_.back() - lon_.front(), lat_.back() - lat_.front());
      const double span_v =
          std::max(lev_.back() - lev_.front(), ilev_.back() - ilev_.front());
      if (spec_.sponge_deg * 2 >= span_h || spec_.sponge_lev > span_v) {
        nc_close(ncid);
        return std::unexpected("NUDGE_SPONGE 超出了外部场的范围");
      }
      midpoint_.assign(spec_.fields.size(), 0);
      for (std::size_t field = 0; field < spec_.fields.size(); ++field) {
        bool midpoint = false;
        if (!MidpointOf(spec_.fields[field].name, &midpoint)) {
          nc_close(ncid);
          return std::unexpected(spec_.fields[field].name + " 不是模式场");
        }
        if (spec_.fields[field].lbc &&
            LowerIndex(spec_.fields[field].name) < 0) {
          nc_close(ncid);
          return std::unexpected(spec_.fields[field].name + " 不是下边界场");
        }
        int varid = 0;
        if ((status = nc_inq_varid(ncid, spec_.fields[field].name.c_str(),
                                   &varid)) != NC_NOERR) {
          return fail(status, spec_.fields[field].name);
        }
        int ndims = 0;
        int dimids[8] = {};
        if ((status = nc_inq_varndims(ncid, varid, &ndims)) != NC_NOERR ||
            (status = nc_inq_vardimid(ncid, varid, dimids)) != NC_NOERR) {
          return fail(status, spec_.fields[field].name);
        }
        int lon_dim = 0;
        int lat_dim = 0;
        int lev_dim = 0;
        int ilev_dim = 0;
        int time_dim = 0;
        nc_inq_dimid(ncid, "lon", &lon_dim);
        nc_inq_dimid(ncid, "lat", &lat_dim);
        nc_inq_dimid(ncid, "lev", &lev_dim);
        nc_inq_dimid(ncid, "ilev", &ilev_dim);
        nc_inq_dimid(ncid, "time", &time_dim);
        if (ndims != 4 || dimids[0] != lon_dim || dimids[1] != lat_dim ||
            dimids[3] != time_dim ||
            (dimids[2] != lev_dim && dimids[2] != ilev_dim)) {
          nc_close(ncid);
          return std::unexpected(spec_.fields[field].name +
                                 " 不是 lon/lat/lev/time 场");
        }
        midpoint_[field] = dimids[2] == lev_dim ? 1 : 0;
        (void)midpoint;
      }
    }
    int time_dim = 0;
    std::size_t nt = 0;
    if ((status = nc_inq_dimid(ncid, "time", &time_dim)) != NC_NOERR)
      return fail(status, "time");
    if ((status = nc_inq_dimlen(ncid, time_dim, &nt)) != NC_NOERR)
      return fail(status, "time");
    if (nt > 1440) {
      nc_close(ncid);
      return std::unexpected("nudge 的时间维超过 1440");
    }
    files_[file].path = spec_.files[file];
    files_[file].nt = static_cast<int>(nt);
    files_[file].t0 = ntime + 1;
    files_[file].t1 = ntime + static_cast<int>(nt);
    ntime += static_cast<int>(nt);
    if (spec_.use_refdate) {
      int var = 0;
      if ((status = nc_inq_varid(ncid, "time", &var)) != NC_NOERR)
        return fail(status, "time");
      std::vector<int> values(nt);
      if ((status = nc_get_var_int(ncid, var, values.data())) != NC_NOERR)
        return fail(status, "time");
      times.push_back(std::move(values));
    } else {
      int var = 0;
      if ((status = nc_inq_varid(ncid, "date", &var)) != NC_NOERR)
        return fail(status, "date");
      std::vector<int> ymd(nt);
      if ((status = nc_get_var_int(ncid, var, ymd.data())) != NC_NOERR)
        return fail(status, "date");
      if ((status = nc_inq_varid(ncid, "datesec", &var)) != NC_NOERR)
        return fail(status, "datesec");
      std::vector<int> sec(nt);
      if ((status = nc_get_var_int(ncid, var, sec.data())) != NC_NOERR)
        return fail(status, "datesec");
      dates.push_back(std::move(ymd));
      seconds.push_back(std::move(sec));
    }
    nc_close(ncid);
  }
  if (ntime <= 1) return std::unexpected("nudge 至少要有两个时间");
  time_.assign(static_cast<std::size_t>(ntime), 0);
  const int start = ToDatenum(spec_.start_year, spec_.start_day);
  if (spec_.use_refdate) {
    const int shift =
        (ToDatenum(spec_.ref_year, spec_.ref_doy) - start) * 86400;
    for (std::size_t file = 0; file < files_.size(); ++file) {
      for (int it = 0; it < files_[file].nt; ++it) {
        time_[static_cast<std::size_t>(files_[file].t0 - 1 + it)] =
            times[file][static_cast<std::size_t>(it)] + shift;
      }
    }
  } else {
    for (std::size_t file = 0; file < files_.size(); ++file) {
      for (int it = 0; it < files_[file].nt; ++it) {
        const int ymd = dates[file][static_cast<std::size_t>(it)];
        const int year = ymd / 10000;
        const int month = (ymd / 100) % 100;
        const int day = ymd % 100;
        time_[static_cast<std::size_t>(files_[file].t0 - 1 + it)] =
            (ToDatenum(year, ToDoy(year, month, day)) - start) * 86400 +
            seconds[file][static_cast<std::size_t>(it)];
      }
    }
  }
  return {};
}

std::expected<void, std::string> NudgeSession::SetupGrid() {
  const double dlon =
      (lon_.back() - lon_.front()) / static_cast<double>(nlon_ - 1);
  wrap_ = IsClose(lon_.front() + 360.0 - lon_.back(), dlon);
  int level = 1;
  for (; level <= axes_.nlevp1; ++level) {
    const double height =
        std::max(axes_.zpmid[static_cast<std::size_t>(level)],
                 axes_.zpint[static_cast<std::size_t>(level)]);
    if (height > spec_.zibot + spec_.sponge_lev) break;
  }
  maxlev_ = level - 1;
  latbeg_ = axes_.lat1 + 1;
  for (int lat = axes_.lat0; lat <= axes_.lat1; ++lat) {
    if (axes_.glat[static_cast<std::size_t>(lat)] >= lat_.front()) {
      latbeg_ = lat;
      break;
    }
  }
  latend_ = axes_.lat0 - 1;
  for (int lat = axes_.lat1; lat >= axes_.lat0; --lat) {
    if (axes_.glat[static_cast<std::size_t>(lat)] <= lat_.back()) {
      latend_ = lat;
      break;
    }
  }
  overlap_ = latbeg_ < latend_;
  if (!overlap_) return {};
  if (wrap_) {
    const double slon =
        axes_.glon0[static_cast<std::size_t>((axes_.lon0 + axes_.lon1) / 2)] -
        180.0;
    offbeg_ = 2;
    for (int shift = -1; shift <= 1; ++shift) {
      if (lon_.front() + shift * 360.0 <= slon &&
          slon <= lon_.back() + shift * 360.0) {
        offbeg_ = shift;
        break;
      }
    }
    double best = std::abs(lon_.front() + offbeg_ * 360.0 - slon);
    lonbeg_ = 1;
    for (int i = 2; i <= nlon_; ++i) {
      const double distance = std::abs(lon_[static_cast<std::size_t>(i - 1)] +
                                       offbeg_ * 360.0 - slon);
      if (distance < best) {
        best = distance;
        lonbeg_ = i;
      }
    }
  } else {
    bool hit = false;
    for (int i = axes_.lon0; i <= axes_.lon1 && !hit; ++i) {
      for (int shift = -1; shift <= 1; ++shift) {
        const double glon = axes_.glon0[static_cast<std::size_t>(i)];
        if (lon_.front() + shift * 360.0 <= glon &&
            glon <= lon_.back() + shift * 360.0) {
          lonbeg_ = i;
          offbeg_ = shift;
          hit = true;
          break;
        }
      }
    }
    if (!hit) {
      lonbeg_ = kMissing;
      offbeg_ = kMissing;
    }
    hit = false;
    for (int i = axes_.lon1; i >= axes_.lon0 && !hit; --i) {
      for (int shift = -1; shift <= 1; ++shift) {
        const double glon = axes_.glon0[static_cast<std::size_t>(i)];
        if (lon_.front() + shift * 360.0 <= glon &&
            glon <= lon_.back() + shift * 360.0) {
          lonend_ = i;
          offend_ = shift;
          hit = true;
          break;
        }
      }
    }
    if (!hit) {
      lonend_ = kMissing;
      offend_ = kMissing;
    }
    if (lonbeg_ < lonend_ && offbeg_ + 1 == offend_) {
      lonend1_ = lonend_;
      for (int i = lonbeg_; i <= lonend_; ++i) {
        if (axes_.glon0[static_cast<std::size_t>(i)] >
            lon_.back() + offbeg_ * 360.0) {
          lonend1_ = i - 1;
          break;
        }
      }
      lonbeg1_ = lonbeg_;
      for (int i = lonend_; i >= lonbeg_; --i) {
        if (axes_.glon0[static_cast<std::size_t>(i)] <
            lon_.front() + offend_ * 360.0) {
          lonbeg1_ = i + 1;
          break;
        }
      }
    }
  }
  const int ni = axes_.lon1 - axes_.lon0 + 1;
  const int nj = latend_ - latbeg_ + 1;
  hori_.assign(static_cast<std::size_t>(ni * nj), 0.0);
  const double left = lon_.front() + spec_.sponge_deg;
  const double right = lon_.back() - spec_.sponge_deg;
  const double south = lat_.front() + spec_.sponge_deg;
  const double north = lat_.back() - spec_.sponge_deg;
  const double dtr = 4.0 * std::atan(1.0) / 180.0;
  for (int j = latbeg_; j <= latend_; ++j) {
    const double glat = axes_.glat[static_cast<std::size_t>(j)];
    double yc = glat;
    if (glat < south) yc = south;
    if (glat > north) yc = north;
    const double latpart1 = std::pow(std::sin((yc - glat) * dtr / 2.0), 2.0);
    const double latpart2 =
        1.0 - latpart1 - std::pow(std::sin((yc + glat) * dtr / 2.0), 2.0);
    for (int i = axes_.lon0; i <= axes_.lon1; ++i) {
      const double glon = axes_.glon0[static_cast<std::size_t>(i)];
      double xc = glon;
      if (!wrap_) {
        int ls = 2;
        int rs = 2;
        for (int shift = -1; shift <= 1; ++shift) {
          if (std::abs(left + shift * 360.0 - glon) <= 180.0) {
            ls = shift;
            break;
          }
        }
        for (int shift = -1; shift <= 1; ++shift) {
          if (std::abs(right + shift * 360.0 - glon) <= 180.0) {
            rs = shift;
            break;
          }
        }
        if (glon < left + ls * 360.0) xc = left + ls * 360.0;
        if (glon > right + rs * 360.0) xc = right + rs * 360.0;
      }
      const double lonpart = std::pow(std::sin((xc - glon) * dtr / 2.0), 2.0);
      const double inside = latpart1 + latpart2 * lonpart;
      const double dist = 2.0 * std::asin(std::sqrt(std::max(0.0, inside)));
      const double ratio = dist / (spec_.delta_deg * dtr);
      hori_[static_cast<std::size_t>((j - latbeg_) * ni + (i - axes_.lon0))] =
          std::exp(-std::pow(ratio, spec_.power_h));
    }
  }
  return {};
}

std::expected<void, std::string> NudgeSession::OpenFile(int file_index) {
  Close();
  int status =
      nc_open(files_[static_cast<std::size_t>(file_index)].path.c_str(),
              NC_NOWRITE, &ncid_);
  if (status != NC_NOERR) {
    return std::unexpected(NcError(
        status, files_[static_cast<std::size_t>(file_index)].path.string()));
  }
  ifile_ = file_index;
  varid_.assign(spec_.fields.size(), -1);
  for (std::size_t field = 0; field < spec_.fields.size(); ++field) {
    int var = 0;
    status = nc_inq_varid(ncid_, spec_.fields[field].name.c_str(), &var);
    if (status != NC_NOERR) {
      return std::unexpected(NcError(status, spec_.fields[field].name));
    }
    varid_[field] = var;
  }
  return {};
}

bool NudgeSession::Overlap(int i) const {
  if (wrap_) return true;
  if (lonbeg_ < lonend_ && offbeg_ == offend_)
    return i >= lonbeg_ && i <= lonend_;
  if (lonbeg_ < lonend_ && offbeg_ + 1 == offend_) {
    return (i >= lonbeg_ && i <= lonend1_) || (i >= lonbeg1_ && i <= lonend_);
  }
  if (lonbeg_ > lonend_ && offbeg_ == offend_ + 1) {
    return (i >= lonbeg_ && i <= axes_.lon1) ||
           (i >= axes_.lon0 && i <= lonend_);
  }
  return false;
}

std::expected<void, std::string> NudgeSession::ReadSlot(int itime, int slot) {
  if (itime > files_[static_cast<std::size_t>(ifile_)].t1) {
    if (ifile_ + 1 >= static_cast<int>(files_.size())) {
      return std::unexpected("nudge 的时间超出了文件");
    }
    if (auto opened = OpenFile(ifile_ + 1); !opened) return opened;
  }
  const int ni = axes_.lon1 - axes_.lon0 + 1;
  const int nj = latend_ - latbeg_ + 1;
  const int record = itime - files_[static_cast<std::size_t>(ifile_)].t0;
  for (std::size_t field = 0; field < spec_.fields.size(); ++field) {
    const bool file_mid = midpoint_[field] != 0;
    const int nk = file_mid ? nlev_ : nilev_;
    const std::vector<double>& zin_all = file_mid ? lev_ : ilev_;
    std::vector<float> raw(static_cast<std::size_t>(nlon_ * nlat_ * nk));
    const std::size_t start[4] = {0, 0, 0, static_cast<std::size_t>(record)};
    const std::size_t count[4] = {static_cast<std::size_t>(nlon_),
                                  static_cast<std::size_t>(nlat_),
                                  static_cast<std::size_t>(nk), 1};
    const int status =
        nc_get_vara_float(ncid_, varid_[field], start, count, raw.data());
    if (status != NC_NOERR) {
      return std::unexpected(NcError(status, spec_.fields[field].name));
    }
    const int nx = wrap_ ? nlon_ + 1 : nlon_;
    std::vector<double> xp(static_cast<std::size_t>(nx));
    std::vector<double> slab(static_cast<std::size_t>(nk * nx * nlat_));
    if (wrap_) {
      for (int i = 0; i < nlon_ - lonbeg_; ++i) {
        xp[static_cast<std::size_t>(i)] =
            lon_[static_cast<std::size_t>(lonbeg_ + i)] + offbeg_ * 360.0;
      }
      for (int i = 0; i <= lonbeg_; ++i) {
        xp[static_cast<std::size_t>(nlon_ - lonbeg_ + i)] =
            lon_[static_cast<std::size_t>(i)] + 360.0 + offbeg_ * 360.0;
      }
      for (int k = 0; k < nk; ++k) {
        for (int j = 0; j < nlat_; ++j) {
          for (int i = 0; i < nlon_ - lonbeg_; ++i) {
            const int src = lonbeg_ + i;
            slab[static_cast<std::size_t>((j * nx + i) * nk + k)] =
                static_cast<double>(
                    raw[static_cast<std::size_t>((src * nlat_ + j) * nk + k)]);
          }
          for (int i = 0; i < lonbeg_; ++i) {
            const int dst = nlon_ - lonbeg_ + i;
            slab[static_cast<std::size_t>((j * nx + dst) * nk + k)] =
                static_cast<double>(
                    raw[static_cast<std::size_t>((i * nlat_ + j) * nk + k)]);
          }
          slab[static_cast<std::size_t>((j * nx + nlon_) * nk + k)] =
              slab[static_cast<std::size_t>(j * nx * nk + k)];
        }
      }
    } else {
      for (int i = 0; i < nlon_; ++i) {
        xp[static_cast<std::size_t>(i)] = lon_[static_cast<std::size_t>(i)];
      }
      for (int k = 0; k < nk; ++k) {
        for (int j = 0; j < nlat_; ++j) {
          for (int i = 0; i < nlon_; ++i) {
            slab[static_cast<std::size_t>((j * nx + i) * nk + k)] =
                static_cast<double>(
                    raw[static_cast<std::size_t>((i * nlat_ + j) * nk + k)]);
          }
        }
      }
    }
    auto scatter = [&](int i0, int i1,
                       double shift) -> std::expected<void, std::string> {
      if (i0 > i1) return {};
      std::vector<double> x(static_cast<std::size_t>(i1 - i0 + 1));
      std::vector<double> y(static_cast<std::size_t>(latend_ - latbeg_ + 1));
      for (int i = i0; i <= i1; ++i) {
        x[static_cast<std::size_t>(i - i0)] =
            axes_.glon0[static_cast<std::size_t>(i)];
      }
      for (int j = latbeg_; j <= latend_; ++j) {
        y[static_cast<std::size_t>(j - latbeg_)] =
            axes_.glat[static_cast<std::size_t>(j)];
      }
      std::vector<double> source_x = xp;
      if (!wrap_) {
        for (double& value : source_x) value += shift;
      }
      if (spec_.fields[field].lbc) {
        const int lb = LowerIndex(spec_.fields[field].name);
        std::vector<double> z{spec_.zibot};
        const std::vector<double> got =
            Interp3d(z, x, y, zin_all, source_x, lat_, slab);
        for (int j = latbeg_; j <= latend_; ++j) {
          for (int i = i0; i <= i1; ++i) {
            const std::size_t at = static_cast<std::size_t>(
                ((j - latbeg_) * (i1 - i0 + 1) + (i - i0)));
            lbc_[(((static_cast<std::size_t>(slot) * 4 + lb) * nj +
                   static_cast<std::size_t>(j - latbeg_)) *
                      ni +
                  static_cast<std::size_t>(i - axes_.lon0))] = got[at];
          }
        }
      }
      if (spec_.fields[field].volume && maxlev_ > 0) {
        bool midpoint = false;
        MidpointOf(spec_.fields[field].name, &midpoint);
        std::vector<double> z(static_cast<std::size_t>(maxlev_));
        for (int k = 1; k <= maxlev_; ++k) {
          z[static_cast<std::size_t>(k - 1)] =
              midpoint ? axes_.zpmid[static_cast<std::size_t>(k)]
                       : axes_.zpint[static_cast<std::size_t>(k)];
        }
        const std::vector<double> got =
            Interp3d(z, x, y, zin_all, source_x, lat_, slab);
        for (int j = latbeg_; j <= latend_; ++j) {
          for (int i = i0; i <= i1; ++i) {
            for (int k = 1; k <= maxlev_; ++k) {
              const std::size_t at = static_cast<std::size_t>(
                  ((j - latbeg_) * (i1 - i0 + 1) + (i - i0)) * maxlev_ +
                  (k - 1));
              volume_[((((static_cast<std::size_t>(slot) * spec_.fields.size() +
                          field) *
                             nj +
                         static_cast<std::size_t>(j - latbeg_)) *
                            ni +
                        static_cast<std::size_t>(i - axes_.lon0)) *
                       maxlev_) +
                      static_cast<std::size_t>(k - 1)] = got[at];
            }
          }
        }
      }
      return {};
    };
    if (wrap_) {
      if (auto wrote = scatter(axes_.lon0, axes_.lon1, offbeg_ * 360.0); !wrote)
        return wrote;
    } else if (lonbeg_ < lonend_ && offbeg_ == offend_) {
      if (auto wrote = scatter(lonbeg_, lonend_, offbeg_ * 360.0); !wrote)
        return wrote;
    } else if (lonbeg_ < lonend_ && offbeg_ + 1 == offend_) {
      if (auto wrote = scatter(lonbeg_, lonend1_, offbeg_ * 360.0); !wrote)
        return wrote;
      if (auto wrote = scatter(lonbeg1_, lonend_, offend_ * 360.0); !wrote)
        return wrote;
    } else if (lonbeg_ > lonend_ && offbeg_ == offend_ + 1) {
      if (auto wrote = scatter(lonbeg_, axes_.lon1, offbeg_ * 360.0); !wrote)
        return wrote;
      if (auto wrote = scatter(axes_.lon0, lonend_, offend_ * 360.0); !wrote)
        return wrote;
    }
  }
  return {};
}

std::expected<void, std::string> NudgeSession::Update(std::int64_t modelsec) {
  int increment = 0;
  const int ntime = static_cast<int>(time_.size());
  while (itime_ <= ntime - 2) {
    if (time_[static_cast<std::size_t>(itime_ - 1)] <= modelsec &&
        modelsec <= time_[static_cast<std::size_t>(itime_)]) {
      break;
    }
    ++itime_;
    ++increment;
  }
  if (increment < 1 || !overlap_) return {};
  const int ni = axes_.lon1 - axes_.lon0 + 1;
  const int nj = latend_ - latbeg_ + 1;
  const std::size_t lbc_n = static_cast<std::size_t>(4 * nj * ni);
  const std::size_t vol_n = static_cast<std::size_t>(spec_.fields.size() * nj *
                                                     ni * std::max(maxlev_, 0));
  if (increment == 1) {
    std::copy_n(lbc_.begin() + static_cast<std::ptrdiff_t>(lbc_n), lbc_n,
                lbc_.begin());
    if (vol_n > 0) {
      std::copy_n(volume_.begin() + static_cast<std::ptrdiff_t>(vol_n), vol_n,
                  volume_.begin());
    }
  } else {
    if (auto read = ReadSlot(itime_, 0); !read) return read;
  }
  return ReadSlot(itime_ + 1, 1);
}

std::expected<void, std::string> NudgeSession::Prepare(std::int64_t modelsec) {
  if (prepared_ && prepared_sec_ == modelsec) return {};
  if (overlap_ && time_[static_cast<std::size_t>(itime_)] < modelsec) {
    if (auto moved = Update(modelsec); !moved) return moved;
  }
  active_ = false;
  if (overlap_ && time_[static_cast<std::size_t>(itime_ - 1)] <= modelsec &&
      modelsec <= time_[static_cast<std::size_t>(itime_)]) {
    const double delta =
        static_cast<double>(time_[static_cast<std::size_t>(itime_)] -
                            time_[static_cast<std::size_t>(itime_ - 1)]);
    fac1_ = static_cast<double>(time_[static_cast<std::size_t>(itime_)] -
                                modelsec) /
            delta;
    fac2_ = static_cast<double>(modelsec -
                                time_[static_cast<std::size_t>(itime_ - 1)]) /
            delta;
    active_ = true;
  }
  prepared_ = true;
  prepared_sec_ = modelsec;
  return {};
}

int NudgeSession::FieldIndex(std::string_view name) const {
  for (std::size_t index = 0; index < spec_.fields.size(); ++index) {
    if (spec_.fields[index].name == name) return static_cast<int>(index);
  }
  return -1;
}

NudgeSample NudgeSession::Lower(std::string_view name, int i, int j,
                                double model) const {
  NudgeSample sample;
  sample.value = model;
  if (!active_ || j < latbeg_ || j > latend_ || !Overlap(i)) return sample;
  const int lb = LowerIndex(name);
  const int field = FieldIndex(name);
  if (lb < 0 || field < 0 ||
      !spec_.fields[static_cast<std::size_t>(field)].lbc) {
    return sample;
  }
  const int ni = axes_.lon1 - axes_.lon0 + 1;
  const int nj = latend_ - latbeg_ + 1;
  const std::size_t plane = static_cast<std::size_t>(nj * ni);
  const std::size_t at = static_cast<std::size_t>(j - latbeg_) * ni +
                         static_cast<std::size_t>(i - axes_.lon0);
  const double external =
      fac1_ * lbc_[static_cast<std::size_t>(lb) * plane + at] +
      fac2_ * lbc_[4 * plane + static_cast<std::size_t>(lb) * plane + at];
  const double weight = spec_.alpha * hori_[at];
  sample.applied = true;
  sample.value = weight * external + (1.0 - weight) * model;
  return sample;
}

NudgeSample NudgeSession::Volume(std::string_view name, int k, int i, int j,
                                 double model) const {
  NudgeSample sample;
  sample.value = model;
  if (!active_ || maxlev_ < 1 || k < 1 || k > maxlev_ || j < latbeg_ ||
      j > latend_ || !Overlap(i)) {
    return sample;
  }
  const int field = FieldIndex(name);
  if (field < 0 || !spec_.fields[static_cast<std::size_t>(field)].volume)
    return sample;
  const int ni = axes_.lon1 - axes_.lon0 + 1;
  const int nj = latend_ - latbeg_ + 1;
  const std::size_t cell = ((static_cast<std::size_t>(j - latbeg_) * ni +
                             static_cast<std::size_t>(i - axes_.lon0)) *
                            maxlev_) +
                           static_cast<std::size_t>(k - 1);
  const std::size_t block =
      static_cast<std::size_t>(spec_.fields.size() * nj * ni * maxlev_);
  const std::size_t field_block = static_cast<std::size_t>(nj * ni * maxlev_);
  const double external =
      fac1_ * volume_[static_cast<std::size_t>(field) * field_block + cell] +
      fac2_ *
          volume_[block + static_cast<std::size_t>(field) * field_block + cell];
  const double weight =
      spec_.alpha *
      hori_[static_cast<std::size_t>((j - latbeg_) * ni + (i - axes_.lon0))] *
      vert_[static_cast<std::size_t>(field * maxlev_ + (k - 1))];
  sample.applied = true;
  sample.value = weight * external + (1.0 - weight) * model;
  return sample;
}

}  // namespace tiegcm
