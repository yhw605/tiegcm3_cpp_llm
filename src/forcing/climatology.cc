#include "climatology.h"

#include <netcdf.h>

#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>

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

int DaysInYear(int year) { return year % 4 == 0 ? 366 : 365; }

double YearFraction(int year, int day, int hour, int minute, int second) {
  const double ndays = static_cast<double>(DaysInYear(year));
  const double frac = (day - 1) + hour / 24.0 + minute / (24.0 * 60.0) +
                      static_cast<double>(second) / 86400.0;
  return year + frac / ndays;
}

// finterp1 from saber_tidi.F. Numerator and denominator are equal, so the result is simply f1.
double Finterp1(double f0, double f1, double frac0, double frac1) {
  return f0 + (f1 - f0) * ((frac1 - frac0) / (frac1 - frac0));
}

int LastBracket(const std::vector<double>& y, double target) {
  int pair = -1;
  for (int i = 0; i + 1 < static_cast<int>(y.size()); ++i) {
    if (y[static_cast<std::size_t>(i)] <= target &&
        target <= y[static_cast<std::size_t>(i) + 1]) {
      pair = i;
    }
  }
  return pair;
}

std::expected<int, std::string> DimLength(int ncid, const char* name) {
  int dim_id = 0;
  std::size_t length = 0;
  if (nc_inq_dimid(ncid, name, &dim_id) != NC_NOERR ||
      nc_inq_dimlen(ncid, dim_id, &length) != NC_NOERR) {
    return std::unexpected(std::string("下边界气候态缺少维度 ") + name);
  }
  return static_cast<int>(length);
}

std::expected<std::vector<double>, std::string> ReadSeries(int ncid,
                                                           const char* name,
                                                           int n) {
  int var_id = 0;
  if (nc_inq_varid(ncid, name, &var_id) != NC_NOERR) {
    return std::unexpected(std::string("下边界气候态缺少变量 ") + name);
  }
  std::vector<double> out(static_cast<std::size_t>(n));
  if (nc_get_var_double(ncid, var_id, out.data()) != NC_NOERR) {
    return std::unexpected(std::string("无法读取 ") + name);
  }
  return out;
}

std::string AttributeText(int ncid, int var_id, const char* name) {
  std::size_t len = 0;
  if (nc_inq_attlen(ncid, var_id, name, &len) != NC_NOERR || len == 0) {
    return {};
  }
  std::string text(len, '\0');
  if (nc_get_att_text(ncid, var_id, name, text.data()) != NC_NOERR) {
    return {};
  }
  while (!text.empty() && (text.back() == '\0' || text.back() == ' ')) {
    text.pop_back();
  }
  return text;
}

std::optional<double> MissingValue(int ncid, int var_id) {
  double value = 0.0;
  if (nc_get_att_double(ncid, var_id, "missing_data", &value) != NC_NOERR) {
    return std::nullopt;
  }
  return value;
}

struct Volume {
  int nlon = 0;
  int nlat = 0;
  int ntime = 0;
  std::vector<double> values;
};

// Pack into (time, lat, lon) with longitude-fastest, regardless of file dimension order.
std::expected<Volume, std::string> ReadVolume(int ncid, const char* name,
                                              int nlon, int nlat, int ntime) {
  int var_id = 0;
  if (nc_inq_varid(ncid, name, &var_id) != NC_NOERR) {
    return std::unexpected(std::string("下边界气候态缺少变量 ") + name);
  }
  int ndims = 0;
  int dim_ids[8] = {};
  if (nc_inq_varndims(ncid, var_id, &ndims) != NC_NOERR || ndims != 3 ||
      nc_inq_vardimid(ncid, var_id, dim_ids) != NC_NOERR) {
    return std::unexpected(std::string(name) + " 必须是三维");
  }
  int lon_id = 0;
  int lat_id = 0;
  int time_id = 0;
  if (nc_inq_dimid(ncid, "lon", &lon_id) != NC_NOERR ||
      nc_inq_dimid(ncid, "lat", &lat_id) != NC_NOERR ||
      nc_inq_dimid(ncid, "time", &time_id) != NC_NOERR) {
    return std::unexpected(std::string(name) + " 的维度名必须是 lon/lat/time");
  }
  int axis[3] = {-1, -1, -1};
  for (int d = 0; d < 3; ++d) {
    if (dim_ids[d] == lon_id) axis[0] = d;
    if (dim_ids[d] == lat_id) axis[1] = d;
    if (dim_ids[d] == time_id) axis[2] = d;
  }
  if (axis[0] < 0 || axis[1] < 0 || axis[2] < 0) {
    return std::unexpected(std::string(name) + " 的维度名必须是 lon/lat/time");
  }
  const int length[3] = {nlon, nlat, ntime};
  std::size_t stride[3] = {};
  std::size_t step = 1;
  for (int d = 2; d >= 0; --d) {
    int which = -1;
    for (int a = 0; a < 3; ++a) {
      if (axis[a] == d) which = a;
    }
    stride[which] = step;
    step *= static_cast<std::size_t>(length[which]);
  }
  std::vector<double> raw(static_cast<std::size_t>(nlon) * nlat * ntime);
  if (nc_get_var_double(ncid, var_id, raw.data()) != NC_NOERR) {
    return std::unexpected(std::string("无法读取 ") + name);
  }
  Volume out;
  out.nlon = nlon;
  out.nlat = nlat;
  out.ntime = ntime;
  out.values.resize(raw.size());
  for (int t = 0; t < ntime; ++t) {
    for (int j = 0; j < nlat; ++j) {
      for (int i = 0; i < nlon; ++i) {
        const std::size_t src = static_cast<std::size_t>(i) * stride[0] +
                                static_cast<std::size_t>(j) * stride[1] +
                                static_cast<std::size_t>(t) * stride[2];
        out.values[(static_cast<std::size_t>(t) * nlat + j) * nlon + i] =
            raw[src];
      }
    }
  }
  return out;
}

bool HasMissing(const std::vector<double>& values, double missing) {
  for (double value : values) {
    if (value == missing) return true;
  }
  return false;
}

struct Window {
  std::vector<double> yfrac;
  int begin = 0;
  int count = 0;
};

std::expected<Window, std::string> SelectWindow(int ncid, int year,
                                                ModelTime start,
                                                ModelTime stop) {
  auto ntime = DimLength(ncid, "time");
  if (!ntime) return std::unexpected(ntime.error());
  if (*ntime < 2) {
    return std::unexpected("下边界气候态至少要两个时刻");
  }
  auto years = ReadSeries(ncid, "year", *ntime);
  if (!years) return std::unexpected(years.error());
  auto days = ReadSeries(ncid, "day", *ntime);
  if (!days) return std::unexpected(days.error());
  auto hours = ReadSeries(ncid, "hour", *ntime);
  if (!hours) return std::unexpected(hours.error());
  Window out;
  out.yfrac.resize(static_cast<std::size_t>(*ntime));
  for (int t = 0; t < *ntime; ++t) {
    out.yfrac[static_cast<std::size_t>(t)] = YearFraction(
        static_cast<int>(years->at(t)), static_cast<int>(days->at(t)),
        static_cast<int>(hours->at(t)), 0, 0);
  }
  const double y0 =
      YearFraction(year, start.day, start.hour, start.minute, start.second);
  const double y1 =
      YearFraction(year, stop.day, stop.hour, stop.minute, stop.second);
  const int left = LastBracket(out.yfrac, y0);
  const int right_pair = LastBracket(out.yfrac, y1);
  if (left < 0 || right_pair < 0) {
    return std::unexpected("下边界气候态盖不住这次积分的起止时间");
  }
  out.begin = left;
  out.count = right_pair + 1 - left + 1;
  out.yfrac = std::vector<double>(out.yfrac.begin() + left,
                                  out.yfrac.begin() + left + out.count);
  return out;
}

std::vector<double> Slice(const std::vector<double>& packed, int nlon, int nlat,
                          int begin, int count) {
  const std::size_t plane = static_cast<std::size_t>(nlon) * nlat;
  return std::vector<double>(packed.begin() + begin * plane,
                             packed.begin() + (begin + count) * plane);
}

std::expected<GswmModelField, std::string> Place(
    int nlon, int nlat, const std::vector<double>& yfrac,
    const std::vector<double>& temperature, const std::vector<double>& zonal,
    const std::vector<double>& meridional, const std::vector<double>& height,
    int year, ModelTime time) {
  if (yfrac.size() < 2) {
    return std::unexpected("下边界气候态没有可用的时间段");
  }
  const double target =
      YearFraction(year, time.day, time.hour, time.minute, time.second);
  const int pair = LastBracket(yfrac, target);
  if (pair < 0) {
    return std::unexpected("下边界气候态盖不住当前模式时间");
  }
  const double y0 = yfrac[static_cast<std::size_t>(pair)];
  const double y1 = yfrac[static_cast<std::size_t>(pair) + 1];
  const std::size_t plane = static_cast<std::size_t>(nlon) * nlat;
  const std::size_t i0 = static_cast<std::size_t>(pair) * plane;
  const std::size_t i1 = i0 + plane;
  GswmSample sample;
  sample.nlon = nlon;
  sample.nlat = nlat;
  sample.tn.resize(plane);
  sample.un.resize(plane);
  sample.vn.resize(plane);
  sample.z.resize(plane);
  for (std::size_t p = 0; p < plane; ++p) {
    sample.tn[p] = Finterp1(temperature[i0 + p], temperature[i1 + p], y0, y1);
    sample.un[p] = Finterp1(zonal[i0 + p], zonal[i1 + p], y0, y1);
    sample.vn[p] = Finterp1(meridional[i0 + p], meridional[i1 + p], y0, y1);
    sample.z[p] = Finterp1(height[i0 + p], height[i1 + p], y0, y1);
  }
  return PlaceGswmOnModelGrid(sample);
}

}  // namespace

std::expected<SaberSeries, std::string> SaberSeries::Load(
    const std::filesystem::path& path, int expect_nlon, int expect_nlat,
    int year, ModelTime start, ModelTime stop) {
  NcFile file(path);
  if (file.id < 0) {
    return std::unexpected("无法打开 SABER 文件 " + path.string());
  }
  auto nlon = DimLength(file.id, "lon");
  if (!nlon) return std::unexpected(nlon.error());
  auto nlat = DimLength(file.id, "lat");
  if (!nlat) return std::unexpected(nlat.error());
  auto ntime = DimLength(file.id, "time");
  if (!ntime) return std::unexpected(ntime.error());
  if ((expect_nlon > 0 && *nlon != expect_nlon) ||
      (expect_nlat > 0 && *nlat != expect_nlat)) {
    return std::unexpected("SABER 经纬格点数与模式网格不一致");
  }
  auto window = SelectWindow(file.id, year, start, stop);
  if (!window) return std::unexpected(window.error());
  auto temperature = ReadVolume(file.id, "T", *nlon, *nlat, *ntime);
  if (!temperature) return std::unexpected(temperature.error());
  auto height = ReadVolume(file.id, "Z", *nlon, *nlat, *ntime);
  if (!height) return std::unexpected(height.error());
  int temp_id = 0;
  int height_id = 0;
  nc_inq_varid(file.id, "T", &temp_id);
  nc_inq_varid(file.id, "Z", &height_id);
  if (auto missing = MissingValue(file.id, temp_id);
      missing && HasMissing(temperature->values, *missing)) {
    return std::unexpected("SABER 的 T 含缺测");
  }
  if (auto missing = MissingValue(file.id, height_id);
      missing && HasMissing(height->values, *missing)) {
    return std::unexpected("SABER 的 Z 含缺测");
  }
  const std::string z_units = AttributeText(file.id, height_id, "units");
  if (z_units.size() >= 2 && z_units[0] == 'k' && z_units[1] == 'm') {
    for (double& value : height->values) value *= 1.0e5;
  }
  SaberSeries out;
  out.nlon = *nlon;
  out.nlat = *nlat;
  out.yfrac = std::move(window->yfrac);
  out.temperature =
      Slice(temperature->values, *nlon, *nlat, window->begin, window->count);
  out.height =
      Slice(height->values, *nlon, *nlat, window->begin, window->count);
  return out;
}

std::expected<GswmModelField, std::string> SaberSeries::At(
    int year, ModelTime time) const {
  const std::size_t plane = static_cast<std::size_t>(nlon) * nlat;
  const std::vector<double> zero(yfrac.size() * plane, 0.0);
  return Place(nlon, nlat, yfrac, temperature, zero, zero, height, year, time);
}

std::expected<TidiSeries, std::string> TidiSeries::Load(
    const std::filesystem::path& path, int expect_nlon, int expect_nlat,
    int year, ModelTime start, ModelTime stop) {
  NcFile file(path);
  if (file.id < 0) {
    return std::unexpected("无法打开 TIDI 文件 " + path.string());
  }
  auto nlon = DimLength(file.id, "lon");
  if (!nlon) return std::unexpected(nlon.error());
  auto nlat = DimLength(file.id, "lat");
  if (!nlat) return std::unexpected(nlat.error());
  auto ntime = DimLength(file.id, "time");
  if (!ntime) return std::unexpected(ntime.error());
  if ((expect_nlon > 0 && *nlon != expect_nlon) ||
      (expect_nlat > 0 && *nlat != expect_nlat)) {
    return std::unexpected("TIDI 经纬格点数与模式网格不一致");
  }
  auto window = SelectWindow(file.id, year, start, stop);
  if (!window) return std::unexpected(window.error());
  auto zonal = ReadVolume(file.id, "U", *nlon, *nlat, *ntime);
  if (!zonal) return std::unexpected(zonal.error());
  auto meridional = ReadVolume(file.id, "V", *nlon, *nlat, *ntime);
  if (!meridional) return std::unexpected(meridional.error());
  int zonal_id = 0;
  int meridional_id = 0;
  nc_inq_varid(file.id, "U", &zonal_id);
  nc_inq_varid(file.id, "V", &meridional_id);
  if (auto missing = MissingValue(file.id, meridional_id);
      missing && HasMissing(meridional->values, *missing)) {
    return std::unexpected("TIDI 的 V 含缺测");
  }
  const auto scale_wind = [](int ncid, int var_id,
                             std::vector<double>* values) {
    const std::string units = AttributeText(ncid, var_id, "units");
    if (units.size() >= 3 && units.compare(0, 3, "m/s") == 0) {
      for (double& value : *values) value *= 100.0;
    }
  };
  scale_wind(file.id, zonal_id, &zonal->values);
  scale_wind(file.id, meridional_id, &meridional->values);
  TidiSeries out;
  out.nlon = *nlon;
  out.nlat = *nlat;
  out.yfrac = std::move(window->yfrac);
  out.zonal = Slice(zonal->values, *nlon, *nlat, window->begin, window->count);
  out.meridional =
      Slice(meridional->values, *nlon, *nlat, window->begin, window->count);
  return out;
}

std::expected<GswmModelField, std::string> TidiSeries::At(
    int year, ModelTime time) const {
  const std::size_t plane = static_cast<std::size_t>(nlon) * nlat;
  const std::vector<double> zero(yfrac.size() * plane, 0.0);
  return Place(nlon, nlat, yfrac, zero, zonal, meridional, zero, year, time);
}

std::expected<void, std::string> AddLowerBoundary(const GswmModelField& field,
                                                  LowerBoundary* boundary) {
  if (boundary == nullptr) {
    return std::unexpected("AddLowerBoundary: 下边界为空");
  }
  const std::size_t n =
      static_cast<std::size_t>(boundary->nlonp4) * boundary->nlat;
  if (field.nlonp4 != boundary->nlonp4 || field.nlat != boundary->nlat ||
      field.tn.size() != n || field.un.size() != n || field.vn.size() != n ||
      field.z.size() != n || boundary->tn.size() != n) {
    return std::unexpected("气候态场与下边界尺寸不符");
  }
  for (std::size_t t = 0; t < n; ++t) {
    boundary->tn[t] += field.tn[t];
    boundary->un[t] += field.un[t];
    boundary->vn[t] += field.vn[t];
    boundary->z[t] += field.z[t];
  }
  return {};
}

}  // namespace tiegcm
