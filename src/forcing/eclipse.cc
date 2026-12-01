#include "eclipse.h"

#include <netcdf.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace tiegcm {
namespace {

constexpr int kElements = 28;
constexpr int kEvents = 155;
constexpr int kC2 = 315;
constexpr int kC3 = 340;
constexpr int kMaxIter = 50;
constexpr double kPi = 3.14151926;
constexpr double kDtr = kPi / 180.0;
constexpr double kRtd = 180.0 / kPi;
constexpr double kEps = 1e-6;

double FortranModulo(double value, double period) {
  const double wrapped = std::fmod(value, period);
  return wrapped < 0 ? wrapped + period : wrapped;
}

void CalculateCircumstances(const double* elements, const double* observer,
                            double* c) {
  const int type = static_cast<int>(c[0]);
  const double t = c[1];
  c[2] = ((elements[9] * t + elements[8]) * t + elements[7]) * t + elements[6];
  c[3] =
      ((elements[13] * t + elements[12]) * t + elements[11]) * t + elements[10];
  c[4] = ((elements[16] * t + elements[15]) * t + elements[14]) * kDtr;
  c[5] = std::sin(c[4]);
  c[6] = std::cos(c[4]);
  c[7] = FortranModulo((elements[19] * t + elements[18]) * t + elements[17],
                       360.0) *
         kDtr;
  // l1' / l2' use zeta from the previous pass; this pass's zeta is written after xi/eta.
  if (type == -2 || type == 0 || type == 2) {
    c[8] = (elements[22] * t + elements[21]) * t + elements[20];
    c[14] = 2 * elements[22] * t + elements[21];
    c[28] = c[8] - c[21] * elements[26];
  }
  if (type == -1 || type == 0 || type == 1) {
    c[9] = (elements[25] * t + elements[24]) * t + elements[23];
    c[15] = 2 * elements[25] * t + elements[24];
    c[29] = c[9] - c[21] * elements[27];
  }
  c[10] = (3 * elements[9] * t + 2 * elements[8]) * t + elements[7];
  c[11] = (3 * elements[13] * t + 2 * elements[12]) * t + elements[11];
  c[12] = (2 * elements[16] * t + elements[15]) * kDtr;
  c[13] = (2 * elements[19] * t + elements[18]) * kDtr;
  c[16] = c[7] + observer[1] * kDtr - elements[5] / 13713.44;
  c[17] = std::sin(c[16]);
  c[18] = std::cos(c[16]);
  c[19] = observer[5] * c[17];
  c[20] = observer[4] * c[6] - observer[5] * c[18] * c[5];
  c[21] = observer[4] * c[5] + observer[5] * c[18] * c[6];
  c[22] = c[13] * observer[5] * c[18];
  c[23] = c[13] * c[19] * c[5] - c[21] * c[12];
  c[24] = c[2] - c[19];
  c[25] = c[3] - c[20];
  c[26] = c[10] - c[22];
  c[27] = c[11] - c[23];
  c[30] = c[26] * c[26] + c[27] * c[27];
}

void Observational(const double* observer, const double* mid, double* c) {
  const int type = static_cast<int>(c[0]);
  double contact = 1;
  if (type != 0 && mid[39] == 3 && std::abs(type) == 1) contact = -1;
  c[31] = std::atan2(contact * c[24], contact * c[25]);
  const double sinlat = std::sin(observer[0] * kDtr);
  const double coslat = std::cos(observer[0] * kDtr);
  c[32] = std::asin(c[5] * sinlat + c[6] * coslat * c[18]);
  c[33] = std::asin(coslat * c[17] / std::cos(c[32]));
  if (c[20] < 0) c[33] = kPi - c[33];
  c[34] = c[31] - c[33];
  c[35] = std::atan2(-c[17] * c[6], c[5] * coslat - c[18] * sinlat * c[6]);
}

void SetMid(const double* elements, const double* observer, double* mid) {
  mid[0] = 0;
  mid[1] = 0;
  CalculateCircumstances(elements, observer, mid);
  double tmp = 1;
  for (int iter = 0; iter < kMaxIter && std::abs(tmp) > kEps; ++iter) {
    tmp = (mid[24] * mid[26] + mid[25] * mid[27]) / mid[30];
    mid[1] -= tmp;
    CalculateCircumstances(elements, observer, mid);
  }
}

void IterateC1C4(const double* elements, const double* observer, double* c) {
  CalculateCircumstances(elements, observer, c);
  const double sign = c[0] < 0 ? -1 : 1;
  double tmp = 1;
  for (int iter = 0; iter < kMaxIter && std::abs(tmp) > kEps; ++iter) {
    const double n = std::sqrt(c[30]);
    tmp = (c[26] * c[25] - c[24] * c[27]) / n / c[28];
    tmp = sign * std::sqrt(std::max(1 - tmp * tmp, 0.0)) * c[28] / n;
    tmp = (c[24] * c[26] + c[25] * c[27]) / c[30] - tmp;
    c[1] -= tmp;
    CalculateCircumstances(elements, observer, c);
  }
}

void SetC1C4(const double* elements, const double* observer, const double* mid,
             double* c1, double* c4) {
  const double n = std::sqrt(mid[30]);
  double tmp = (mid[26] * mid[25] - mid[24] * mid[27]) / n / mid[28];
  tmp = std::sqrt(std::max(1 - tmp * tmp, 0.0)) * mid[28] / n;
  c1[0] = -2;
  c4[0] = 2;
  c1[1] = mid[1] - tmp;
  c4[1] = mid[1] + tmp;
  IterateC1C4(elements, observer, c1);
  IterateC1C4(elements, observer, c4);
}

void IterateC2C3(const double* elements, const double* observer,
                 const double* mid, double* c) {
  CalculateCircumstances(elements, observer, c);
  double sign = c[0] < 0 ? -1 : 1;
  if (mid[29] < 0) sign = -sign;
  double tmp = 1;
  for (int iter = 0; iter < kMaxIter && std::abs(tmp) > kEps; ++iter) {
    const double n = std::sqrt(c[30]);
    tmp = (c[26] * c[25] - c[24] * c[27]) / n / c[29];
    tmp = sign * std::sqrt(std::max(1 - tmp * tmp, 0.0)) * c[29] / n;
    tmp = (c[24] * c[26] + c[25] * c[27]) / c[30] - tmp;
    c[1] -= tmp;
    CalculateCircumstances(elements, observer, c);
  }
}

void SetC2C3(const double* elements, const double* observer, const double* mid,
             double* c2, double* c3) {
  const double n = std::sqrt(mid[30]);
  double tmp = (mid[26] * mid[25] - mid[24] * mid[27]) / n / mid[29];
  tmp = std::sqrt(std::max(1 - tmp * tmp, 0.0)) * mid[29] / n;
  c2[0] = -1;
  c3[0] = 1;
  if (mid[29] < 0) {
    c2[1] = mid[1] + tmp;
    c3[1] = mid[1] - tmp;
  } else {
    c2[1] = mid[1] - tmp;
    c3[1] = mid[1] + tmp;
  }
  IterateC2C3(elements, observer, mid, c2);
  IterateC2C3(elements, observer, mid, c3);
}

double GetTime(const double* elements, const double* observer,
               const double* c) {
  return FortranModulo(
      c[1] + elements[1] - observer[3] - (elements[4] - 0.05) / 3600, 24);
}

double LimbSeconds(const std::vector<double>& table, double start, double p) {
  const double frac = FortranModulo(p * kRtd - start, 360.0) / 0.4;
  const int n = static_cast<int>(frac);
  if (n < 0 || n + 1 >= static_cast<int>(table.size())) return 999;
  const double f = frac - n;
  return (table[static_cast<std::size_t>(n + 1)] -
          table[static_cast<std::size_t>(n)]) *
             f +
         table[static_cast<std::size_t>(n)];
}

}  // namespace

std::expected<EclipseCatalog, std::string> EclipseCatalog::Load(
    const std::filesystem::path& path) {
  int ncid = 0;
  if (const int status = nc_open(path.c_str(), NC_NOWRITE, &ncid);
      status != NC_NOERR) {
    return std::unexpected(nc_strerror(status));
  }
  auto fail = [&](const std::string& message)
      -> std::expected<EclipseCatalog, std::string> {
    nc_close(ncid);
    return std::unexpected(message);
  };
  int event_dim = 0;
  int element_dim = 0;
  int c2_dim = 0;
  int c3_dim = 0;
  int date_id = 0;
  int eclipse_id = 0;
  int c2_id = 0;
  int c3_id = 0;
  if (nc_inq_dimid(ncid, "event", &event_dim) != NC_NOERR ||
      nc_inq_dimid(ncid, "element", &element_dim) != NC_NOERR ||
      nc_inq_dimid(ncid, "c2", &c2_dim) != NC_NOERR ||
      nc_inq_dimid(ncid, "c3", &c3_dim) != NC_NOERR ||
      nc_inq_varid(ncid, "date", &date_id) != NC_NOERR ||
      nc_inq_varid(ncid, "eclipse", &eclipse_id) != NC_NOERR ||
      nc_inq_varid(ncid, "C2limb2003May", &c2_id) != NC_NOERR ||
      nc_inq_varid(ncid, "C3limb2003May", &c3_id) != NC_NOERR) {
    return fail(path.string() + " 不是日食要素表");
  }
  std::size_t n_event = 0;
  std::size_t n_element = 0;
  std::size_t n_c2 = 0;
  std::size_t n_c3 = 0;
  nc_inq_dimlen(ncid, event_dim, &n_event);
  nc_inq_dimlen(ncid, element_dim, &n_element);
  nc_inq_dimlen(ncid, c2_dim, &n_c2);
  nc_inq_dimlen(ncid, c3_dim, &n_c3);
  if (n_event != kEvents || n_element != kElements || n_c2 != kC2 ||
      n_c3 != kC3) {
    return fail(path.string() + " 的日食要素维度不对");
  }
  std::vector<int> date(3 * n_event);
  std::vector<double> eclipse(n_element * n_event);
  EclipseCatalog catalog;
  catalog.c2_limb_.assign(kC2, 0);
  catalog.c3_limb_.assign(kC3, 0);
  const int read = nc_get_var_int(ncid, date_id, date.data()) |
                   nc_get_var_double(ncid, eclipse_id, eclipse.data()) |
                   nc_get_var_double(ncid, c2_id, catalog.c2_limb_.data()) |
                   nc_get_var_double(ncid, c3_id, catalog.c3_limb_.data());
  nc_close(ncid);
  if (read != NC_NOERR) return std::unexpected(nc_strerror(read));
  catalog.events_.resize(n_event);
  for (std::size_t event = 0; event < n_event; ++event) {
    catalog.events_[event].year = date[event];
    catalog.events_[event].month = date[n_event + event];
    catalog.events_[event].day = date[2 * n_event + event];
    for (int element = 0; element < kElements; ++element) {
      catalog.events_[event].elements[element] =
          eclipse[static_cast<std::size_t>(element) * n_event + event];
    }
  }
  return catalog;
}

void EclipseCatalog::Select(int year, int month, int day) {
  year_ = year;
  month_ = month;
  day_ = day;
  has_eclipse_ = false;
  for (const Event& event : events_) {
    if (event.year == year && event.month == month && event.day == day) {
      std::copy(std::begin(event.elements), std::end(event.elements),
                std::begin(elements_));
      has_eclipse_ = true;
      return;
    }
  }
}

EclipseMask EclipseCatalog::Mask(double latitude_deg, double longitude_deg,
                                 double height_km, double ut_hours,
                                 double slt_hours) {
  EclipseMask mask;
  if (!has_eclipse_) return mask;
  constexpr double kAspect = 0.99664719;
  constexpr double kRadiusM = 6378140;
  observer_[0] = latitude_deg;
  observer_[1] = longitude_deg;
  observer_[2] = height_km * 1e3;
  observer_[3] = 0;
  const double latr = latitude_deg * kDtr;
  const double reduced = std::atan(kAspect * std::tan(latr));
  observer_[4] =
      kAspect * std::sin(reduced) + observer_[2] / kRadiusM * std::sin(latr);
  observer_[5] = std::cos(reduced) + observer_[2] / kRadiusM * std::cos(latr);

  SetMid(elements_, observer_, mid_);
  Observational(observer_, mid_, mid_);
  mid_[36] = std::sqrt(mid_[24] * mid_[24] + mid_[25] * mid_[25]);
  mid_[37] = (mid_[28] - mid_[36]) / (mid_[28] + mid_[29]);
  mid_[38] = (mid_[28] - mid_[29]) / (mid_[28] + mid_[29]);
  if (mid_[37] > 0) {
    SetC1C4(elements_, observer_, mid_, c1_, c4_);
    if (mid_[36] < mid_[29] || mid_[36] < -mid_[29]) {
      SetC2C3(elements_, observer_, mid_, c2_, c3_);
      mid_[39] = mid_[29] < 0 ? 3 : 2;
      Observational(observer_, mid_, c2_);
      Observational(observer_, mid_, c3_);
      if (year_ == 2003 && month_ == 5 && day_ == 31) {
        c2_[36] = LimbSeconds(c2_limb_, 197.37, c2_[31]);
        c3_[36] = LimbSeconds(c3_limb_, 353.37, c3_[31]);
        if (c2_[36] < 990) c2_[1] += c2_[36] / 3600;
        if (c3_[36] < 990) c3_[1] += c3_[36] / 3600;
      } else {
        c2_[36] = 999.9;
        c3_[36] = 999.9;
      }
    } else {
      mid_[39] = 1;
    }
    Observational(observer_, mid_, c1_);
    Observational(observer_, mid_, c4_);
  } else {
    mid_[39] = 0;
  }

  const double t1 = GetTime(elements_, observer_, c1_);
  const double t4 = GetTime(elements_, observer_, c4_);
  const double tm = GetTime(elements_, observer_, mid_);
  const double shift = observer_[1] / 15;
  const double t1_slt = FortranModulo(t1 + shift, 24);
  const double t4_slt = FortranModulo(t4 + shift, 24);
  constexpr double kR = 0.5;
  const double magnitude_mid = std::floor(100000.0 * mid_[37] + 0.5) / 100000.0;
  const double diameter =
      std::sqrt(4 * magnitude_mid * kR - magnitude_mid * magnitude_mid);
  const double d1 = ut_hours <= tm ? (tm - ut_hours) / (tm - t1) * diameter
                                   : (tm - ut_hours) / (tm - t4) * diameter;
  const double s1 =
      std::sqrt(d1 * d1 + (2 * kR - magnitude_mid) * (2 * kR - magnitude_mid));
  mask.magnitude = 2 * kR - s1;
  const bool outside =
      (t1_slt < t4_slt && (slt_hours < t1_slt || slt_hours > t4_slt)) ||
      (t1_slt >= t4_slt && slt_hours > t4_slt && slt_hours < t1_slt);
  if (mid_[39] == 0 || outside) mask.magnitude = 0;

  constexpr double kRp = 1;
  constexpr double kRc = 2.1;
  const double sp0 = kPi * kRp * kRp;
  const double sc0 = kPi * (kRc * kRc - kRp * kRp);
  const double dl = 2 - mask.magnitude * 2;
  double exposed = 0;
  double a1 = 0;
  if (dl <= kRc - kRp) {
    exposed = 2 * kRp * kRp * std::acos(dl / 2 / kRp) -
              dl * std::sqrt(kRp * kRp - dl * dl / 4);
  } else if (dl < 2 * kRp) {
    exposed = 2 * kRp * kRp * std::acos(dl / 2 / kRp) -
              dl * std::sqrt(kRp * kRp - dl * dl / 4);
    const double xd = (kRc * kRc - kRp * kRp + dl * dl) / 2 / dl;
    const double a2 =
        kRc * kRc * std::acos(xd / kRc) - xd * std::sqrt(kRc * kRc - xd * xd);
    const double a3 = kRp * kRp * std::acos((dl - xd) / kRp) -
                      (dl - xd) * std::sqrt(kRp * kRp - (dl - xd) * (dl - xd));
    a1 = kPi * kRp * kRp - a2 - a3;
  } else if (dl < kRc + kRp) {
    const double xd = (kRc * kRc - kRp * kRp + dl * dl) / 2 / dl;
    const double a2 =
        kRc * kRc * std::acos(xd / kRc) - xd * std::sqrt(kRc * kRc - xd * xd);
    const double a3 = kRp * kRp * std::acos((dl - xd) / kRp) -
                      (dl - xd) * std::sqrt(kRp * kRp - (dl - xd) * (dl - xd));
    a1 = kPi * kRp * kRp - a2 - a3;
  }
  const double sc = kPi * (kRc * kRc - 2 * kRp * kRp) + exposed + a1;
  const double sp = kPi * kRp * kRp - exposed;
  if (mask.magnitude < 1e-4) {
    mask.factor = 1;
  } else {
    mask.factor = (12.3 * sp + sc) / (12.3 * sp0 + sc0);
  }
  return mask;
}

}  // namespace tiegcm
