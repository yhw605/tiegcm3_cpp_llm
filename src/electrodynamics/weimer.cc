#include "weimer.h"

#include <netcdf.h>

#include <algorithm>
#include <cmath>

namespace tiegcm {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kD2r = 0.0174532925199432957692369076847;
constexpr double kR2d = 57.2957795130823208767981548147;

double Sind(double deg) { return std::sin(deg * kD2r); }
double Cosd(double deg) { return std::cos(deg * kD2r); }
double Asind(double x) { return kR2d * std::asin(x); }

// Wrap angle into [0, 360). Matches Fortran adjust.
void Adjust(double* angle) {
  while (*angle < 0.0) *angle += 360.0;
  while (*angle >= 360.0) *angle -= 360.0;
}

int Julday(int mm, int id, int iyyy_in) {
  int iyyy = iyyy_in;
  if (iyyy < 0) iyyy += 1;
  int jy, jm;
  if (mm > 2) {
    jy = iyyy;
    jm = mm + 1;
  } else {
    jy = iyyy - 1;
    jm = mm + 13;
  }
  int jd = static_cast<int>(365.25 * jy) + static_cast<int>(30.6001 * jm) + id +
           1720995;
  const int igreg = 15 + 31 * (10 + 12 * 1582);
  if (id + 31 * (mm + 12 * iyyy) >= igreg) {
    const int ja = static_cast<int>(0.01 * jy);
    jd = jd + 2 - ja + static_cast<int>(0.25 * ja);
  }
  return jd;
}

// Matches lngamma (Numerical Recipes gammln).
double LnGamma(double xx) {
  static const double cof[6] = {76.18009172947146,  -86.50532032941677,
                                24.01409824083091,  -1.231739572450155,
                                0.1208650973866179e-2, -0.5395239384953e-5};
  double y = xx, x = xx;
  double tmp = x + 5.5;
  tmp -= (x + 0.5) * std::log(tmp);
  double ser = 1.000000000190015;
  for (int j = 0; j < 5; ++j) {
    y += 1.0;
    ser += cof[j] / y;
  }
  return -tmp + std::log(2.5066282746310005 * ser / x);
}

double Factorial(int n) {
  if (n <= 0) return 0.0;
  if (n == 1) return 1.0;
  double f = static_cast<double>(n);
  for (int m = n - 1; m >= 1; --m) f *= static_cast<double>(m);
  return f;
}

// value_locate: return 1-based index i such that vec[i-1] <= val <= vec[i].
int ValueLocate(const double* vec, int n, double val) {
  if (val < vec[0]) return 0;
  if (val > vec[n - 1]) return n;
  for (int i = 0; i < n - 1; ++i)
    if (val >= vec[i] && val <= vec[i + 1]) return i + 1;  // 1-based
  return 0;
}

// interpol_quad: pointwise quadratic interpolation matching IDL interpol(/quadratic).
// v, x have length nx==nv; u is the target point (single-point variant).
double InterpQuad(const double* v, const double* x, int nx, double u) {
  int ix = ValueLocate(x, nx, u);
  if (ix <= 1) ix = 2;         // bae 01/28/14
  if (ix >= nx) ix = nx - 1;   // bae 01/29/14
  const double x0 = x[ix - 1 - 1], x1 = x[ix - 1], x2 = x[ix + 1 - 1];
  const double v0 = v[ix - 1 - 1], v1 = v[ix - 1], v2 = v[ix + 1 - 1];
  return v0 * (u - x1) * (u - x2) / ((x0 - x1) * (x0 - x2)) +
         v1 * (u - x0) * (u - x2) / ((x1 - x0) * (x1 - x2)) +
         v2 * (u - x0) * (u - x1) / ((x2 - x0) * (x2 - x1));
}

// NetCDF read helpers.
int ReadVarDouble(int ncid, const char* name, double* buf) {
  int varid = -1;
  if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return -1;
  return nc_get_var_double(ncid, varid, buf);
}
int ReadVarInt(int ncid, const char* name, int* buf) {
  int varid = -1;
  if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return -1;
  return nc_get_var_int(ncid, varid, buf);
}
int DimLen(int ncid, const char* name) {
  int dimid = -1;
  if (nc_inq_dimid(ncid, name, &dimid) != NC_NOERR) return -1;
  std::size_t len = 0;
  if (nc_inq_dimlen(ncid, dimid, &len) != NC_NOERR) return -1;
  return static_cast<int>(len);
}

}  // namespace

std::expected<WeimerCoeffs, std::string> LoadWeimerCoeffs(
    const std::string& ncfile) {
  int ncid = -1;
  if (nc_open(ncfile.c_str(), NC_NOWRITE, &ncid) != NC_NOERR)
    return std::unexpected("无法打开 wei05sc 数据文件 " + ncfile);

  WeimerCoeffs c;
  auto fail = [&](const char* msg) {
    nc_close(ncid);
    return std::expected<WeimerCoeffs, std::string>(std::unexpected(std::string(msg)));
  };

  // Dimension checks.
  if (DimLen(ncid, "na") != kWeiNa) return fail("wei05sc: na 维度不符");
  if (DimLen(ncid, "nex") != kWeiNex) return fail("wei05sc: nex 维度不符");
  if (DimLen(ncid, "n1_scha") != kWeiN1Scha) return fail("wei05sc: n1_scha 不符");
  if (DimLen(ncid, "n2_scha") != kWeiN2Scha) return fail("wei05sc: n2_scha 不符");
  if (DimLen(ncid, "n3_scha") != kWeiN3Scha) return fail("wei05sc: n3_scha 不符");
  if (DimLen(ncid, "csize") != kWeiCsize) return fail("wei05sc: csize 不符");
  if (DimLen(ncid, "n_schfits") != kWeiNSchfits) return fail("wei05sc: n_schfits 不符");
  c.maxk_scha = DimLen(ncid, "maxk_scha");
  c.maxm_scha = DimLen(ncid, "maxm_scha");
  c.maxl_pot = DimLen(ncid, "maxl_pot");
  c.maxm_pot = DimLen(ncid, "maxm_pot");

  if (ReadVarDouble(ncid, "bndya", c.bndya.data()) != NC_NOERR)
    return fail("wei05sc: 读 bndya 失败");
  if (ReadVarDouble(ncid, "ex_bndy", c.ex_bndy.data()) != NC_NOERR)
    return fail("wei05sc: 读 ex_bndy 失败");
  if (ReadVarDouble(ncid, "ex_epot", c.ex_epot.data()) != NC_NOERR)
    return fail("wei05sc: 读 ex_epot 失败");
  if (ReadVarDouble(ncid, "ex_bpot", c.ex_bpot.data()) != NC_NOERR)
    return fail("wei05sc: 读 ex_bpot 失败");
  c.th0s.resize(kWeiN3Scha);
  if (ReadVarDouble(ncid, "th0s", c.th0s.data()) != NC_NOERR)
    return fail("wei05sc: 读 th0s 失败");
  c.allnkm.resize(static_cast<std::size_t>(kWeiN1Scha) * kWeiN2Scha * kWeiN3Scha);
  if (ReadVarDouble(ncid, "allnkm", c.allnkm.data()) != NC_NOERR)
    return fail("wei05sc: 读 allnkm 失败");
  if (ReadVarInt(ncid, "ab", c.ab.data()) != NC_NOERR)
    return fail("wei05sc: 读 ab 失败");
  if (ReadVarInt(ncid, "ls", c.ls.data()) != NC_NOERR)
    return fail("wei05sc: 读 ls 失败");
  if (ReadVarInt(ncid, "ms", c.ms.data()) != NC_NOERR)
    return fail("wei05sc: 读 ms 失败");
  c.epot_schfits.resize(static_cast<std::size_t>(kWeiNSchfits) * kWeiCsize);
  if (ReadVarDouble(ncid, "epot_schfits", c.epot_schfits.data()) != NC_NOERR)
    return fail("wei05sc: 读 epot_schfits 失败");
  c.bpot_schfits.resize(static_cast<std::size_t>(kWeiNSchfits) * kWeiCsize);
  if (ReadVarDouble(ncid, "bpot_schfits", c.bpot_schfits.data()) != NC_NOERR)
    return fail("wei05sc: 读 bpot_schfits 失败");

  nc_close(ncid);
  return c;
}

WeimerModel::WeimerModel(WeimerCoeffs coeffs)
    : c_(std::move(coeffs)),
      colattable_(kWeiMaxTable, 0.0),
      plmtable_(static_cast<std::size_t>(kWeiCsize) * kWeiMaxTable, 0.0) {}

void WeimerModel::Cvt2md(int iyear, int nda, int* mon, int* day) {
  int lmon[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  if (iyear % 4 == 0) lmon[1] = 29;
  int numd = 0;
  for (int i = 0; i < 12; ++i) {
    if (nda > numd && nda <= numd + lmon[i]) {
      *mon = i + 1;
      *day = nda - numd;
      return;
    }
    numd += lmon[i];
  }
  *mon = -32767;
  *day = -32767;
}

double WeimerModel::DipoleTiltDeg(int iyr, int imo, int ida, double ut_hr) {
  // Dipole parameters (1980 epoch).
  const double th0 = 11.19, ph0 = -70.76;
  int iy = iyr;
  if (iy < 1900) iy = 1900 + iy;
  const double ut = ut_hr;
  const int jd = Julday(imo, ida, iy);
  const int mjd = jd - 2400001;
  const double t0 = (static_cast<double>(mjd) - 51544.5) / 36525.0;

  double gmstd = 100.4606184 + 36000.770 * t0 + 3.87933e-4 * t0 * t0 +
                 15.0410686 * ut;
  Adjust(&gmstd);
  const double eclip = 23.439 - 0.013 * t0;
  double ma = 357.528 + 35999.050 * t0 + 0.041066678 * ut;
  Adjust(&ma);
  double lamd = 280.460 + 36000.772 * t0 + 0.041068642 * ut;
  Adjust(&lamd);
  double sunlon = lamd + (1.915 - 0.0048 * t0) * Sind(ma) + 0.020 * Sind(2.0 * ma);
  Adjust(&sunlon);

  // CX(1..5) = gmstd, eclip, sunlon, th0, ph0.
  const double cx[5] = {gmstd, eclip, sunlon, th0, ph0};
  double st[6], ct[6];
  for (int i = 0; i < 5; ++i) {
    st[i] = Sind(cx[i]);
    ct[i] = Cosd(cx[i]);
  }

  // AM(:,:,K) represented as 3x3 array.
  auto M = [](double* m, int i, int j, double v) { m[(i)*3 + (j)] = v; };
  double gsegei[9], geigeo[9], gseggeo[9], geomag[9], gsemag[9];

  M(gsegei, 0, 0, ct[2]);      M(gsegei, 0, 1, -st[2]);     M(gsegei, 0, 2, 0.0);
  M(gsegei, 1, 0, st[2]*ct[1]);M(gsegei, 1, 1, ct[2]*ct[1]);M(gsegei, 1, 2, -st[1]);
  M(gsegei, 2, 0, st[2]*st[1]);M(gsegei, 2, 1, ct[2]*st[1]);M(gsegei, 2, 2, ct[1]);

  M(geigeo, 0, 0, ct[0]);  M(geigeo, 0, 1, st[0]);  M(geigeo, 0, 2, 0.0);
  M(geigeo, 1, 0, -st[0]); M(geigeo, 1, 1, ct[0]);  M(geigeo, 1, 2, 0.0);
  M(geigeo, 2, 0, 0.0);    M(geigeo, 2, 1, 0.0);    M(geigeo, 2, 2, 1.0);

  // GSEGEO(I,J) = sum_k GEIGEO(I,k)*GSEGEI(k,J)
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      M(gseggeo, i, j, geigeo[i*3+0]*gsegei[0*3+j] + geigeo[i*3+1]*gsegei[1*3+j] +
                       geigeo[i*3+2]*gsegei[2*3+j]);

  M(geomag, 0, 0, ct[3]*ct[4]);  M(geomag, 0, 1, ct[3]*st[4]);  M(geomag, 0, 2, -st[3]);
  M(geomag, 1, 0, -st[4]);       M(geomag, 1, 1, ct[4]);        M(geomag, 1, 2, 0.0);
  M(geomag, 2, 0, st[3]*ct[4]);  M(geomag, 2, 1, st[3]*st[4]);  M(geomag, 2, 2, ct[3]);

  // GSEMAG(I,J) = sum_k GEOMAG(I,k)*GSEGEO(k,J)
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      M(gsemag, i, j, geomag[i*3+0]*gseggeo[0*3+j] + geomag[i*3+1]*gseggeo[1*3+j] +
                      geomag[i*3+2]*gseggeo[2*3+j]);

  const double st6 = gsemag[2*3 + 0];  // AM(3,1,GSEMAG)
  return Asind(st6);
}

void WeimerModel::SetBoundary(double angle_deg, double bt, double tilt_deg,
                              double swvel, double swden) {
  const double xc = 4.2;
  const double theta = xc * deg2rad_;
  const double ct = std::cos(theta), st = std::sin(theta);
  // tmat in row-major order (Fortran tmat(1,:)=(/ct,0,st/), etc.).
  tmat_ = {ct, 0.0, st, 0.0, 1.0, 0.0, -st, 0.0, ct};

  const double swp = swden * swvel * swvel * 1.6726e-6;
  double cosa = std::cos(angle_deg * deg2rad_);
  double btx = 1.0 - std::exp(-bt * c_.ex_bndy[0]);
  if (bt > 1.0) {
    btx *= std::pow(bt, c_.ex_bndy[1]);
  } else {
    cosa = 1.0 + bt * (cosa - 1.0);
  }
  const double x[kWeiNa] = {1.0, cosa, btx, btx * cosa, swvel, swp};
  bndyfitr_ = 0.0;
  for (int i = 0; i < kWeiNa; ++i) bndyfitr_ += x[i] * c_.bndya[i];
  (void)tilt_deg;  // tilt is unused in setboundary (signature kept to match Fortran).
}

void WeimerModel::SetModel(double angle_deg, double bt, double tilt_deg,
                           double swvel, double swden, WeimerQuantity q) {
  rad2deg_ = 180.0 / kPi;
  deg2rad_ = kPi / 180.0;

  SetBoundary(angle_deg, bt, tilt_deg, swvel, swden);

  const double stilt = std::sin(tilt_deg * deg2rad_);
  const double stilt2 = stilt * stilt;
  const double sw = bt * swvel / 1000.0;
  const double* ex = (q == WeimerQuantity::kEpot) ? c_.ex_epot.data()
                                                  : c_.ex_bpot.data();
  const double swe = (1.0 - std::exp(-sw * ex[1])) * std::pow(sw, ex[0]);
  const double c0 = 1.0;
  const double swp = swvel * swvel * swden * 1.6726e-6;
  const double rang = angle_deg * deg2rad_;
  double cosa = std::cos(rang), sina = std::sin(rang);
  double cos2a = std::cos(2.0 * rang), sin2a = std::sin(2.0 * rang);
  if (bt < 1.0) {
    cosa = -1.0 + bt * (cosa + 1.0);
    cos2a = 1.0 + bt * (cos2a - 1.0);
    sina = bt * sina;
    sin2a = bt * sin2a;
  }
  const double a[kWeiNSchfits] = {
      c0,          swe,          stilt,        stilt2,       swp,
      swe * cosa,  stilt * cosa, stilt2 * cosa, swp * cosa,
      swe * sina,  stilt * sina, stilt2 * sina, swp * sina,
      swe * cos2a, swe * sin2a};

  std::array<double, kWeiCsize>& sphc =
      (q == WeimerQuantity::kEpot) ? esphc_ : bsphc_;
  sphc.fill(0.0);
  for (int j = 1; j <= kWeiCsize; ++j) {
    double sum = 0.0;
    for (int i = 1; i <= kWeiNSchfits; ++i) {
      const double fit = (q == WeimerQuantity::kEpot) ? c_.EpotFit(i, j)
                                                      : c_.BpotFit(i, j);
      sum += fit * a[i - 1];
    }
    sphc[j - 1] = sum;
  }
}

double WeimerModel::NkmLookup(int k, int m, double th0) const {
  if (th0 == 90.0) return static_cast<double>(k);
  const int kk = k + 1, mm = m + 1;
  double out = 0.0;
  // Bounds guard (normally kk<=maxk_scha and mm<=maxm_scha, so rarely triggered).
  if (kk > c_.maxk_scha) {
    std::vector<double> col(kWeiN3Scha);
    for (int i3 = 1; i3 <= kWeiN3Scha; ++i3) col[i3 - 1] = c_.Allnkm(c_.maxk_scha, mm, i3);
    out = InterpQuad(col.data(), c_.th0s.data(), kWeiN3Scha, th0);
  }
  if (mm > c_.maxm_scha) {
    std::vector<double> col(kWeiN3Scha);
    for (int i3 = 1; i3 <= kWeiN3Scha; ++i3) col[i3 - 1] = c_.Allnkm(kk, c_.maxm_scha, i3);
    out = InterpQuad(col.data(), c_.th0s.data(), kWeiN3Scha, th0);
  }
  std::vector<double> col(kWeiN3Scha);
  for (int i3 = 1; i3 <= kWeiN3Scha; ++i3) col[i3 - 1] = c_.Allnkm(kk, mm, i3);
  out = InterpQuad(col.data(), c_.th0s.data(), kWeiN3Scha, th0);
  return out;
}

// pm_n: SCHA associated Legendre Pmn, written into a plmtable column (length tablesize).
static void PmN(int m, double r, const double* cth, int tablesize,
                double* plmcol) {
  std::vector<double> a(tablesize), table(tablesize);
  for (int i = 0; i < tablesize; ++i) {
    a[i] = (m == 0) ? 1.0 : std::pow(std::sqrt(1.0 - cth[i] * cth[i]), m);
    table[i] = a[i];
  }
  const double xn = r * (r + 1.0);
  std::vector<double> x(tablesize);
  for (int i = 0; i < tablesize; ++i) x[i] = (1.0 - cth[i]) / 2.0;

  const double rm = static_cast<double>(m);
  int k = 1;
  while (true) {
    const double rk = static_cast<double>(k);
    for (int i = 0; i < tablesize; ++i) {
      a[i] = a[i] * (x[i] * ((rk + rm - 1.0) * (rk + rm) - xn) / (rk * (rk + rm)));
      table[i] += a[i];
    }
    ++k;
    double maxtmp = 0.0;
    for (int i = 0; i < tablesize; ++i) {
      double div = std::fabs(table[i]);
      if (div <= 1e-6) div = 1e-6;
      maxtmp = std::max(maxtmp, std::fabs(a[i]) / div);
    }
    if (maxtmp < 1e-6) break;
  }
  const double ans =
      (m == 0) ? 1.0
               : std::sqrt(2.0 * std::exp(LnGamma(r + rm + 1.0) -
                                          LnGamma(r - rm + 1.0))) /
                     (std::pow(2.0, m) * Factorial(m));
  for (int i = 0; i < tablesize; ++i) plmcol[i] = table[i] * ans;
}

void WeimerModel::EnsureTable() const {
  const double th0 = bndyfitr_;
  if (prev_th0_ == th0) return;
  tablesize_ = 3 * static_cast<int>(std::nearbyint(th0));
  if (tablesize_ > kWeiMaxTable) tablesize_ = kWeiMaxTable;
  std::vector<double> cth(tablesize_);
  for (int i = 1; i <= tablesize_; ++i) {
    colattable_[i - 1] = static_cast<double>(i - 1) *
                         (th0 / static_cast<double>(tablesize_ - 1));
    cth[i - 1] = std::cos(colattable_[i - 1] * deg2rad_);
  }
  prev_th0_ = th0;
  nlms_.fill(0.0);
  bool skip = false;
  for (int j = 1; j <= kWeiCsize; ++j) {
    if (skip) {
      skip = false;
      continue;
    }
    const int l = c_.ls[j - 1], m = c_.ms[j - 1];
    nlms_[j - 1] = NkmLookup(l, m, th0);
    PmN(m, nlms_[j - 1], cth.data(), tablesize_,
        const_cast<double*>(plmtable_.data()) +
            static_cast<std::size_t>(j - 1) * kWeiMaxTable);
    skip = false;
    if (m != 0 && c_.ab[j - 1] > 0) {
      // Fortran copies only row 1; subsequent eval loops skip column j+1, so only nlms is synced.
      plmtable_[static_cast<std::size_t>(j) * kWeiMaxTable + 0] =
          plmtable_[static_cast<std::size_t>(j - 1) * kWeiMaxTable + 0];
      nlms_[j] = nlms_[j - 1];
      skip = true;
    }
  }
}

double WeimerModel::Scplm(int index0, double colat, double* nlm_out) const {
  EnsureTable();
  if (nlm_out) *nlm_out = nlms_[index0];
  double* col = const_cast<double*>(plmtable_.data()) +
                static_cast<std::size_t>(index0) * kWeiMaxTable;
  return InterpQuad(col, colattable_.data(), tablesize_, colat);
}

void WeimerModel::DoRotation(double lat_deg, double lon_deg, double* latout,
                             double* lonout) const {
  const double latr = lat_deg * deg2rad_, lonr = lon_deg * deg2rad_;
  const double stc = std::sin(latr), ctc = std::cos(latr);
  const double sf = std::sin(lonr), cf = std::cos(lonr);
  const double a = ctc * cf, b = ctc * sf;
  double pos[3];
  // pos(i) = tmat(1,i)*a + tmat(2,i)*b + tmat(3,i)*stc (Fortran 1-based rows).
  for (int i = 0; i < 3; ++i)
    pos[i] = tmat_[0*3+i] * a + tmat_[1*3+i] * b + tmat_[2*3+i] * stc;
  *latout = std::asin(pos[2]) * rad2deg_;
  *lonout = std::atan2(pos[1], pos[0]) * rad2deg_;
}

void WeimerModel::CheckInputs(double lat_deg, double mlt, bool* inside,
                              double* phir, double* colat) const {
  const double lon = mlt * 15.0;
  double tlat = 0, tlon = 0;
  DoRotation(lat_deg, lon, &tlat, &tlon);
  const double radii = 90.0 - tlat;
  *inside = (radii <= bndyfitr_);
  *phir = tlon * deg2rad_;
  *colat = radii;
}

double WeimerModel::EpotValue(double lat_deg, double mlt) const {
  bool inside = false;
  double phir = 0, colat = 0;
  CheckInputs(lat_deg, mlt, &inside, &phir, &colat);
  if (!inside) return 0.0;
  const double phim[2] = {phir, phir * 2.0};
  const double cospm[2] = {std::cos(phim[0]), std::cos(phim[1])};
  const double sinpm[2] = {std::sin(phim[0]), std::sin(phim[1])};
  double z = 0.0;
  bool skip = false;
  for (int j = 1; j <= kWeiCsize; ++j) {
    if (skip) {
      skip = false;
      continue;
    }
    const int m = c_.ms[j - 1];
    if (c_.ab[j - 1] == 1) {
      double nlm = 0;
      const double plm = Scplm(j - 1, colat, &nlm);
      if (m == 0) {
        z += plm * esphc_[j - 1];
      } else {
        z += plm * (esphc_[j - 1] * cospm[m - 1] + esphc_[j] * sinpm[m - 1]);
        skip = true;
      }
    }
  }
  return z;
}

double WeimerModel::MpFac(double lat_deg, double mlt) const {
  bool inside = false;
  double phir = 0, colat = 0;
  CheckInputs(lat_deg, mlt, &inside, &phir, &colat);
  if (!inside) return 0.0;
  const double phim[2] = {phir, phir * 2.0};
  const double cospm[2] = {std::cos(phim[0]), std::cos(phim[1])};
  const double sinpm[2] = {std::sin(phim[0]), std::sin(phim[1])};
  double z = 0.0;
  bool skip = false;
  for (int j = 1; j <= kWeiCsize; ++j) {
    if (skip) {
      skip = false;
      continue;
    }
    if (c_.ls[j - 1] >= 11) break;
    const int m = c_.ms[j - 1];
    if (c_.ab[j - 1] == 1) {
      double nlm = 0;
      double plm = Scplm(j - 1, colat, &nlm);
      plm *= nlm * (nlm + 1.0);
      if (m == 0) {
        z -= plm * bsphc_[j - 1];
      } else {
        z -= plm * (bsphc_[j - 1] * cospm[m - 1] + bsphc_[j] * sinpm[m - 1]);
        skip = true;
      }
    }
  }
  const double re = 6371.2 + 110.0;
  const double cfactor = -1.0e5 / (4.0 * kPi * re * re);
  return z * cfactor;
}

}  // namespace tiegcm
