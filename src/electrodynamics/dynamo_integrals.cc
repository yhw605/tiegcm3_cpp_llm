#include "dynamo_integrals.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

#include "local_comm.h"

namespace tiegcm {
namespace {

// 1-based accessor (row-major flat storage). 2D quantities are always full-domain;
// 3D magnetic latitude row indices go through `MagWindow`.
struct Acc {
  int nmlonp1 = 0, nmlev = 0;
  MagWindow w;
  int jeq = 0;
  std::size_t i2(int i, int j) const {
    return static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
  }
  std::size_t i3(int i, int j, int k) const {
    return (static_cast<std::size_t>(w.slot(j, jeq)) * nmlonp1 + (i - 1)) *
               static_cast<std::size_t>(nmlev) +
           (k - 1);
  }
  std::size_t ie(int i, int k) const {
    return static_cast<std::size_t>(i - 1) * nmlev + (k - 1);
  }
};

}  // namespace

// Per-magnetic-latitude fieldline accumulation (pdynamo.F:861-1080): writes only rows
// jb..je of zigm11/zigm22/zigmc/zigm2/zigm1/rim1/rim2. Column (i,j) reads only its own
// inputs (level profiles, row geometry, equatorial meq profiles), with no cross-band
// dependencies, so magnetic latitude bands can be split across ranks; the poles and
// equatorial row are skipped via continue and filled later by complete_integrals.
void DynamoFieldlineRawBand(const DynamoIntegralInput& in, const int jb,
                            const int je, DynamoIntegralFields* f) {
  const int nmlat = in.nmlat;
  const int nmlonp1 = in.nmlon + 1;
  const int nmlath = (nmlat + 1) / 2;
  const int nmlev = in.nmlev;
  const Acc a{nmlonp1, nmlev, in.mag_window, nmlath};
  static thread_local std::vector<double> rrm, rtramrm, aam, rtr_v, hf_v, del_v;
  rrm.resize(static_cast<std::size_t>(nmlev));
  rtramrm.resize(static_cast<std::size_t>(nmlev));
  rtr_v.resize(static_cast<std::size_t>(nmlev));
  hf_v.resize(static_cast<std::size_t>(nmlev));
  del_v.resize(static_cast<std::size_t>(nmlev));
  aam.resize(static_cast<std::size_t>(nmlonp1));
  double* __restrict__ p_rrm = rrm.data();
  double* __restrict__ p_rtrm = rtramrm.data();
  double* __restrict__ p_rtr = rtr_v.data();
  double* __restrict__ p_hf = hf_v.data();
  double* __restrict__ p_del = del_v.data();
  const int nint = nmlev - 1;

  for (int j = std::max(1, jb); j <= std::min(nmlat, je); ++j) {
    if (j == 1 || j == nmlat || j == nmlath) continue;

    const double ylat = in.ylatm[j - 1];
    const double abs_ylat = std::fabs(ylat);
    const double sinlm = std::sin(ylat);
    const double clm2 = 1.0 - sinlm * sinlm;
    const double ra = in.r0 / clm2;
    const double sqomrra = std::sqrt(1.0 - in.r0 / ra);
    const double sqrra = std::sqrt(in.r0 / ra);
    const double afac = 2.0 * std::sqrt(ra - in.r0);
    const double htfac = std::sqrt(ra - 0.75 * in.r0);

    const double inv_htfac = 1.0 / htfac;
    const double inv_ra = 1.0 / ra;
    const double inv_abs_ylat = 1.0 / abs_ylat;

    for (int i = 1; i <= nmlonp1; ++i) {
      aam[i - 1] = afac / std::fabs(in.sini_mag[a.i2(i, j)]);
    }

    for (int i = 1; i <= nmlonp1; ++i) {
      const std::size_t idx2 = a.i2(i, j);
      const std::size_t base3 = a.i3(i, j, 1);
      const std::size_t base_eq = a.ie(i, 1);
      const double* __restrict__ p_zp = in.zpot_mag.data() + base3;
      const double* __restrict__ p_ped = in.ped_mag.data() + base3;
      const double* __restrict__ p_hal = in.hal_mag.data() + base3;
      const double* __restrict__ p_u1 = in.adotv1_mag.data() + base3;
      const double* __restrict__ p_u2 = in.adotv2_mag.data() + base3;
      const double* __restrict__ p_peq = in.ped_meq.data() + base_eq;
      const double* __restrict__ p_heq = in.hal_meq.data() + base_eq;
      const double* __restrict__ p_u1eq = in.adotv1_meq.data() + base_eq;
      const double* __restrict__ p_u2eq = in.adotv2_meq.data() + base_eq;

      const double adota1 = in.adota1_mag[idx2];
      const double adota2 = in.adota2_mag[idx2];
      const double a1dta2 = in.a1dta2_mag[idx2];
      const double inv_be3 = 1.0 / in.be3_mag[idx2];
      const double re = in.re;
#pragma GCC ivdep
      for (int k = 0; k < nmlev; ++k) {
        const double rr = re + p_zp[k];
        p_rrm[k] = rr;
        const double diff = ra - rr;
        p_rtrm[k] = std::sqrt(diff > 0.0 ? diff : 0.0);
      }
#pragma GCC ivdep
      for (int k = 0; k < nint; ++k) {
        const double rmid = 0.5 * (p_rrm[k] + p_rrm[k + 1]);
        p_rtr[k] = p_rtrm[k] - p_rtrm[k + 1];
        p_hf[k] = std::sqrt(ra - 0.75 * rmid) * inv_htfac;
        const double rora = rmid * inv_ra < 1.0 ? rmid * inv_ra : 1.0;
        p_del[k] = (sqomrra * std::sqrt(rora) - sqrra * std::sqrt(1.0 - rora)) *
                   inv_abs_ylat;
      }

      double v_z11[4] = {}, v_z22[4] = {}, v_zc[4] = {}, v_z2[4] = {};
      double v_r1[4] = {}, v_r2[4] = {};
      int k = 0;
      if (in.current_pg) {
        const double* __restrict__ p_j1 = in.je1pg_mag.data() + base3;
        const double* __restrict__ p_j2 = in.je2pg_mag.data() + base3;
        const double* __restrict__ p_j1eq = in.je1pg_meq.data() + base_eq;
        const double* __restrict__ p_j2eq = in.je2pg_meq.data() + base_eq;
        const double pg_scale = 1.0e4 * inv_be3;
        for (; k + 4 <= nint; k += 4) {
#pragma GCC ivdep
          for (int m = 0; m < 4; ++m) {
            const int kk = k + m;
            const double rtr = p_rtr[kk];
            const double hf = p_hf[kk];
            const double del = p_del[kk];
            const double omdel = 1.0 - del;
            const double sig1 = omdel * p_ped[kk] + del * p_peq[kk];
            const double sig2 = omdel * p_hal[kk] + del * p_heq[kk];
            const double ue1 = omdel * p_u1[kk] + del * p_u1eq[kk];
            const double ue2 = omdel * p_u2[kk] + del * p_u2eq[kk];
            const double je1pg = omdel * p_j1[kk] + del * p_j1eq[kk];
            const double je2pg = omdel * p_j2[kk] + del * p_j2eq[kk];
            const double rtr_hf = rtr * hf;
            const double hf2 = hf * hf;
            v_z11[m] += sig1 * rtr;
            v_z22[m] += sig1 * rtr * hf2;
            v_zc[m] += sig1 * rtr_hf;
            v_z2[m] += sig2 * rtr_hf;
            v_r1[m] +=
                (sig1 * adota1 * ue2 + (sig2 - sig1 * a1dta2) * hf * ue1) *
                    rtr +
                je1pg * rtr_hf * pg_scale;
            v_r2[m] += (sig1 * adota2 * hf2 * ue1 -
                        (sig2 + sig1 * a1dta2) * hf * ue2) *
                           rtr +
                       je2pg * rtr_hf * pg_scale;
          }
        }
        double s_z11 = (v_z11[0] + v_z11[1]) + (v_z11[2] + v_z11[3]);
        double s_z22 = (v_z22[0] + v_z22[1]) + (v_z22[2] + v_z22[3]);
        double s_zc = (v_zc[0] + v_zc[1]) + (v_zc[2] + v_zc[3]);
        double s_z2 = (v_z2[0] + v_z2[1]) + (v_z2[2] + v_z2[3]);
        double s_r1 = (v_r1[0] + v_r1[1]) + (v_r1[2] + v_r1[3]);
        double s_r2 = (v_r2[0] + v_r2[1]) + (v_r2[2] + v_r2[3]);
        for (; k < nint; ++k) {
          const double rtr = p_rtr[k];
          const double hf = p_hf[k];
          const double del = p_del[k];
          const double omdel = 1.0 - del;
          const double sig1 = omdel * p_ped[k] + del * p_peq[k];
          const double sig2 = omdel * p_hal[k] + del * p_heq[k];
          const double ue1 = omdel * p_u1[k] + del * p_u1eq[k];
          const double ue2 = omdel * p_u2[k] + del * p_u2eq[k];
          const double rtr_hf = rtr * hf;
          const double hf2 = hf * hf;
          s_z11 += sig1 * rtr;
          s_z22 += sig1 * rtr * hf2;
          s_zc += sig1 * rtr_hf;
          s_z2 += sig2 * rtr_hf;
          s_r1 +=
              (sig1 * adota1 * ue2 + (sig2 - sig1 * a1dta2) * hf * ue1) * rtr +
              (omdel * p_j1[k] + del * p_j1eq[k]) * rtr_hf * pg_scale;
          s_r2 +=
              (sig1 * adota2 * hf2 * ue1 - (sig2 + sig1 * a1dta2) * hf * ue2) *
                  rtr +
              (omdel * p_j2[k] + del * p_j2eq[k]) * rtr_hf * pg_scale;
        }
        f->zigm11[idx2] = s_z11;
        f->zigm22[idx2] = s_z22;
        f->zigmc[idx2] = s_zc;
        f->zigm2[idx2] = s_z2;
        f->zigm1[idx2] = s_zc;
        f->rim1[idx2] = s_r1;
        f->rim2[idx2] = s_r2;
      } else {
        for (; k + 4 <= nint; k += 4) {
#pragma GCC ivdep
          for (int m = 0; m < 4; ++m) {
            const int kk = k + m;
            const double rtr = p_rtr[kk];
            const double hf = p_hf[kk];
            const double del = p_del[kk];
            const double omdel = 1.0 - del;
            const double sig1 = omdel * p_ped[kk] + del * p_peq[kk];
            const double sig2 = omdel * p_hal[kk] + del * p_heq[kk];
            const double ue1 = omdel * p_u1[kk] + del * p_u1eq[kk];
            const double ue2 = omdel * p_u2[kk] + del * p_u2eq[kk];
            const double rtr_hf = rtr * hf;
            const double hf2 = hf * hf;
            v_z11[m] += sig1 * rtr;
            v_z22[m] += sig1 * rtr * hf2;
            v_zc[m] += sig1 * rtr_hf;
            v_z2[m] += sig2 * rtr_hf;
            v_r1[m] +=
                (sig1 * adota1 * ue2 + (sig2 - sig1 * a1dta2) * hf * ue1) * rtr;
            v_r2[m] += (sig1 * adota2 * hf2 * ue1 -
                        (sig2 + sig1 * a1dta2) * hf * ue2) *
                       rtr;
          }
        }
        double s_z11 = (v_z11[0] + v_z11[1]) + (v_z11[2] + v_z11[3]);
        double s_z22 = (v_z22[0] + v_z22[1]) + (v_z22[2] + v_z22[3]);
        double s_zc = (v_zc[0] + v_zc[1]) + (v_zc[2] + v_zc[3]);
        double s_z2 = (v_z2[0] + v_z2[1]) + (v_z2[2] + v_z2[3]);
        double s_r1 = (v_r1[0] + v_r1[1]) + (v_r1[2] + v_r1[3]);
        double s_r2 = (v_r2[0] + v_r2[1]) + (v_r2[2] + v_r2[3]);
        for (; k < nint; ++k) {
          const double rtr = p_rtr[k];
          const double hf = p_hf[k];
          const double del = p_del[k];
          const double omdel = 1.0 - del;
          const double sig1 = omdel * p_ped[k] + del * p_peq[k];
          const double sig2 = omdel * p_hal[k] + del * p_heq[k];
          const double ue1 = omdel * p_u1[k] + del * p_u1eq[k];
          const double ue2 = omdel * p_u2[k] + del * p_u2eq[k];
          const double rtr_hf = rtr * hf;
          const double hf2 = hf * hf;
          s_z11 += sig1 * rtr;
          s_z22 += sig1 * rtr * hf2;
          s_zc += sig1 * rtr_hf;
          s_z2 += sig2 * rtr_hf;
          s_r1 +=
              (sig1 * adota1 * ue2 + (sig2 - sig1 * a1dta2) * hf * ue1) * rtr;
          s_r2 +=
              (sig1 * adota2 * hf2 * ue1 - (sig2 + sig1 * a1dta2) * hf * ue2) *
              rtr;
        }
        f->zigm11[idx2] = s_z11;
        f->zigm22[idx2] = s_z22;
        f->zigmc[idx2] = s_zc;
        f->zigm2[idx2] = s_z2;
        f->zigm1[idx2] = s_zc;
        f->rim1[idx2] = s_r1;
        f->rim2[idx2] = s_r2;
      }
    }

    for (int i = 1; i <= nmlonp1; ++i) {
      const double am = aam[i - 1];
      const std::size_t idx2 = a.i2(i, j);
      const double be3 = in.be3_mag[idx2];
      f->zigm11[idx2] = 1.0e-2 * f->zigm11[idx2] * am * in.adota1_mag[idx2];
      f->zigm22[idx2] = 1.0e-2 * f->zigm22[idx2] * am * in.adota2_mag[idx2];
      f->zigmc[idx2] = 1.0e-2 * f->zigmc[idx2] * am * in.a1dta2_mag[idx2];
      f->zigm2[idx2] = 1.0e-2 * f->zigm2[idx2] * am;
      f->zigm1[idx2] = 1.0e-2 * f->zigm1[idx2] * am;
      f->rim1[idx2] = 1.0e-2 * f->rim1[idx2] * am * be3;
      f->rim2[idx2] = 1.0e-2 * f->rim2[idx2] * am * be3;
    }
  }
}

std::expected<DynamoIntegralFields, std::string> DynamoFieldlineIntegrals(
    const DynamoIntegralInput& in, DynamoIntegralFields* before_fold) {
  const int nmlat = in.nmlat;
  const int nmlon = in.nmlon;
  const int nmlonp1 = nmlon + 1;
  const int nmlath = (nmlat + 1) / 2;
  const int nmlev = in.nmlev;

  if (nmlat < 3 || nmlon < 2 || nmlev < 2) {
    return std::unexpected("DynamoFieldlineIntegrals: 网格/层数过小");
  }
  if (static_cast<int>(in.ylatm.size()) != nmlat ||
      static_cast<int>(in.rcos0s.size()) != nmlat ||
      static_cast<int>(in.dt1dts.size()) != nmlat) {
    return std::unexpected(
        "DynamoFieldlineIntegrals: ylatm/rcos0s/dt1dts 尺寸应为 nmlat");
  }

  const Acc a{nmlonp1, nmlev, in.mag_window, nmlath};
  // 3D fields are sized by window (for full domain, rows()==0 -> nmlat).
  const int nrow3 = in.mag_window.rows() > 0 ? in.mag_window.rows() : nmlat;
  const std::size_t n3 = static_cast<std::size_t>(nmlonp1) * nrow3 *
                         static_cast<std::size_t>(nmlev);
  const std::size_t n2 = static_cast<std::size_t>(nmlonp1) * nmlat;
  const std::size_t ne = static_cast<std::size_t>(nmlonp1) * nmlev;

  const std::vector<std::pair<const std::vector<double>*, std::size_t>> v3 = {
      {&in.ped_mag, n3},    {&in.hal_mag, n3},  {&in.adotv1_mag, n3},
      {&in.adotv2_mag, n3}, {&in.zpot_mag, n3}, {&in.je1pg_mag, n3},
      {&in.je2pg_mag, n3}};
  for (const auto& [v, n] : v3) {
    if (v->size() != n) {
      return std::unexpected("DynamoFieldlineIntegrals: 3D 场尺寸应为 " +
                             std::to_string(n));
    }
  }
  const std::vector<std::pair<const std::vector<double>*, std::size_t>> v2 = {
      {&in.sini_mag, n2},
      {&in.adota1_mag, n2},
      {&in.adota2_mag, n2},
      {&in.a1dta2_mag, n2},
      {&in.be3_mag, n2}};
  for (const auto& [v, n] : v2) {
    if (v->size() != n) {
      return std::unexpected("DynamoFieldlineIntegrals: 2D 场尺寸应为 " +
                             std::to_string(n));
    }
  }
  const std::vector<std::pair<const std::vector<double>*, std::size_t>> ve = {
      {&in.ped_meq, ne},    {&in.hal_meq, ne},   {&in.adotv1_meq, ne},
      {&in.adotv2_meq, ne}, {&in.je1pg_meq, ne}, {&in.je2pg_meq, ne}};
  for (const auto& [v, n] : ve) {
    if (v->size() != n) {
      return std::unexpected("DynamoFieldlineIntegrals: 赤道场尺寸应为 " +
                             std::to_string(n));
    }
  }

  // Each rank accumulates only its own magnetic-latitude band (bands are independent; see
  // DynamoFieldlineRawBand comment and test_integrals bit-identity guard), then one Allgatherv
  // assembles the seven 2D raw outputs—one field is nmlonp1*nmlat ~= 63 KB, two orders of
  // magnitude smaller than broadcasting seven full-domain 3D fields to everyone.
  // Folding (equatorial BCs, corfac, polar extrapolation, periodic column) needs full-domain
  // rows, so each rank runs it after assembly with identical arithmetic order to serial.
  int mpi_size = 1;
  int mpi_rank = 0;
  LocalComm(&mpi_size, &mpi_rank);
  const DynamoMagBand band = DynamoMagBandFor(mpi_size, mpi_rank, nmlat);

  DynamoIntegralFields f;
  f.zigm11.assign(n2, 0.0);
  f.zigm22.assign(n2, 0.0);
  f.zigmc.assign(n2, 0.0);
  f.zigm2.assign(n2, 0.0);
  f.rim1.assign(n2, 0.0);
  f.rim2.assign(n2, 0.0);
  f.zigm1.assign(n2, 0.0);
  // feq_jpm1: nmlonp1*2*7; fpole_jpm2: nmlonp1*4*7 (reused by rhspde).
  f.feq_jpm1.assign(static_cast<std::size_t>(nmlonp1) * 2 * 7, 0.0);
  f.fpole_jpm2.assign(static_cast<std::size_t>(nmlonp1) * 4 * 7, 0.0);

  DynamoFieldlineRawBand(in, band.j_first, band.j_last, &f);
  if (mpi_size > 1) {
    const std::size_t row = static_cast<std::size_t>(nmlonp1);
    std::vector<int> counts(static_cast<std::size_t>(mpi_size), 0);
    std::vector<int> displs(static_cast<std::size_t>(mpi_size), 0);
    int total_one = 0;
    for (int r = 0; r < mpi_size; ++r) {
      const DynamoMagBand b = DynamoMagBandFor(mpi_size, r, nmlat);
      const int c = static_cast<int>((b.j_last - b.j_first + 1) * row);
      counts[r] = c * 7;
      displs[r] = total_one * 7;
      total_one += c;
    }
    std::vector<double>* vecs[7] = {&f.zigm11, &f.zigm22, &f.zigmc, &f.zigm2,
                                    &f.zigm1,  &f.rim1,   &f.rim2};
    const DynamoMagBand my_b = DynamoMagBandFor(mpi_size, mpi_rank, nmlat);
    const std::size_t my_off = static_cast<std::size_t>(my_b.j_first - 1) * row;
    const std::size_t my_cnt =
        static_cast<std::size_t>(my_b.j_last - my_b.j_first + 1) * row;
    static thread_local std::vector<double> send_buf, recv_buf;
    send_buf.resize(my_cnt * 7);
    recv_buf.resize(static_cast<std::size_t>(total_one) * 7);
    for (int n = 0; n < 7; ++n) {
      std::memcpy(send_buf.data() + static_cast<std::size_t>(n) * my_cnt,
                  vecs[n]->data() + my_off, my_cnt * sizeof(double));
    }
    MPI_Allgatherv(send_buf.data(), static_cast<int>(my_cnt * 7), MPI_DOUBLE,
                   recv_buf.data(), counts.data(), displs.data(), MPI_DOUBLE,
                   ModelComm());
    for (int r = 0; r < mpi_size; ++r) {
      const DynamoMagBand b = DynamoMagBandFor(mpi_size, r, nmlat);
      const std::size_t r_off = static_cast<std::size_t>(b.j_first - 1) * row;
      const std::size_t r_cnt =
          static_cast<std::size_t>(b.j_last - b.j_first + 1) * row;
      const double* src = recv_buf.data() + displs[r];
      for (int n = 0; n < 7; ++n) {
        std::memcpy(vecs[n]->data() + r_off,
                    src + static_cast<std::size_t>(n) * r_cnt,
                    r_cnt * sizeof(double));
      }
    }
  }

  // ---- complete_integrals (pdynamo.F:1246-1670, serial equivalent) ----
  // Pointer table for the 7 fields to handle folding/periodic/polar values uniformly.
  std::vector<double*> flds = {&f.zigm11[0], &f.zigm22[0], &f.zigmc[0],
                               &f.zigm2[0],  &f.rim1[0],   &f.rim2[0],
                               &f.zigm1[0]};

  // Equatorial boundary values (feq_jpm1: index1=eq+1, index2=eq-1; includes periodic col).
  // feq_jpm1 caches raw fieldline values (before corfac/folding) for reuse by rhspde.
  {
    std::vector<double> feq1(7), feq2(7);
    for (int i = 1; i <= nmlonp1; ++i) {
      const int isrc = (i == nmlonp1) ? 1 : i;  // feq(nmlonp1)=feq(1)
      for (int n = 0; n < 7; ++n) {
        feq1[n] = flds[n][a.i2(isrc, nmlath + 1)];
        feq2[n] = flds[n][a.i2(isrc, nmlath - 1)];
        f.feq_jpm1[(static_cast<std::size_t>(i - 1) * 2 + 0) * 7 + n] = feq1[n];
        f.feq_jpm1[(static_cast<std::size_t>(i - 1) * 2 + 1) * 7 + n] = feq2[n];
      }
      const double c_p = 0.125, c_h = 0.060;
      f.zigm11[a.i2(i, nmlath)] = c_p * (feq1[0] + feq2[0]);
      f.zigm22[a.i2(i, nmlath)] = c_p * (feq1[1] + feq2[1]);
      f.zigmc[a.i2(i, nmlath)] = c_p * (feq1[2] + feq2[2]);
      f.zigm2[a.i2(i, nmlath)] = c_h * (feq1[3] + feq2[3]);
      f.rim1[a.i2(i, nmlath)] = c_h * (feq1[4] + feq2[4]);
      f.rim2[a.i2(i, nmlath)] = c_h * (feq1[5] + feq2[5]);
      f.zigm1[a.i2(i, nmlath)] = c_h * (feq1[6] + feq2[6]);
      // Cowling boundary condition (Richmond 1995 eq. 5.30)
      const double z2 = f.zigm2[a.i2(i, nmlath)];
      const double zc = f.zigmc[a.i2(i, nmlath)];
      const double z22 = f.zigm22[a.i2(i, nmlath)];
      f.zigm11[a.i2(i, nmlath)] += (z2 - zc) * (z2 + zc) / z22;
      f.rim1[a.i2(i, nmlath)] -= (z2 - zc) / z22 * f.rim2[a.i2(i, nmlath)];
    }
  }

  // corfac scaling (j=2..nmlat-1, skipping both poles).
  for (int j = 2; j <= nmlat - 1; ++j) {
    const double corfac = in.rcos0s[j - 1] / in.dt1dts[j - 1];
    for (int i = 1; i <= nmlonp1; ++i) {
      f.zigm11[a.i2(i, j)] *= corfac;
      f.zigm22[a.i2(i, j)] /= corfac;
      f.rim1[a.i2(i, j)] /= in.dt1dts[j - 1];
      f.rim2[a.i2(i, j)] /= in.rcos0s[j - 1];
    }
  }

  // Polar values (fpole_jpm2: 1=j2, 2=j3, 3=j(nmlat-1), 4=j(nmlat-2); taken after corfac).
  // Cached for reuse by rhspde (rim2 is antisymmetric across the pole). All 7 fields, i=1..nmlonp1.
  {
    const int pband[4] = {2, 3, nmlat - 1, nmlat - 2};
    for (int b = 0; b < 4; ++b) {
      for (int i = 1; i <= nmlonp1; ++i) {
        for (int n = 0; n < 7; ++n) {
          f.fpole_jpm2[(static_cast<std::size_t>(i - 1) * 4 + b) * 7 + n] =
              flds[n][a.i2(i, pband[b])];
        }
      }
    }
  }

  // Polar values (fpole_jpm2: 1=j2, 2=j3, 3=j(nmlat-1), 4=j(nmlat-2); taken after corfac).
  // 4th-order extrapolation: pole = (4*avg(band1) - avg(band2))/3; antisymmetric cross-pole average for rim.
  const int zidx[5] = {0, 1, 2, 3, 6};  // zigm11,zigm22,zigmc,zigm2,zigm1
  for (int hemi = 0; hemi < 2; ++hemi) {
    const int jpole = (hemi == 0) ? 1 : nmlat;   // target polar row
    const int b1 = (hemi == 0) ? 2 : nmlat - 1;  // band1 (1 cell from pole)
    const int b2 = (hemi == 0) ? 3 : nmlat - 2;  // band2 (2 cells from pole)
    for (int n = 0; n < 5; ++n) {
      const int fi = zidx[n];
      double s1 = 0.0, s2 = 0.0;
      for (int i = 1; i <= nmlon; ++i) {
        s1 += flds[fi][a.i2(i, b1)];
        s2 += flds[fi][a.i2(i, b2)];
      }
      const double val = (4.0 * s1 - s2) / (3.0 * static_cast<double>(nmlon));
      for (int i = 1; i <= nmlonp1; ++i) flds[fi][a.i2(i, jpole)] = val;
    }
    for (int i = 1; i <= nmlon; ++i) {
      const int ii = 1 + (i - 1 + nmlon / 2) % nmlon;
      f.rim1[a.i2(i, jpole)] =
          0.5 * (f.rim1[a.i2(i, b1)] - f.rim1[a.i2(ii, b1)]);
      f.rim2[a.i2(i, jpole)] =
          0.5 * (f.rim2[a.i2(i, b1)] - f.rim2[a.i2(ii, b1)]);
    }
  }

  if (before_fold != nullptr) {
    before_fold->zigm11 = f.zigm11;
    before_fold->zigm22 = f.zigm22;
    before_fold->zigmc = f.zigmc;
    before_fold->zigm2 = f.zigm2;
    before_fold->rim1 = f.rim1;
    before_fold->rim2 = f.rim2;
    before_fold->zigm1 = f.zigm1;
  }

  // Fold southern hemisphere onto northern hemisphere (north(j) += south(nmlat+1-j),
  // j=nmlath..nmlat; equator j=nmlath adds to itself, i.e. *2).
  for (int j = nmlath; j <= nmlat; ++j) {
    const int jc = nmlat + 1 - j;
    for (int n = 0; n < 7; ++n) {
      for (int i = 1; i <= nmlonp1; ++i) {
        flds[n][a.i2(i, j)] += flds[n][a.i2(i, jc)];
      }
    }
  }

  // Longitude periodic column: col nmlonp1 = col 1.
  for (int n = 0; n < 7; ++n) {
    for (int j = 1; j <= nmlat; ++j) {
      flds[n][a.i2(nmlonp1, j)] = flds[n][a.i2(1, j)];
    }
  }

  // Flip sign of zigmc in northern hemisphere (j >= nmlath).
  for (int j = nmlath; j <= nmlat; ++j) {
    for (int i = 1; i <= nmlonp1; ++i) {
      f.zigmc[a.i2(i, j)] = -f.zigmc[a.i2(i, j)];
    }
  }

  return f;
}

std::expected<std::vector<double>, std::string> DynamoRhs(
    const DynamoRhsInput& in) {
  const int nmlat = in.nmlat;
  const int nmlon = in.nmlon;
  const int nmlonp1 = nmlon + 1;
  const int jlateq = (nmlat + 1) / 2;  // = nmlath (magnetic equator row)

  if (nmlat < 3 || nmlon < 2) {
    return std::unexpected("DynamoRhs: 网格过小");
  }
  const std::size_t n2 = static_cast<std::size_t>(nmlonp1) * nmlat;
  if (in.rim1.size() != n2 || in.rim2.size() != n2) {
    return std::unexpected("DynamoRhs: rim1/rim2 尺寸应为 nmlonp1*nmlat");
  }
  if (in.feq_jpm1.size() != static_cast<std::size_t>(nmlonp1) * 2 * 7 ||
      in.fpole_jpm2.size() != static_cast<std::size_t>(nmlonp1) * 4 * 7) {
    return std::unexpected("DynamoRhs: feq_jpm1/fpole_jpm2 尺寸不符");
  }
  if (static_cast<int>(in.rcos0s.size()) != nmlat ||
      static_cast<int>(in.dt1dts.size()) != nmlat) {
    return std::unexpected("DynamoRhs: rcos0s/dt1dts 尺寸应为 nmlat");
  }

  const Acc a{nmlonp1, 0, {}, 0};
  constexpr double kPiDyn = 3.14159265358979312;
  const double dlatm = kPiDyn / static_cast<double>(nmlat - 1);
  const double dlonm = 2.0 * kPiDyn / static_cast<double>(nmlon);

  // tint1(j) = cos(-pi/2 + (j-1)*dlatm), 1-based.
  std::vector<double> tint1(nmlat + 1);
  for (int j = 1; j <= nmlat; ++j) {
    tint1[j] = std::cos(-kPiDyn / 2.0 + (j - 1) * dlatm);
  }

  // Longitude periodic halos of rim1 (set by mp_mag_halos before rhspde):
  //   i=0 -> col nmlon; i=nmlonp1+1 -> col 2.
  auto rim1h = [&](int i, int j) -> double {
    if (i == 0) return in.rim1[a.i2(nmlon, j)];
    if (i == nmlonp1 + 1) return in.rim1[a.i2(2, j)];
    return in.rim1[a.i2(i, j)];
  };
  // feq(i,b,n)/fpole(i,b,n) accessors (1-based b, n).
  auto feq = [&](int i, int b, int n) -> double {
    return in.feq_jpm1[(static_cast<std::size_t>(i - 1) * 2 + (b - 1)) * 7 +
                       (n - 1)];
  };
  auto fpole = [&](int i, int b, int n) -> double {
    return in.fpole_jpm2[(static_cast<std::size_t>(i - 1) * 4 + (b - 1)) * 7 +
                         (n - 1)];
  };

  std::vector<double> rhs(n2, 0.0);  // rhs_nhem (southern hemisphere stays 0)

  // rim2 at npole-1 (folded across pole) and magnetic equator:
  std::vector<double> rim2_npm1(nmlonp1), rim2_meq(nmlonp1);
  for (int i = 1; i <= nmlonp1; ++i) {
    rim2_npm1[i - 1] = fpole(i, 3, 6) + fpole(i, 1, 6);
    rim2_meq[i - 1] =
        0.060 * (feq(i, 1, 6) + feq(i, 2, 6)) / in.rcos0s[jlateq - 1] * 2.0;
  }

  for (int j = 1; j <= nmlat; ++j) {
    if (j == nmlat) {
      // North pole (redundant in longitude): const = -2/nmlon * sum(rim2_npm1) / tint1(nmlat-1)
      double s = 0.0;
      for (int i = 1; i <= nmlon; ++i) s += rim2_npm1[i - 1];
      const double val = -2.0 / nmlon * s / tint1[nmlat - 1];
      for (int i = 1; i <= nmlonp1; ++i) rhs[a.i2(i, j)] = val;
    } else if (j == jlateq) {
      // Magnetic equator boundary condition:
      std::vector<double> rim2_eqp1(nmlonp1), zigm22_meq(nmlonp1),
          zigmc_meq(nmlonp1), zigm2_meq(nmlonp1), rim1_meq(nmlonp1),
          rim2_tmp(nmlonp1);
      for (int i = 1; i <= nmlonp1; ++i) {
        rim2_eqp1[i - 1] =
            feq(i, 2, 6) / in.rcos0s[j - 2] + feq(i, 1, 6) / in.rcos0s[j];
        zigm22_meq[i - 1] = 0.125 * (feq(i, 1, 2) + feq(i, 2, 2));
        zigmc_meq[i - 1] = 0.125 * (feq(i, 1, 3) + feq(i, 2, 3));
        zigm2_meq[i - 1] = 0.060 * (feq(i, 1, 4) + feq(i, 2, 4));
        rim1_meq[i - 1] = 0.060 * (feq(i, 1, 5) + feq(i, 2, 5));
        rim2_tmp[i - 1] = 0.060 * (feq(i, 1, 6) + feq(i, 2, 6));
      }
      for (int i = 1; i <= nmlonp1; ++i) {
        rim1_meq[i - 1] -= (zigm2_meq[i - 1] - zigmc_meq[i - 1]) /
                           zigm22_meq[i - 1] * rim2_tmp[i - 1];
        rim1_meq[i - 1] /= in.dt1dts[j - 1];
        rim1_meq[i - 1] *= 2.0;  // Equatorial self-folding
      }
      for (int i = 1; i <= nmlonp1; ++i) {
        double dlon;
        if (i == 1) {
          dlon = 0.5 / dlonm * (in.rim1[a.i2(i + 1, j)] - rim1_meq[nmlon - 1]);
        } else if (i == nmlonp1) {
          dlon = 0.5 / dlonm * (rim1_meq[0] - in.rim1[a.i2(i - 1, j)]);
        } else {
          dlon =
              0.5 / dlonm * (in.rim1[a.i2(i + 1, j)] - in.rim1[a.i2(i - 1, j)]);
        }
        const double dlat =
            1.0 / dlatm *
            (tint1[j] * in.rim2[a.i2(i, j)] + tint1[j + 1] * rim2_eqp1[i - 1]);
        rhs[a.i2(i, j)] = dlon + dlat;
      }
    } else if (j > jlateq) {
      // Northern hemisphere (non-pole, non-equator); southern hemisphere stays 0.
      for (int i = 1; i <= nmlonp1; ++i) {
        double val = 1.0 / (dlonm * tint1[j]) * 0.5 *
                     (rim1h(i + 1, j) - rim1h(i - 1, j));
        if (j == jlateq + 1) {
          val += 1.0 / (dlatm * tint1[j]) * 0.5 *
                 (in.rim2[a.i2(i, j + 1)] * tint1[j + 1] -
                  rim2_meq[i - 1] * tint1[j - 1]);
        } else {
          val += 1.0 / (dlatm * tint1[j]) * 0.5 *
                 (in.rim2[a.i2(i, j + 1)] * tint1[j + 1] -
                  in.rim2[a.i2(i, j - 1)] * tint1[j - 1]);
        }
        rhs[a.i2(i, j)] = val;
      }
    }
  }

  // Multiply by Earth radius in meters. Fortran writes rhs *= r0*1e-2 where cons r0 is in cm
  // (6.46122e8), giving 6.46122e6 m. Here r0 is in km, so meters is r0*1e3.
  // Field-line length in km is 1e5 smaller than in cm, so rim and zigm scale identically and
  // cancel in phi = rhs/coef; if multiplied by r0*1e-2 here, the low-lat wind dynamo solution would be 1e5 too small.
  for (double& v : rhs) v *= in.r0 * 1.0e3;

  return rhs;
}

std::vector<double> RhsNhemToGlb(const std::vector<double>& rhs_nhem, int nmlat,
                                 int nmlon) {
  const int nmlonp1 = nmlon + 1;
  const int jlateq = (nmlat + 1) / 2;
  const Acc a{nmlonp1, 0, {}, 0};
  std::vector<double> rhs_glb(static_cast<std::size_t>(nmlonp1) * nmlat, 0.0);
  for (int j = 1; j <= nmlat; ++j) {
    if (j == nmlat) {
      // North pole -> equator row
      for (int i = 1; i <= nmlonp1; ++i) {
        rhs_glb[a.i2(i, jlateq)] = rhs_nhem[a.i2(i, j)];
      }
    } else if (j == jlateq) {
      // Equator -> south pole row
      for (int i = 1; i <= nmlonp1; ++i) {
        rhs_glb[a.i2(i, 1)] = rhs_nhem[a.i2(i, j)];
      }
    } else if (j > jlateq) {
      // Northern hemisphere -> southern hemisphere index
      const int jj = j - jlateq + 1;
      for (int i = 1; i <= nmlonp1; ++i) {
        rhs_glb[a.i2(i, jj)] = rhs_nhem[a.i2(i, j)];
      }
    }
  }
  return rhs_glb;
}

}  // namespace tiegcm
