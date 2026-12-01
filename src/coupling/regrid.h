#ifndef TIEGCM_ELECTRODYNAMICS_REGRID_H_
#define TIEGCM_ELECTRODYNAMICS_REGRID_H_

#include <array>
#include <span>
#include <vector>

namespace tiegcm {

// ESMF bilinear regridding (REGRIDMETHOD_BILINEAR + POLEMETHOD_ALLAVG on the
// ESMF side) implemented over serial global arrays, used by default for both
// geo->mag and mag->geo production paths (`TIEGCM_OWN_REGRID=0` falls back to
// ESMF apply). **Weights do not rely on analytic formulas**: several synthetic
// source fields are run through full-field apply to invert ESMF's own four
// weights from moments (AttachEsmfWeights / DeriveEsmfWeights), so differences
// against ESMF are at rounding level -- 2.5 deg (144x72) -> magnetic grid
// (81x97) across 7 fields has max relative diff 1.7e-11 (doc 20, sec 6.96-6.97).
// The analytic formula ((i0,j0,fx,fy) below) serves only as fallback at points
// whose support cannot be inverted; re-verify all 7 fields with
// `TIEGCM_REGRID_CHECK=1` if changing placement rules.
//
// Coordinates are in degrees. 2D coordinates are ordered (j-1)*nlon+(i-1), j
// south-to-north, i west-to-east. Regular lon-lat sources use index formulas;
// curvilinear sources (geographic coords of the magnetic grid) solve for the
// bilinear parameters inside each source cell via Newton's method. When a
// destination point falls outside the source latitude range, ESMF convention
// applies: treat the source grid as adding a "pole node" at +-90 deg whose
// value is the full-ring average of the outermost latitude circle, then evaluate
// the surface parameter on this degenerate cell ("two nodes on outermost circle
// + two pole nodes") -- the mixing fraction for the ring average is that
// surface parameter t, not the linear ratio of overshoot (which differs by
// 2e-4, causing 1e-5 field errors, sec 6.97).
struct RegridMap {
  int src_nlon = 0;
  int src_nlat = 0;
  int n_dst = 0;
  // Per destination point: pole_row >= 0 means the point is outside the source
  // latitude range, taking ring_w[d] times the source latitude ring average plus
  // (1-ring_w[d]) times the value clamped to that circle and interpolated in
  // longitude; otherwise only i0/j0 (0-based) and fx/fy are used. East/north
  // neighbors wrap periodically in longitude.
  std::vector<int> pole_row;
  std::vector<int> i0, j0;
  std::vector<double> fx, fy;
  std::vector<double> ring_w;
  // Row stride when destination points are row-packed (global map = out_nlon).
  // 0 indicates only ApplyRegrid is used.
  int dst_nlon = 0;
  // ESMF bilinear assigns weights **per cell** for curvilinear destination
  // grids (unfudge uses the four corners of the destination cell), which our
  // point-located analytic rule cannot reproduce along the seam column. The
  // weights below are inverted from the ESMF route itself (AttachEsmfWeights);
  // when non-empty and the first component is finite, they take precedence.
  // Polar ring-average points remain NaN and fall back to the analytic rule.
  std::vector<std::array<double, 4>> esmf_w;
};

// Values at destination points for the synthetic source fields used to invert
// weights (n_dst values each, single level). Source fields are 1, col index,
// row index, col*row, row^2, col^2; at the seam cell (i0 is the easternmost
// column), the east neighbor is column 0, making col index discontinuous, so
// column-related fields provide two encodings (*_a uses c, *_b uses (c+1) mod nlon).
struct WeightMoments {
  std::span<const double> one;
  std::span<const double> col_a, col_b;
  std::span<const double> row;
  std::span<const double> cross_a, cross_b;
  std::span<const double> rowsq;
  std::span<const double> colsq_a, colsq_b;
};

// Invert the four weights (w00,w10,w11,w01) for each destination point from the
// moments above: under the assumption that the support is exactly
// (i0..i0+1)x(j0..j0+1), the first four give a closed-form solution, and the
// two quadratic moments act as a **support check** (a mismatch means ESMF's
// support is not just these four cells, so that point falls back to analytic
// weights). Points outside the source latitude range that use the pole-node
// rule are left unfilled as NaN. Returns the count of successfully inverted points.
int AttachEsmfWeights(RegridMap* map, const WeightMoments& mom);

// When the source is a curvilinear grid (geographic coords of the magnetic
// grid), no analytic lookup formula exists -- searching source cells one by
// one takes tens of seconds at map construction. This routine infers the
// support from moments too: ratios of the two first-order moments give `i0+fx`
// and `j0+fy`, whose floors yield the candidate cell; after solving for the
// four weights and checking against the two quadratic moments, mismatches retry
// adjacent candidate cells and the alternate column encoding (the seam cell is
// only continuous under encoding b). Requires `map` to already have
// src_nlon/src_nlat/n_dst set; i0/j0 are written here. Returns the count of
// **failed** points (failed points keep NaN in esmf_w and cannot be used).
int DeriveEsmfSupport(RegridMap* map, const WeightMoments& mom);

// src_lon/src_lat have length src_nlon*src_nlat. dst is also ordered by point, length n_dst.
[[nodiscard]] RegridMap BuildBilinearMap(int src_nlon, int src_nlat,
                                         std::span<const double> src_lon_deg,
                                         std::span<const double> src_lat_deg,
                                         std::span<const double> dst_lon_deg,
                                         std::span<const double> dst_lat_deg);

// Regrid only a rectangle on the global map (`ApplyRegridRect`): destination
// points are specified by 1-based inclusive model i/j ranges with row stride
// `map.dst_nlon`; the source array may carry periodic columns (`src_stride` >
// src_nlon, e.g., nmlonp1 on the magnetic grid), and only `nlev_out` levels
// starting at `k_first` are extracted -- destination layout is
// ((j-j_first)*(i_last-i_first+1)+(i-i_first))*nlev_out+k. Weights at a given
// destination point match the full-domain apply (doc 20, sec 6.72), saving
// both full-domain apply and the two-pass "full-field + extract-levels" copy.
void ApplyRegridRect(const RegridMap& map, int src_stride, int src_nlev,
                     int k_first, int nlev_out, int i_first, int i_last,
                     int j_first, int j_last, std::span<const double> src,
                     std::span<double> dst);
void ApplyRegridRectBatch(const RegridMap& map, int src_stride, int src_nlev,
                          int k_first, int nlev_out, int i_first, int i_last,
                          int j_first, int j_last, int nfields,
                          const double* const* srcs, double* const* dsts);

// Horizontal points of src match the map, with level k fastest:
// ((j-1)*nlon+(i-1))*nlev+(k-1). nlev=1 is 2D. dst has the same layout with map.n_dst points.
void ApplyRegrid(const RegridMap& map, int nlev, std::span<const double> src,
                 std::span<double> dst);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_REGRID_H_
