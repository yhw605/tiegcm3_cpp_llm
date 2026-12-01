#include "state.h"

#include <array>

namespace tiegcm {
namespace {

Field<4> MakeField(const Grid& grid, int lon0, int lon1, int lat0, int lat1) {
  const std::array<int, 4> first = {1, lon0 - 2, lat0 - 2, 0};
  const std::array<int, 4> last = {grid.Nlevp1(), lon1 + 2, lat1 + 2, 1};
  return Field<4>(first, last);
}

Field<3> MakeVolume(const Grid& grid, int lon0, int lon1, int lat0, int lat1) {
  const std::array<int, 3> first = {1, lon0 - 2, lat0 - 2};
  const std::array<int, 3> last = {grid.Nlevp1(), lon1 + 2, lat1 + 2};
  return Field<3>(first, last);
}

}  // namespace

State::State(const Grid& grid)
    : State(grid, 1, grid.Nlonp4(), 1, grid.Nlat()) {}

State::State(const Grid& grid, int lon0, int lon1, int lat0, int lat1)
    : tn(MakeField(grid, lon0, lon1, lat0, lat1)),
      un(MakeField(grid, lon0, lon1, lat0, lat1)),
      vn(MakeField(grid, lon0, lon1, lat0, lat1)),
      o2(MakeField(grid, lon0, lon1, lat0, lat1)),
      o1(MakeField(grid, lon0, lon1, lat0, lat1)),
      he(MakeField(grid, lon0, lon1, lat0, lat1)),
      op(MakeField(grid, lon0, lon1, lat0, lat1)),
      n2d(MakeField(grid, lon0, lon1, lat0, lat1)),
      n4s(MakeField(grid, lon0, lon1, lat0, lat1)),
      no(MakeField(grid, lon0, lon1, lat0, lat1)),
      ar(MakeField(grid, lon0, lon1, lat0, lat1)),
      ti(MakeField(grid, lon0, lon1, lat0, lat1)),
      te(MakeField(grid, lon0, lon1, lat0, lat1)),
      ne(MakeField(grid, lon0, lon1, lat0, lat1)),
      omega(MakeField(grid, lon0, lon1, lat0, lat1)),
      o2p(MakeField(grid, lon0, lon1, lat0, lat1)),
      z(MakeField(grid, lon0, lon1, lat0, lat1)),
      poten(MakeField(grid, lon0, lon1, lat0, lat1)),
      tn_nm(MakeField(grid, lon0, lon1, lat0, lat1)),
      un_nm(MakeField(grid, lon0, lon1, lat0, lat1)),
      vn_nm(MakeField(grid, lon0, lon1, lat0, lat1)),
      o2_nm(MakeField(grid, lon0, lon1, lat0, lat1)),
      o1_nm(MakeField(grid, lon0, lon1, lat0, lat1)),
      he_nm(MakeField(grid, lon0, lon1, lat0, lat1)),
      op_nm(MakeField(grid, lon0, lon1, lat0, lat1)),
      n2d_nm(MakeField(grid, lon0, lon1, lat0, lat1)),
      n4s_nm(MakeField(grid, lon0, lon1, lat0, lat1)),
      no_nm(MakeField(grid, lon0, lon1, lat0, lat1)),
      ar_nm(MakeField(grid, lon0, lon1, lat0, lat1)),
      mbar(MakeField(grid, lon0, lon1, lat0, lat1)),
      barm(MakeField(grid, lon0, lon1, lat0, lat1)),
      xnmbar(MakeField(grid, lon0, lon1, lat0, lat1)),
      xnmbari(MakeField(grid, lon0, lon1, lat0, lat1)),
      scht(MakeField(grid, lon0, lon1, lat0, lat1)),
      schti(MakeField(grid, lon0, lon1, lat0, lat1)),
      vc(MakeField(grid, lon0, lon1, lat0, lat1)),
      wn(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      ui(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      vi(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      wi(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      ex(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      ey(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      ez(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      etot(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      ped(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      hall(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      lam1(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      lam2(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      q1(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      q2(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      lxx(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      lyy(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      lxy(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      lyx(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      n2(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      nplus(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      n2p(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      nop(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      xiop2p(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      xiop2d(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      fe(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      fn(MakeVolume(grid, lon0, lon1, lat0, lat1)) {}

}  // namespace tiegcm
