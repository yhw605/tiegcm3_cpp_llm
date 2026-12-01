#include "workspace.h"

#include <array>

#include "constants.h"

namespace tiegcm {
namespace {

Field<3> MakeVolume(const Grid& grid, int lon0, int lon1, int lat0, int lat1) {
  const std::array<int, 3> first = {1, lon0 - 2, lat0 - 2};
  const std::array<int, 3> last = {grid.Nlevp1(), lon1 + 2, lat1 + 2};
  return Field<3>(first, last);
}

}  // namespace

ThermalWorkspace::ThermalWorkspace(const Grid& grid, int lon0, int lon1,
                                   int lat0, int lat1)
    : tlbc(lon0, lon1, lat0, lat1),
      ulbc(lon0, lon1, lat0, lat1),
      vlbc(lon0, lon1, lat0, lat1),
      ulbc_nm(lon0, lon1, lat0, lat1),
      vlbc_nm(lon0, lon1, lat0, lat1),
      tlbc_nm(lon0, lon1, lat0, lat1),
      t_lbc(lon0, lon1, lat0, lat1),
      u_lbc(lon0, lon1, lat0, lat1),
      v_lbc(lon0, lon1, lat0, lat1),
      z_lbc(lon0, lon1, lat0, lat1),
      chi(lon0, lon1, lat0, lat1),
      qteaur(lon0, lon1, lat0, lat1),
      cusp(lon0, lon1, lat0, lat1),
      drizzle(lon0, lon1, lat0, lat1),
      alfa(lon0, lon1, lat0, lat1),
      nflux(lon0, lon1, lat0, lat1),
      eflux(lon0, lon1, lat0, lat1),
      zg(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      cp(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      kt(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      km(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      cool_imp(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      cool_exp(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      fnrh(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      fkmh(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      kldt(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      kldu(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      kldv(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      kldo2(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      kldo1(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      kldhe(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      hdt(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      hdu(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      hdv(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      hdo2(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      hdo1(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      hdhe(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      rkm12(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      rk1(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      rk2(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      rk3(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      rk19(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      rk20(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      rk25(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      ra1(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      ra2(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      ra3(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      beta1(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      beta2(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      beta3(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      beta5(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      beta8(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      beta9(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      beta9n(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      beta17(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      tvib(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      vo2(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      vo1(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      vn2(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      sco2(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      sco1(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      scn2(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qtotal(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      rj(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qtef(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qo2p(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qop(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qn2p(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qnp(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qnop(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qop2p(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qop2d(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qji_tn(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qji_ti(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      co2_cool(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      no_cool(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      heating(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      den(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qamie_sec(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qwind_sec(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      ped_sec(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      hall_sec(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qjoule_sec(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      work_sec(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      wtot_sec(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      fwindu_sec(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      fwindv_sec(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      famieu_sec(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      famiev_sec(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      fwind_sec(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      famie_sec(MakeVolume(grid, lon0, lon1, lat0, lat1)),
      qjh_tot_sec(MakeVolume(grid, lon0, lon1, lat0, lat1)) {
  z_lbc.Fill(BackgroundGeopotential());
}

}  // namespace tiegcm
