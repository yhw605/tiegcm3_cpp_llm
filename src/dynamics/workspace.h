#ifndef TIEGCM_DYNAMICS_WORKSPACE_H_
#define TIEGCM_DYNAMICS_WORKSPACE_H_

#include "field.h"
#include "grid.h"
#include "surface.h"

namespace tiegcm {

// dt 及其直接输入。下标范围与 State 的局部场相同，没有时间维。
struct ThermalWorkspace {
  ThermalWorkspace(const Grid& grid, int lon0, int lon1, int lat0, int lat1);

  // 上一时刻的底边界，来自源历史，dt/duv 结束时改成刚用过的新边界。
  Surface tlbc;
  Surface ulbc;
  Surface vlbc;
  Surface ulbc_nm;
  Surface vlbc_nm;
  Surface tlbc_nm;
  // 本步 tuvz_lbc 的新边界。dt 读 t_lbc 和 z_lbc；u_lbc、v_lbc 留给 duv。
  Surface t_lbc;
  Surface u_lbc;
  Surface v_lbc;
  Surface z_lbc;

  // chapman.F:71 的模块量 chi（太阳天顶角，弧度），下标 (i, lat)。Chapman 每
  // 个纬度带算一遍，原来算完就丢；oplus 的 opflux（oplus.F:287-295）要按 80/100
  // 度的判据取它，所以留在这里。Fortran 的声明是 (nlonp4,-1:nlat+2)，但写与读
  // 都只在 i=lon0:lon1、j=lat0:lat1，与 Surface 的形状一致。
  Surface chi;
  // aurora.F:180 的 qteaur（nlonp4,nlat）。aurora 关着时保持 0；开着时每个
  // 纬度都写，settei 把它加进上边界热流 fed/fen。只在 lon0:lon1、lat0:lat1 上用。
  Surface qteaur;
  // mkdiag_CUSP/DRIZZLE/ALFA/NFLUX/EFLUX 的二维面。CUSP 已乘 ec，DRIZZLE 已乘 ed。
  Surface cusp;
  Surface drizzle;
  Surface alfa;
  Surface nflux;
  Surface eflux;

  Field<3> zg;
  Field<3> cp;
  Field<3> kt;
  Field<3> km;
  Field<3> cool_imp;
  Field<3> cool_exp;
  Field<3> fnrh;
  Field<3> fkmh;
  Field<3> kldt;
  Field<3> kldu;
  Field<3> kldv;
  Field<3> kldo2;
  Field<3> kldo1;
  Field<3> kldhe;
  Field<3> hdt;
  Field<3> hdu;
  Field<3> hdv;
  Field<3> hdo2;
  Field<3> hdo1;
  Field<3> hdhe;
  Field<3> rkm12;
  Field<3> rk1;
  Field<3> rk2;
  Field<3> rk3;
  Field<3> rk19;
  Field<3> rk20;
  Field<3> rk25;
  Field<3> ra1;
  Field<3> ra2;
  Field<3> ra3;
  Field<3> beta1;
  Field<3> beta2;
  Field<3> beta3;
  Field<3> beta5;
  Field<3> beta8;
  Field<3> beta9;
  Field<3> beta9n;
  Field<3> beta17;
  Field<3> tvib;
  Field<3> vo2;
  Field<3> vo1;
  Field<3> vn2;
  Field<3> sco2;
  Field<3> sco1;
  Field<3> scn2;
  Field<3> qtotal;
  Field<3> rj;
  Field<3> qtef;
  Field<3> qo2p;
  Field<3> qop;
  Field<3> qn2p;
  Field<3> qnp;
  Field<3> qnop;
  Field<3> qop2p;
  Field<3> qop2d;
  Field<3> qji_tn;
  // qjoule_ti 的产物（qjoule.F:9-90）：进 settei 的离子焦耳加热，只到 lev1-1。
  // 与 qji_tn 同为三维、无时间层；E=0 时 ui/vi/wi=0，它并不为 0（中性风与
  // O+ 部分压驱动的项还在）。
  Field<3> qji_ti;
  // 次历史诊断。生产者写完才有意义：回显帧还没跑到那一步时写出方不定义它们。
  Field<3> co2_cool;
  Field<3> no_cool;
  Field<3> heating;
  Field<3> den;
  // dyndiag 的 3D 诊断（只有 amie active 才算，Fortran 的 iamie>0 门）。
  // 整列含顶层柱积分（*1e-11），中间层 *1e-9——Fortran 原样混量级。
  // amieoutput 的 10 个次历史名（DEN_TEC 除外，Fortran 写的是从未赋值的数组，
  // 不复现）：ped/hall_sec 走 sigma 拷贝 + 顶层高度积分；qjoule_sec 走 qji_tn；
  // work/wtot/fwindu/v/famieu/v 由本核的电流公式产出，顶层是柱积分。
  Field<3> qamie_sec;
  Field<3> qwind_sec;
  Field<3> ped_sec;
  Field<3> hall_sec;
  Field<3> qjoule_sec;
  Field<3> work_sec;
  Field<3> wtot_sec;
  Field<3> fwindu_sec;
  Field<3> fwindv_sec;
  Field<3> famieu_sec;
  Field<3> famiev_sec;
  // amieoutput 的 FWIND/FAMIE（FAC 本步输出，addfld 用；晕区不需要）。
  Field<3> fwind_sec;
  Field<3> famie_sec;
  // QJH_TOT = qamie+qwind（amieoutput.F 的局部分量，addfld 用）。
  Field<3> qjh_tot_sec;
};

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_WORKSPACE_H_
