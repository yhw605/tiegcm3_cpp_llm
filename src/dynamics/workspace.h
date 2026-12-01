#ifndef TIEGCM_DYNAMICS_WORKSPACE_H_
#define TIEGCM_DYNAMICS_WORKSPACE_H_

#include "field.h"
#include "grid.h"
#include "surface.h"

namespace tiegcm {

// dt and its direct inputs. Index ranges match State's local fields, without a time dimension.
struct ThermalWorkspace {
  ThermalWorkspace(const Grid& grid, int lon0, int lon1, int lat0, int lat1);

  // Previous-step lower boundaries from source history; updated to the newly used
  // boundaries at the end of dt/duv.
  Surface tlbc;
  Surface ulbc;
  Surface vlbc;
  Surface ulbc_nm;
  Surface vlbc_nm;
  Surface tlbc_nm;
  // New boundaries from tuvz_lbc for this step. dt reads t_lbc and z_lbc;
  // u_lbc and v_lbc are kept for duv.
  Surface t_lbc;
  Surface u_lbc;
  Surface v_lbc;
  Surface z_lbc;

  // Module variable chi from chapman.F:71 (solar zenith angle, radians), indexed
  // (i, lat). Chapman recomputes it per latitude band and originally discards it;
  // opflux in oplus (oplus.F:287-295) checks it against 80/100 deg thresholds, so
  // it is retained here. Fortran declares (nlonp4,-1:nlat+2), but reads/writes
  // only occur on i=lon0:lon1, j=lat0:lat1, matching Surface's shape.
  Surface chi;
  // qteaur (nlonp4,nlat) from aurora.F:180. Stays 0 when aurora is off; when on,
  // written at every latitude and added by settei to upper-boundary heat flux
  // fed/fen. Used only on lon0:lon1, lat0:lat1.
  Surface qteaur;
  // 2D surfaces for mkdiag_CUSP/DRIZZLE/ALFA/NFLUX/EFLUX. CUSP includes ec; DRIZZLE includes ed.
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
  // Output of qjoule_ti (qjoule.F:9-90): ion Joule heating fed into settei, up
  // to lev1-1 only. Like qji_tn, it is 3D with no time level; when E=0,
  // ui/vi/wi=0, yet it remains nonzero (neutral wind and O+ partial pressure
  // driving terms persist).
  Field<3> qji_ti;
  // Secondary history diagnostics. Meaningful only after producers run; writers
  // leave them undefined on echo frames before those routines execute.
  Field<3> co2_cool;
  Field<3> no_cool;
  Field<3> heating;
  Field<3> den;
  // 3D diagnostics from dyndiag (computed only when amie is active, Fortran
  // iamie>0 gate). Full column including top-level column integral (*1e-11),
  // interior levels *1e-9—matching Fortran's mixed scaling.
  // 10 secondary history names from amieoutput (excluding DEN_TEC, where Fortran
  // writes an unassigned array—not reproduced): ped/hall_sec copy sigma + top-level
  // height integral; qjoule_sec uses qji_tn; work/wtot/fwindu/v/famieu/v are
  // produced by this kernel's current formulas, with column integrals at top level.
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
  // FWIND/FAMIE from amieoutput (current-step FAC output for addfld; no halos needed).
  Field<3> fwind_sec;
  Field<3> famie_sec;
  // QJH_TOT = qamie+qwind (local component from amieoutput.F, for addfld).
  Field<3> qjh_tot_sec;
};

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_WORKSPACE_H_
