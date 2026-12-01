#ifndef TIEGCM_CORE_STATE_H_
#define TIEGCM_CORE_STATE_H_

#include <utility>

#include "field.h"
#include "grid.h"

namespace tiegcm {

// Prognostic fields and 3D diagnostics from fields.F. Short names match the
// arrays allocated in fields.F. When constructed with only Grid, allocates
// for a single rank; when lon0..lat1 are given, adds a 2-cell halo on each side.
struct State {
  explicit State(const Grid& grid);
  State(const Grid& grid, int lon0, int lon1, int lat0, int lat1);

  void SwapTime() {
    std::swap(itp, itc);
    itp_halos_valid = false;
  }

  Field<4> tn;
  Field<4> un;
  Field<4> vn;
  Field<4> o2;
  Field<4> o1;
  Field<4> he;
  Field<4> op;
  Field<4> n2d;
  Field<4> n4s;
  Field<4> no;
  Field<4> ar;
  Field<4> ti;
  Field<4> te;
  Field<4> ne;
  Field<4> omega;
  Field<4> o2p;
  Field<4> z;
  Field<4> poten;
  Field<4> tn_nm;
  Field<4> un_nm;
  Field<4> vn_nm;
  Field<4> o2_nm;
  Field<4> o1_nm;
  Field<4> he_nm;
  Field<4> op_nm;
  Field<4> n2d_nm;
  Field<4> n4s_nm;
  Field<4> no_nm;
  Field<4> ar_nm;
  Field<4> mbar;
  Field<4> barm;
  Field<4> xnmbar;
  Field<4> xnmbari;
  Field<4> scht;
  Field<4> schti;
  Field<4> vc;

  // 3D quantities corresponding to the (levd0:levd1, lond0:lond1, latd0:latd1)
  // arrays at fields.F:108-117, i.e. (1:nlev, lon0-2:lon1+2, lat0-2:lat1+2)
  // with no time dimension. Their domain and halos match the 4D fields above
  // exactly, so ExchangeHalo3d operates on them directly.
  // Field's constructor zero-initializes them, which is also the initial value
  // needed for the E=0 fallback configuration.
  //
  // wn is produced by calc_wn (advance.F:969), computed only when idynamo>0 and
  // fed only to dynamo_inputs (advance.F:637-647). It is NOT the history
  // variable WN: that is computed on the fly by filter_w (swdot.F:57-64) +
  // mkdiag_WN from OMEGA and Z (diags.F:1170). Thus under E=0 (dynamo=0), wn
  // stays 0 while output WN is non-zero.
  Field<3> wn;
  Field<3> ui;  // Next three: ExB ion drift velocities from ionvel (WP3)
  Field<3> vi;
  Field<3> wi;
  Field<3> ex;  // Next four: geographic electric field from pefield/pthreed (WP7)
  Field<3> ey;
  Field<3> ez;
  Field<3> etot;
  Field<3> ped;   // Next six: outputs of lamdas (WP3). Named lam1 in fields.F,
  Field<3> hall;  // and lamda1 as a dummy arg in lamdas.F; lamda2 is local to
  Field<3> lam1;  // lamdas and not written to history, so it is omitted here.
  Field<3> lam2;  // Hall ion drag. Local in lamdas; needed by secondary history LAMDA_HAL.
  Field<3>
      q1;  // Electrojet turbulent heating. Defined on half-levels; top level stays 0. Read by settei's et branch.
  Field<3> q2;
  Field<3> lxx;
  Field<3> lyy;
  Field<3> lxy;
  Field<3> lyx;

  // N2 mixing ratio, recomputed each step at addiag.F:78 as 1-O2-O1-He on
  // interior points. Originally in ThermalWorkspace (only interior points used
  // by cpktkm/chapman/qrj/newton), promoted to State because the three halo
  // exchanges at dynamics.F:320-323 operate on it.
  // Correction to an earlier note: although elden declares its dummy arg as
  // lon0-2:lon1+2, its loop only runs i=lon0:lon1 (elden.F:78), so elden does
  // not consume longitude halos; oplus is what needs populated halos. This holds
  // the raw addiag value; the comp.F:979 small floor waits for WP5's comp.
  Field<3> n2;

  // Minor ion number densities (cm^-3) with no time dimension (matching Fortran's
  // nplus/n2p/nop(levd0,lond0,lat)). Written by elden (WP3-3) and read by
  // lamdas as ne=op+o2p+nplus+n2p+nop; both loop only lon0:lon1, so halos are
  // unused. Fortran never writes top level k=nlevp1; we keep the constructor's 0,
  // matching Fortran's field_initval.
  Field<3> nplus;
  Field<3> n2p;
  Field<3> nop;

  // Steady-state O+(2P) / O+(2D) number densities from oplus (3D outputs at
  // dynamics.F:347-348), used by elden as N2+/O2+ sources (elden.F:107/117-118).
  // Also no time level, interior points only; stays 0 until oplus (WP3-4) is wired.
  Field<3> xiop2p;
  Field<3> xiop2d;

  // Field-aligned ion drag from oplus (Fe/Fn at oplus.F:1153-1156; 3D outputs
  // at dynamics.F:349-350): Fa = 353*k_B*D*sin(I)/(367*m_p*xnmbar) is the O+
  // partial pressure gradient, and Fe/Fn are its geomagnetic north/east
  // projections. Consumed by duv's un/vn drag (duv.F:169/172), so they are
  // non-zero even when E=0; UN/VN cannot be validated until these are wired.
  // Written only on the final substep (oplus.F:108-114), no time level, interior only.
  Field<3> fe;
  Field<3> fn;

  // 0 is the previous time level, 1 is the current time level.
  int itp = 0;
  int itc = 1;
  bool itp_halos_valid = false;
};

}  // namespace tiegcm

#endif  // TIEGCM_CORE_STATE_H_
