#ifndef TIEGCM_ELECTRODYNAMICS_AMIE_FAC_H_
#define TIEGCM_ELECTRODYNAMICS_AMIE_FAC_H_

#include <vector>

#include "field.h"

namespace tiegcm {

// Field-aligned currents (FAC) from amieoutput.F:24-80: computes fwind/famie_sec
// (in A/m^2 from the formula) via divergence of dyndiag horizontal currents
// fwindu/v_sec and famieu/v_sec.
// Called only when amie is active (iamie>0 gate at advance.F:762-765), and must run
// after the dyndiag_bndlatlon halo exchange (inputs read lon+/-1, lat+/-1; outputs
// write only to this rank).
//
// dipmag: magnetic dip angle (radians) at each longitude of this latitude, matching dyndiag;
// sn_jm1/sn_j/sn_jp1: sine of geographic latitude j-1/j/j+1 (sn at cons.F:306);
// dlamda/dphi: longitude/latitude spacing (radians); nlat: global latitude count (for pole check).
struct AmieFacInputs {
  const Field<3>* fwindu_sec = nullptr;
  const Field<3>* fwindv_sec = nullptr;
  const Field<3>* famieu_sec = nullptr;
  const Field<3>* famiev_sec = nullptr;
  const std::vector<double>* dipmag_col = nullptr;  // length nlon (current latitude)
  double sn_jm1 = 0.0;
  double sn_j = 0.0;
  double sn_jp1 = 0.0;
  double dlamda = 0.0;
  double dphi = 0.0;
  int nlat = 0;
  int lat0 = 1;
  int lat1 = 1;
};

void AmieFacLatitude(const AmieFacInputs& in, int lev0, int lev1, int lon0,
                     int lon1, int lat, Field<3>* fwind_sec,
                     Field<3>* famie_sec);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_AMIE_FAC_H_
