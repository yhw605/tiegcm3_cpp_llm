#ifndef TIEGCM_COMPOSITION_QJNNO_H_
#define TIEGCM_COMPOSITION_QJNNO_H_

#include "constants.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// qjnno.F: neutral gas heating from N and NO chemistry, **accumulated** into
// the same work->qtotal used by qrj/qinite/qjion (`use qrj_module, only: qtotal`
// at qjnno.F:15). The file header comment mentions "and O2 dissociation", but
// the routine body contains no dissociation term — it only modifies qtotal.
//
// Matches the per-latitude call at dynamics.F:648-658, ordered after minor_ar
// (616) and before qjion (666); since both accumulate, Fortran's ordering only
// affects floating-point summation order.
//
// Check time levels entry by entry to avoid being misled by variable names
// (dynamics.F:650-656): `n2d` uses **itc** (line 655 comment "from comp_n2d",
// i.e., what minor_n2d just wrote in this step), whereas `no` (653) and `n4s`
// (654) use **itp** — this routine does not use the itc level written by
// minor_no/minor_n4s in this step, needing the previous step's values instead.
// o2/o1/ne/xnmbar also use itp.
//
// beta1/beta2/beta3/beta5 come from chemrates_tdep (`work`), while beta4/beta6
// are scalar constants in chemrates.h (absent from qjnno.F:12-14's `use` list
// because Fortran accesses chemrates_module parameters directly). The beta5
// lower-boundary term is written `beta5*0.5*(ne(k)+ne(k+1))*2.38/xnmbar(k)`:
// the entire expression is multiplied by xnmbar outside, and only this term
// divides it back out.
void NoChemistryHeating(const DerivedConstants& constants, const State& state,
                        int time_level, int lev0, int lev1, int lon0, int lon1,
                        int lat, ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_QJNNO_H_
