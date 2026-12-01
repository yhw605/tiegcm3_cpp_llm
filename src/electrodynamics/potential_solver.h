#ifndef TIEGCM_ELECTRODYNAMICS_POTENTIAL_SOLVER_H_
#define TIEGCM_ELECTRODYNAMICS_POTENTIAL_SOLVER_H_

#include <expected>
#include <string>
#include <vector>

namespace tiegcm {

// 9-point linear system solved by the pdynamo potential equation
// (`pdynamo.F/solver` + mudpack `mudmod`).
//
// The domain is the northern hemisphere magnetic grid: longitude i=0..nmlon-1
// (periodic with period nmlon; Fortran i=1..nmlon, where column nmlon+1 is the
// periodic copy of i=0), latitude j=0..nmlat0-1 (j=0 magnetic equator,
// j=nmlat0-1 north pole; Fortran nmlat0=(nmlat+1)/2).
//
// Interior equation (Fortran `solver` residual form, pdynamo.F:3886-3895):
//     Σ_{slot} cofum(i,j,slot)·φ(neighbor_slot) = rhs(i,j)
// 9 slots (0-based) and neighbor offsets:
//     0=E(i+1,j)   1=NE(i+1,j+1)  2=N(i,j+1)   3=NW(i-1,j+1)  4=W(i-1,j)
//     5=SW(i-1,j-1) 6=S(i,j-1)    7=SE(i+1,j-1) 8=center(i,j)
// Longitude neighbors wrap modulo nmlon; out-of-bounds latitude neighbors (e.g.,
// j-1 at the equator row j=0) are omitted, matching Fortran's even-symmetry
// folding where slots 6/7/8 (1-based) on the equator row are always 0.
// The north pole row j=nmlat0-1 is Dirichlet: φ(i,pole)=pole_phi(i) (matching
// mudpack nyd=1, where `edges` turns the row into the identity and `stenmd` sets
// the RHS to k·phihm_pole).
struct PotentialSystem {
  int nmlon = 0;   // Number of periodic longitude unknowns (Fortran nmlon)
  int nmlat0 = 0;  // Number of rows from equator to north pole (Fortran nmlat0)
  // cofum: nmlon*nmlat0*9, row-major [(j*nmlon+i)*9 + slot] (unmodified stencil,
  // i.e., cofum before mudmod; polar row is overwritten by Dirichlet, arbitrary).
  std::vector<double> cofum;
  // rhs: nmlon*nmlat0, = c0(i,j,10), row-major [j*nmlon+i] (polar row overwritten by pole_phi).
  std::vector<double> rhs;
  // pole_phi: nmlon, north-pole Dirichlet potential (= phihm(i,nmlat), in V).
  std::vector<double> pole_phi;

  double Cof(int i, int j, int slot) const {
    return cofum[(static_cast<std::size_t>(j) * nmlon + i) * 9 + slot];
  }
  double Rhs(int i, int j) const {
    return rhs[static_cast<std::size_t>(j) * nmlon + i];
  }
};

struct PotentialSolution {
  // phi: nmlon*nmlat0, row-major [j*nmlon+i], in V (j=0 equator -> j=nmlat0-1 north pole).
  std::vector<double> phi;
  // phi_full: nmlon*nmlat, full-latitude symmetric mirror (nmlat=2*nmlat0-1),
  // row-major [jf*nmlon+i]. Matches rim_glb(i,48+j)=rim_glb(i,50-j)=φ(i,j):
  // jf=48+j0 is northern hemisphere, jf=48-j0 is southern hemisphere
  // (jf=48 shared equator, jf=0 south pole, jf=nmlat-1 north pole).
  std::vector<double> phi_full;
};

// pdynamo potential equation solver. Solves the 9-point system directly with
// Eigen SparseLU, replacing mudpack multigrid (mudpack isolve=2 converges to
// the same unmodified system up to ~1% tolerance; direct solve gives the exact
// solution). Final-stage pure C++ implementation without a mudpack Fortran backend.
class PotentialSolver {
 public:
  [[nodiscard]] static std::expected<PotentialSolution, std::string> Solve(
      const PotentialSystem& sys);

  // Multi-rank (ModelComm) parallel solve: replaces Rank-0-only full-domain
  // banded LU with P-way block-tridiagonal Schur-complement factorization
  // (preserving double direct-solve precision ~1e-14 while eliminating idle wait
  // on 15 cores). Falls back automatically to Rank-0 Solve + MPI_Bcast when
  // rank count or latitude rows are insufficient.
  [[nodiscard]] static std::expected<PotentialSolution, std::string>
  SolveParallel(const PotentialSystem& sys);
};

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_POTENTIAL_SOLVER_H_
