! cofrm_ref.F90 — Read-only reference wrapper for Fortran apex::cofrm (to verify the C++ IgrfTable port).
!
! Performs no computation of its own: copies gb/gv (Schmidt semi-normalized and
! scaled by apex field-coefficient factors), interpolated by date from the
! hardcoded IGRF table in tiegcm/src/apex.F90, to C++.
! On the C++ side, igrf.cc reconstructs the same gb/gv from official coefficient
! files and compares them coefficient by coefficient; thus the sole job of this
! reference wrapper and test_igrf is to guard numerical equivalence.
!
! Note: cofrm calls STOP for date < 1900 or date > 2035, so callers must guard
! against out-of-range dates; for date < 1995, cofrm only writes the first 121
! elements of gb/gv (nmx=10), leaving stale values from previous calls beyond
! that—callers must not compare that tail.
!
! Compiled with gfortran -fdefault-real-8 -fdefault-double-8: real is 8 bytes,
! matching C++ double / real(c_double) kind for direct interop.
module cofrm_ref
  use, intrinsic :: iso_c_binding
  use apex, only: cofrm, apex_gb => gb, apex_gv => gv, apex_ncoef => ncoef
  implicit none
contains

  ! Return gb/gv for the given date (ncoef elements each). Callers allocate gb_out/gv_out with length >= ncoef.
  subroutine c_cofrm(date, gb_out, gv_out, ncoef) bind(C, name="tiegcm_cofrm")
    real(c_double), value, intent(in) :: date
    integer(c_int), value, intent(in) :: ncoef
    real(c_double), intent(out) :: gb_out(ncoef), gv_out(ncoef)
    integer :: n
    call cofrm(date)
    n = min(ncoef, apex_ncoef)
    gb_out(1:n) = apex_gb(1:n)
    gv_out(1:n) = apex_gv(1:n)
    if (ncoef > apex_ncoef) then
      gb_out(n + 1:ncoef) = 0.0
      gv_out(n + 1:ncoef) = 0.0
    end if
  end subroutine c_cofrm

  ! Length of gb/gv in the apex module (nmax^2+2*nmax+1), for C++ array-size validation.
  subroutine c_cofrm_ncoef(ncoef) bind(C, name="tiegcm_cofrm_ncoef")
    integer(c_int), intent(out) :: ncoef
    ncoef = apex_ncoef
  end subroutine c_cofrm_ncoef

end module cofrm_ref
