! Self-contained reference copy of divrg.F for cross-checking C++ dynamics::Divergence (WP2c).
!
! Differs from tiegcm/src/divrg.F in only two places, with the algorithm copied line by line:
!   1. Removed cons_module / params_module dependencies: nlonp4 and dlamda_2div3,
!      dlamda_1div12, dphi_2div3, dphi_1div12, racs are all injected from C++ via bind(C).
!      Only the single value at lat is used for racs, so a scalar is passed instead of the full table.
!   2. un, vc, w are changed to assumed-size column-major 1D arrays; slot formulas are below.
!      The original used assumed-shape arrays (lev0:lev1, lon0-2:lon1+2) and
!      (lev0:lev1, lon0-2:lon1+2, lat0-2:lat1+2), which bind(C) forbids, so indexing is
!      expanded manually. Commented-out addfld / mp_periodic_f2d calls are omitted as-is.
!
! Slot indexing (level-fastest, matching fixed-time-level slices of C++ Field):
!   un / vc:  (k-lev0+1) + nlev*(i-lon0+2) + nlev*nlontot*(j-lat0+2)
!   w:        (k-lev0+1) + nlev*(i-lon0)
!
! The original under tiegcm/src is completely untouched.

subroutine divrg_ref(un, vc, w, lon0, lon1, lev0, lev1, lat0, lat, nlonp4, &
     nlontot, dlamda_2div3, dlamda_1div12, dphi_2div3, dphi_1div12, racs) &
     bind(C, name='divrg_ref')

  use, intrinsic :: iso_c_binding, only: c_double, c_int
  implicit none

  integer(c_int), intent(in) :: lon0, lon1, lev0, lev1, lat0, lat, nlonp4, &
       nlontot
  real(c_double), intent(in) :: dlamda_2div3, dlamda_1div12, dphi_2div3, &
       dphi_1div12, racs
  real(c_double), intent(in) :: un(*), vc(*)
  real(c_double), intent(inout) :: w(*)

  integer :: k, i, nlev, lonbeg, lonend, iu, iv, latstride
  real(c_double) :: d2u, d4u, d2vc, d4vc

  nlev = lev1 - lev0 + 1
  latstride = nlev*nlontot

! Do not use un,vc at lons -1, 0, nlonp4+1, or nlonp4+2:
! (define lons 3->nlonp4-2; periodic points are defined later)
  lonbeg = lon0
  if (lon0 == 1) then
    lonbeg = 3
    do i = 1, 2
      do k = lev0, lev1
        w((k-lev0+1) + nlev*(i-lon0)) = 0._c_double
      enddo
    enddo
  endif
  lonend = lon1
  if (lon1 == nlonp4) then
    lonend = nlonp4-2
    do i = lonend+1, nlonp4
      do k = lev0, lev1
        w((k-lev0+1) + nlev*(i-lon0)) = 0._c_double
      enddo
    enddo
  endif

! Calculate divergence for omega (W):
  do i = lonbeg, lonend
    do k = lev0, lev1-1
      iu = (k-lev0+1) + nlev*(i-lon0+2) + latstride*(lat-lat0+2)
      d2u = (un(iu+nlev)-un(iu-nlev))*dlamda_2div3
      d4u = (un(iu+2*nlev)-un(iu-2*nlev))*dlamda_1div12
      iv = iu + latstride
      d2vc = (vc(iv)-vc(iv-2*latstride))*dphi_2div3
      d4vc = (vc(iv+latstride)-vc(iv-3*latstride))*dphi_1div12
      w((k-lev0+1) + nlev*(i-lon0)) = ((d2u-d4u)+(d2vc-d4vc))*racs
    enddo
  enddo

! Oct, 2010: Comment these calls to prevent divergence in T,U,V
!   between runs w/ different numbers of processors (see also minor.F):
!     call mp_periodic_f2d(d2u,lon0,lon1,lat,lat,1)
!     call mp_periodic_f2d(d4u,lon0,lon1,lat,lat,1)
!     call mp_periodic_f2d(w  ,lon0,lon1,lat,lat,1)

end subroutine divrg_ref
