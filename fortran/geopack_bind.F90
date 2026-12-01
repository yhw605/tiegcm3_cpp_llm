! Two Fortran routines used by oneway: geopack GEO->SM and dates MJD->UT.
! Original files live in tiegcm/src; this file only adds bind(C).
subroutine tiegcm_geopack_recalc(year, iday, ihour, minute, second) &
    bind(C, name="tiegcm_geopack_recalc")
  use, intrinsic :: iso_c_binding
  use geopack, only: recalc
  implicit none
  integer(c_int), value :: year, iday, ihour, minute, second
  call recalc(year, iday, ihour, minute, second)
end subroutine tiegcm_geopack_recalc

subroutine tiegcm_geo_to_sm(xgeo, ygeo, zgeo, xsm, ysm, zsm) &
    bind(C, name="tiegcm_geo_to_sm")
  use, intrinsic :: iso_c_binding
  use geopack, only: geogsw_08, smgsw_08
  implicit none
  real(c_double), value :: xgeo, ygeo, zgeo
  real(c_double), intent(out) :: xsm, ysm, zsm
  real*8 :: xg, yg, zg, xgsm, ygsm, zgsm, xs, ys, zs
  xg = xgeo
  yg = ygeo
  zg = zgeo
  call geogsw_08(xg, yg, zg, xgsm, ygsm, zgsm, 1)
  call smgsw_08(xs, ys, zs, xgsm, ygsm, zgsm, -1)
  xsm = xs
  ysm = ys
  zsm = zs
end subroutine tiegcm_geo_to_sm

subroutine tiegcm_mjd_to_ut(mjd, iyr, idoy, imon, iday, ihr, imin, rsec) &
    bind(C, name="tiegcm_mjd_to_ut")
  use, intrinsic :: iso_c_binding
  use dates, only: mjd2ut
  implicit none
  real(c_double), intent(inout) :: mjd, rsec
  integer(c_int), intent(out) :: iyr, idoy, imon, iday, ihr, imin
  real*8 :: m, s
  integer :: y, doy, mon, d, h, mi
  m = mjd
  s = 0.0d0
  call mjd2ut(m, y, doy, mon, d, h, mi, s)
  mjd = m
  rsec = s
  iyr = y
  idoy = doy
  imon = mon
  iday = d
  ihr = h
  imin = mi
end subroutine tiegcm_mjd_to_ut
