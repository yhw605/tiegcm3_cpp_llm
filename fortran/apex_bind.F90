! bind(C) wrappers exposing the self-contained apex module (tiegcm/src/apex.F90) to C++.
! This is a transitional backend; in the final stage apex is replaced by a C++ implementation
! while keeping the caller interface unchanged.
! Compiled with gfortran -fdefault-real-8 -fdefault-double-8 so real is 8 bytes,
! matching C++ double / real(c_double) kind for direct interoperability.
module apex_bind
  use, intrinsic :: iso_c_binding
  ! rtd is an apex module variable initialized only inside apex_mka; dypol depends on it.
  ! Explicitly set it to the same value (45/atan(1) = 180/pi) so Pole/Sunloc work without Setup.
  use apex, only: apex_mka, apex_mall, apex_q2g, cofrm, dypol, subsol, &
                  solgmlon, rtd, apex_set_cofrm, apex_use_builtin_cofrm
  implicit none
contains

  ! Inject gb/gv (length ncoef) computed by C++ IgrfTable. Subsequent cofrm calls inside
  ! apex_mka/apex_mall use these coefficients directly instead of apex.F90's hardcoded IGRF table.
  subroutine c_apex_set_cofrm(gb_in, gv_in, ncoef) &
      bind(C, name="tiegcm_apex_set_cofrm")
    integer(c_int), value, intent(in) :: ncoef
    real(c_double), intent(in) :: gb_in(ncoef), gv_in(ncoef)
    call apex_set_cofrm(gb_in, gv_in, ncoef)
  end subroutine c_apex_set_cofrm

  ! Clear injection and revert to apex.F90's hardcoded table (original Fortran behavior).
  subroutine c_apex_builtin_cofrm() bind(C, name="tiegcm_apex_builtin_cofrm")
    call apex_use_builtin_cofrm()
  end subroutine c_apex_builtin_cofrm

  ! Initialize magnetic field coefficients and x/y/z/v interpolation arrays. gplat/gplon in deg, gpalt in km.
  ! Omit intent on arrays: apex_mka declares its dummy arguments intent(inout) but only reads them.
  subroutine c_apex_mka(date, gplat, gplon, gpalt, nlat, nlon, nalt, ier) &
      bind(C, name="tiegcm_apex_mka")
    real(c_double), value :: date
    integer(c_int), value :: nlat, nlon, nalt
    real(c_double) :: gplat(nlat), gplon(nlon), gpalt(nalt)
    integer(c_int) :: ier
    integer :: ier0
    call apex_mka(date, gplat, gplon, gpalt, nlat, nlon, nalt, ier0)
    ier = ier0
  end subroutine c_apex_mka

  ! Single-point modified-apex quantities. glat/glon in deg, alt/hr in km.
  ! b(3) = (east, north, up) in nT; returns only the subset used by apxparm.
  subroutine c_apex_mall(glat, glon, alt, hr, bmag, b, si, sim, alon, xlatm, &
      xlatqd, dd, be3, ff, d1, d2, e1, e2, f1, f2, ier) &
      bind(C, name="tiegcm_apex_mall")
    real(c_double), value, intent(in) :: glat, glon, alt, hr
    real(c_double), intent(out) :: bmag, si, sim, alon, xlatm, xlatqd, dd, be3, ff
    real(c_double), intent(out) :: b(3), d1(3), d2(3), e1(3), e2(3), f1(2), f2(2)
    integer(c_int), intent(out) :: ier
    ! Remaining apex_mall outputs discarded locally:
    real :: bhat(3), vmp, w, d3(3), e3(3)
    integer :: ier0
    call apex_mall(glat, glon, alt, hr, b, bhat, bmag, si, alon, xlatm, vmp, w, &
                   dd, be3, sim, d1, d2, d3, e1, e2, e3, xlatqd, ff, f1, f2, ier0)
    ier = ier0
  end subroutine c_apex_mall

  ! Quasi-dipole -> geodetic coordinates (inverse of apex_mall). qdlat/qdlon in deg, alt in km.
  ! Requires apex_mka (Setup) to have built the interpolation arrays first.
  subroutine c_apex_q2g(qdlat, qdlon, alt, gdlat, gdlon, ier) &
      bind(C, name="tiegcm_apex_q2g")
    real(c_double), value, intent(in) :: qdlat, qdlon, alt
    real(c_double), intent(out) :: gdlat, gdlon
    integer(c_int), intent(out) :: ier
    integer :: ier0
    call apex_q2g(qdlat, qdlon, alt, gdlat, gdlon, ier0)
    ier = ier0
  end subroutine c_apex_q2g

  ! Geomagnetic north dipole pole: cofrm loads IGRF coefficients for date, dypol locates the pole.
  ! colat: geocentric colatitude (deg); elon: east longitude (deg); vp: dipole potential amplitude (T*m).
  subroutine c_apex_dypol(date, colat, elon, vp) &
      bind(C, name="tiegcm_apex_dypol")
    real(c_double), value, intent(in) :: date
    real(c_double), intent(out) :: colat, elon, vp
    rtd = 45./atan(1.)
    call cofrm(date)
    call dypol(colat, elon, vp)
  end subroutine c_apex_dypol

  ! Solar position (corresponds to sunloc_apex in magfield.F). secs is seconds of UT day.
  ! subsol gives subsolar geographic lat/lon (deg); cofrm+dypol+solgmlon gives solar geomagnetic dipole longitude (deg).
  subroutine c_apex_sunloc(iyr, iday, secs, sbsllat, sbsllon, xmlon) &
      bind(C, name="tiegcm_apex_sunloc")
    integer(c_int), value, intent(in) :: iyr, iday
    real(c_double), value, intent(in) :: secs
    real(c_double), intent(out) :: sbsllat, sbsllon, xmlon
    integer :: ihr, imn
    real :: sec, rlat, rlon, date, colat, elon, vp, rmlon
    ihr = int(secs/3600.)
    imn = int((secs - float(ihr)*3600.)/60.)
    sec = secs - float(ihr)*3600. - float(imn)*60.
    call subsol(iyr, iday, ihr, imn, sec, rlat, rlon)
    date = float(iyr) + float(iday)/365. + float(ihr)/24./365. + &
           float(imn)/60./24./365. + sec/60./60./24./365.
    rtd = 45./atan(1.)
    call cofrm(date)
    call dypol(colat, elon, vp)
    call solgmlon(rlat, rlon, colat, elon, rmlon)
    sbsllat = rlat
    sbsllon = rlon
    xmlon = rmlon
  end subroutine c_apex_sunloc

end module apex_bind
