! bind(C) entry points dedicated to Apex-B unit differential tests. Linked only
! into test binaries; not called in production builds (mage_oneway uses the C++
! implementation; see apex_math.{h,cc}).
! Unlike apex_bind.F90, all state is passed explicitly without relying on caller COMMON leftovers.
! 2D arrays are passed as 1D flattened buffers (C++ row-major [comp][step], linear = comp*3+step),
! and transposed element-by-element here into column-major module arrays; see comments below.
module apex_unit_bind
  use, intrinsic :: iso_c_binding
  use apex, only: feldg, dipapx, convrt, gd2cart, itrace, fndapx, intrp, &
                  adpl, gradxyzv, grapxyzv, gradlpv, basevec, gm2gc, &
                  gb, gv, colat, elon, ctp, stp, rtd, dtr, req, vp, &
                  y, yp, yapx, nstp, ds, sgn, bx, by, bz, bb, &
                  xarray, yarray, zarray, varray, geolat, geolon, geoalt, &
                  glatmx, glatmn
  implicit none
contains

  ! Module variables rtd/dtr are normally initialized by apex_mka; unit bindings bypass mka,
  ! so rebuild them on every entry with the same formula (verbatim match to module lines 241-242).
  subroutine init_consts()
    rtd = 45.d0/atan(1.d0)
    dtr = 1.d0/rtd
  end subroutine init_consts

  subroutine t_unit_set_coefs(gb_in, gv_in, ncoef) &
      bind(C, name="t_unit_set_coefs")
    integer(c_int), value, intent(in) :: ncoef
    real(c_double), intent(in) :: gb_in(ncoef), gv_in(ncoef)
    gb(1:ncoef) = gb_in
    gv(1:ncoef) = gv_in
  end subroutine t_unit_set_coefs

  subroutine t_unit_set_dipole(colat_in, elon_in) &
      bind(C, name="t_unit_set_dipole")
    real(c_double), value, intent(in) :: colat_in, elon_in
    call init_consts()
    colat = colat_in
    elon = elon_in
    ctp = cos(colat*dtr)
    stp = sqrt(1.0d0 - ctp*ctp)
    rtd = 45.d0/atan(1.d0)
  end subroutine t_unit_set_dipole

  subroutine t_unit_feldg(iflag, a, b, c, bn, be, bd, babs) &
      bind(C, name="t_unit_feldg")
    integer(c_int), value, intent(in) :: iflag
    real(c_double), value, intent(in) :: a, b, c
    real(c_double), intent(out) :: bn, be, bd, babs
    real(c_double) :: aa, bb, cc
    call init_consts()
    aa = a
    bb = b
    cc = c
    call feldg(iflag, aa, bb, cc, bn, be, bd, babs)
  end subroutine t_unit_feldg

  subroutine t_unit_dipapx(gdlat, gdlon, alt, bn, be, bd, a, alon) &
      bind(C, name="t_unit_dipapx")
    real(c_double), value, intent(in) :: gdlat, gdlon, alt, bn, be, bd
    real(c_double), intent(out) :: a, alon
    call init_consts()
    call dipapx(gdlat, gdlon, alt, bn, be, bd, a, alon)
  end subroutine t_unit_dipapx

  subroutine t_unit_convrt(iflag, a, b, c, d) &
      bind(C, name="t_unit_convrt")
    integer(c_int), value, intent(in) :: iflag
    real(c_double), intent(inout) :: a, b, c, d
    call init_consts()
    call convrt(iflag, a, b, c, d)
  end subroutine t_unit_convrt

  subroutine t_unit_gd2cart(gdlat, glon, alt, x, y, z) &
      bind(C, name="t_unit_gd2cart")
    ! gd2cart declares gdlat/alt as inout (convrt iflag=1 does not modify them); matched here.
    real(c_double), intent(inout) :: gdlat, alt
    real(c_double), value, intent(in) :: glon
    real(c_double), intent(out) :: x, y, z
    call init_consts()
    call gd2cart(gdlat, glon, alt, x, y, z)
  end subroutine t_unit_gd2cart

  ! Single-step itrace: caller packs all state (y/bb/direction/step size/step count/history)
  ! and receives updated state and iapx. yploc/d2..d24 are internal SAVEs in itrace, computed
  ! from ds on the first step and reused from in-process state thereafter—matching linapx's per-step calls.
  ! yapx is passed in/out as a 1D flat array (C++ row-major [comp][step], linear = comp*3+step).
  subroutine t_unit_itrace(y_in, b_in, bb_in, sgn_in, ds_in, nstp_in, &
                           yapx_in, yp_in, y_out, yapx_out, yp_out, &
                           iapx) &
      bind(C, name="t_unit_itrace")
    real(c_double), value, intent(in) :: bb_in, sgn_in, ds_in
    real(c_double), intent(in) :: y_in(3), b_in(3)
    integer(c_int), value, intent(in) :: nstp_in
    real(c_double), intent(in) :: yapx_in(9), yp_in(3)
    real(c_double), intent(out) :: y_out(3), yapx_out(9), yp_out(3)
    integer(c_int), intent(out) :: iapx
    integer :: iapx0, i, j
    y = y_in
    bx = b_in(1)
    by = b_in(2)
    bz = b_in(3)
    bb = bb_in
    sgn = sgn_in
    ds = ds_in
    nstp = nstp_in
    do j = 1, 3
      do i = 1, 3
        yapx(i,j) = yapx_in((i-1)*3+j)
      enddo
    enddo
    yp = yp_in
    call itrace(iapx0)
    y_out = y
    do j = 1, 3
      do i = 1, 3
        yapx_out((i-1)*3+j) = yapx(i,j)
      enddo
    enddo
    yp_out = yp
    iapx = iapx0
  end subroutine t_unit_itrace

  subroutine t_unit_fndapx(yapx_in, alt, zmag, colat_in, elon_in, a, &
                           alat, alon) &
      bind(C, name="t_unit_fndapx")
    real(c_double), intent(in) :: yapx_in(9)
    real(c_double), value, intent(in) :: alt, zmag
    real(c_double), value, intent(in) :: colat_in, elon_in
    real(c_double), intent(out) :: a, alat, alon
    integer :: i, j
    call init_consts()
    colat = colat_in
    elon = elon_in
    ctp = cos(colat*dtr)
    stp = sqrt(1.0d0 - ctp*ctp)
    rtd = 45.d0/atan(1.d0)
    do j = 1, 3
      do i = 1, 3
        yapx(i,j) = yapx_in((i-1)*3+j)
      enddo
    enddo
    call fndapx(alt, zmag, a, alat, alon)
  end subroutine t_unit_fndapx

  ! Bulk read-back of tables built by mka (C row-major [lat][lon][alt]) for differential checks.
  subroutine t_unit_read_tables(x_out, y_out, z_out, v_out, nlat, nlon, &
                                nalt) &
      bind(C, name="t_unit_read_tables")
    integer(c_int), value, intent(in) :: nlat, nlon, nalt
    real(c_double), intent(out) :: x_out(nlat*nlon*nalt)
    real(c_double), intent(out) :: y_out(nlat*nlon*nalt)
    real(c_double), intent(out) :: z_out(nlat*nlon*nalt)
    real(c_double), intent(out) :: v_out(nlat*nlon*nalt)
    integer :: i, j, k
    do k = 1, nalt
      do j = 1, nlon
        do i = 1, nlat
          x_out((i-1)*nlon*nalt + (j-1)*nalt + k) = xarray(i,j,k)
          y_out((i-1)*nlon*nalt + (j-1)*nalt + k) = yarray(i,j,k)
          z_out((i-1)*nlon*nalt + (j-1)*nalt + k) = zarray(i,j,k)
          v_out((i-1)*nlon*nalt + (j-1)*nalt + k) = varray(i,j,k)
        enddo
      enddo
    enddo
  end subroutine t_unit_read_tables

  ! Full intrp interpolation on the Fortran-built tables (including partial derivatives and polar correction).
  subroutine t_unit_intrp(glat, glon, alt, nlat, nlon, nalt, &
                          fx, fy, fz, fv, dfxdth, dfydth, dfzdth, dfvdth, &
                          dfxdln, dfydln, dfzdln, dfvdln, &
                          dfxdh, dfydh, dfzdh, dfvdh, ier) &
      bind(C, name="t_unit_intrp")
    real(c_double), value, intent(in) :: glat, glon, alt
    integer(c_int), value, intent(in) :: nlat, nlon, nalt
    real(c_double), intent(out) :: fx, fy, fz, fv
    real(c_double), intent(out) :: dfxdth, dfydth, dfzdth, dfvdth
    real(c_double), intent(out) :: dfxdln, dfydln, dfzdln, dfvdln
    real(c_double), intent(out) :: dfxdh, dfydh, dfzdh, dfvdh
    integer(c_int), intent(out) :: ier
    real(c_double) :: lplat(256), lplon(256), lpalt(4)
    integer :: n
    call init_consts()
    do n = 1, nlat
      lplat(n) = geolat(n)
    enddo
    do n = 1, nlon
      lplon(n) = geolon(n)
    enddo
    do n = 1, nalt
      lpalt(n) = geoalt(n)
    enddo
    call intrp(glat, glon, alt, lplat, lplon, lpalt, nlat, nlon, nalt, &
               fx, fy, fz, fv, dfxdth, dfydth, dfzdth, dfvdth, &
               dfxdln, dfydln, dfzdln, dfvdln, &
               dfxdh, dfydh, dfzdh, dfvdh, ier)
  end subroutine t_unit_intrp

  ! adpl: add back pseudo-dipole terms. Dipole geometry passed explicitly (colat/elon_in) without relying on module leftovers.
  subroutine t_unit_adpl(glat, glon, colat_in, elon_in, cth, sth, &
                         fx, fy, fz, fv, dfxdth, dfydth, dfzdth, dfvdth, &
                         dfxdln, dfydln, dfzdln, dfvdln) &
      bind(C, name="t_unit_adpl")
    real(c_double), value, intent(in) :: glat, glon, colat_in, elon_in
    real(c_double), intent(out) :: cth, sth
    real(c_double), intent(inout) :: fx, fy, fz, fv
    real(c_double), intent(inout) :: dfxdth, dfydth, dfzdth, dfvdth
    real(c_double), intent(inout) :: dfxdln, dfydln, dfzdln, dfvdln
    call init_consts()
    colat = colat_in
    elon = elon_in
    ctp = cos(colat*dtr)
    stp = sqrt(1.0d0 - ctp*ctp)
    call adpl(glat, glon, cth, sth, fx, fy, fz, fv, &
              dfxdth, dfydth, dfzdth, dfvdth, &
              dfxdln, dfydln, dfzdln, dfvdln)
  end subroutine t_unit_adpl

  subroutine t_unit_set_vp(vp_in) &
      bind(C, name="t_unit_set_vp")
    real(c_double), value, intent(in) :: vp_in
    call init_consts()
    vp = vp_in
  end subroutine t_unit_set_vp

  ! glatmx/glatmn (polar gradient latitude thresholds built by mka).
  subroutine t_unit_glatlim(gmx, gmn) &
      bind(C, name="t_unit_glatlim")
    real(c_double), intent(out) :: gmx, gmn
    gmx = glatmx
    gmn = glatmn
  end subroutine t_unit_glatlim

  subroutine t_unit_gradxyzv(alt, cth, sth, &
      dfxdth, dfydth, dfzdth, dfvdth, dfxdln, dfydln, dfzdln, dfvdln, &
      dfxdh, dfydh, dfzdh, dfvdh, &
      gradx, grady, gradz, gradv) &
      bind(C, name="t_unit_gradxyzv")
    real(c_double), value, intent(in) :: alt, cth, sth
    real(c_double), value, intent(in) :: dfxdth, dfydth, dfzdth, dfvdth
    real(c_double), value, intent(in) :: dfxdln, dfydln, dfzdln, dfvdln
    real(c_double), value, intent(in) :: dfxdh, dfydh, dfzdh, dfvdh
    real(c_double), intent(out) :: gradx(3), grady(3), gradz(3), gradv(3)
    call init_consts()
    call gradxyzv(alt, cth, sth, dfxdth, dfydth, dfzdth, dfvdth, &
      dfxdln, dfydln, dfzdln, dfvdln, dfxdh, dfydh, dfzdh, dfvdh, &
      gradx, grady, gradz, gradv)
  end subroutine t_unit_gradxyzv

  subroutine t_unit_grapxyzv(alt, cth, sth, &
      dfxdln, dfydln, dfzdln, dfvdln, ex, ey, ez, ev) &
      bind(C, name="t_unit_grapxyzv")
    real(c_double), value, intent(in) :: alt, cth, sth
    real(c_double), value, intent(in) :: dfxdln, dfydln, dfzdln, dfvdln
    real(c_double), intent(out) :: ex, ey, ez, ev
    real(c_double) :: gradx(3), grady(3), gradz(3), gradv(3)
    call init_consts()
    gradx = 0.d0
    grady = 0.d0
    gradz = 0.d0
    gradv = 0.d0
    call grapxyzv(alt, cth, sth, dfxdln, dfydln, dfzdln, dfvdln, &
      gradx, grady, gradz, gradv)
    ex = gradx(1)
    ey = grady(1)
    ez = gradz(1)
    ev = gradv(1)
  end subroutine t_unit_grapxyzv

  subroutine t_unit_gradlpv(hr, alt, fx, fy, fz, fv, &
      gradx, grady, gradz, gradv, &
      xlatm, xlonm, vmp, grclm, clmgrp, qdlat, rgrlp, b, clm, r3_2) &
      bind(C, name="t_unit_gradlpv")
    real(c_double), value, intent(in) :: hr, alt, fx, fy, fz, fv
    real(c_double), intent(in) :: gradx(3), grady(3), gradz(3), gradv(3)
    real(c_double), intent(out) :: xlatm, xlonm, vmp, qdlat, clm, r3_2
    real(c_double), intent(out) :: grclm(3), clmgrp(3), rgrlp(3), b(3)
    call init_consts()
    call gradlpv(hr, alt, fx, fy, fz, fv, gradx, grady, gradz, gradv, &
      xlatm, xlonm, vmp, grclm, clmgrp, qdlat, rgrlp, b, clm, r3_2)
  end subroutine t_unit_gradlpv

  subroutine t_unit_basevec(hr, xlatm, grclm, clmgrp, rgrlp, b, clm, r3_2, &
      bmag, sim, si, f, d, w, bhat, d1, d2, d3, e1, e2, e3, f1, f2) &
      bind(C, name="t_unit_basevec")
    real(c_double), value, intent(in) :: hr, xlatm, clm, r3_2
    real(c_double), intent(in) :: grclm(3), clmgrp(3), rgrlp(3), b(3)
    real(c_double), intent(out) :: bmag, sim, si, f, d, w
    real(c_double), intent(out) :: bhat(3), d1(3), d2(3), d3(3)
    real(c_double), intent(out) :: e1(3), e2(3), e3(3), f1(2), f2(2)
    call init_consts()
    call basevec(hr, xlatm, grclm, clmgrp, rgrlp, b, clm, r3_2, &
      bmag, sim, si, f, d, w, bhat, d1, d2, d3, e1, e2, e3, f1, f2)
  end subroutine t_unit_basevec

  subroutine t_unit_gm2gc(gmlat, gmlon, colat_in, elon_in, gclat, gclon) &
      bind(C, name="t_unit_gm2gc")
    real(c_double), value, intent(in) :: gmlat, gmlon, colat_in, elon_in
    real(c_double), intent(out) :: gclat, gclon
    call init_consts()
    colat = colat_in
    elon = elon_in
    ctp = cos(colat*dtr)
    stp = sqrt(1.0d0 - ctp*ctp)
    call gm2gc(gmlat, gmlon, gclat, gclon)
  end subroutine t_unit_gm2gc

end module apex_unit_bind
