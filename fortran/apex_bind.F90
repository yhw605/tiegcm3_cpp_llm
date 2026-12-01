! bind(C) 包装：把自足的 apex 模块（tiegcm/src/apex.F90）暴露给 C++。
! 这是过渡后端；最终阶段 apex 会被 C++ 实现替换，调用方接口不变。
! 用 gfortran -fdefault-real-8 -fdefault-double-8 编译，使 real 为 8 字节，
! 与 C++ 的 double / real(c_double) 同 kind，可直接互操作。
module apex_bind
  use, intrinsic :: iso_c_binding
  ! rtd 是 apex 模块变量，仅在 apex_mka 里初始化；dypol 依赖它。
  ! 这里显式设成同一值（45/atan(1)=180/pi），使 Pole/Sunloc 不必先调 Setup。
  use apex, only: apex_mka, apex_mall, apex_q2g, cofrm, dypol, subsol, &
                  solgmlon, rtd, apex_set_cofrm, apex_use_builtin_cofrm
  implicit none
contains

  ! 注入 C++ IgrfTable 算好的 gb/gv（长度 ncoef）。之后 apex_mka/apex_mall 内部的
  ! cofrm 调用直接用这份系数，不再查 apex.F90 写死的 IGRF 表。
  subroutine c_apex_set_cofrm(gb_in, gv_in, ncoef) &
      bind(C, name="tiegcm_apex_set_cofrm")
    integer(c_int), value, intent(in) :: ncoef
    real(c_double), intent(in) :: gb_in(ncoef), gv_in(ncoef)
    call apex_set_cofrm(gb_in, gv_in, ncoef)
  end subroutine c_apex_set_cofrm

  ! 取消注入，恢复 apex.F90 写死的表（Fortran 原版行为）。
  subroutine c_apex_builtin_cofrm() bind(C, name="tiegcm_apex_builtin_cofrm")
    call apex_use_builtin_cofrm()
  end subroutine c_apex_builtin_cofrm

  ! 初始化磁场系数与 x/y/z/v 插值数组。gplat/gplon 单位度，gpalt 单位 km。
  ! 数组不设 intent：apex_mka 的对应哑元是 intent(inout)，但只读不改。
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

  ! 单点 modified-apex 量。glat/glon 度，alt/hr km。
  ! b(3)=(east,north,up) nT；只回传 apxparm 用到的子集。
  subroutine c_apex_mall(glat, glon, alt, hr, bmag, b, si, sim, alon, xlatm, &
      xlatqd, dd, be3, ff, d1, d2, e1, e2, f1, f2, ier) &
      bind(C, name="tiegcm_apex_mall")
    real(c_double), value, intent(in) :: glat, glon, alt, hr
    real(c_double), intent(out) :: bmag, si, sim, alon, xlatm, xlatqd, dd, be3, ff
    real(c_double), intent(out) :: b(3), d1(3), d2(3), e1(3), e2(3), f1(2), f2(2)
    integer(c_int), intent(out) :: ier
    ! apex_mall 的其余输出，本地丢弃：
    real :: bhat(3), vmp, w, d3(3), e3(3)
    integer :: ier0
    call apex_mall(glat, glon, alt, hr, b, bhat, bmag, si, alon, xlatm, vmp, w, &
                   dd, be3, sim, d1, d2, d3, e1, e2, e3, xlatqd, ff, f1, f2, ier0)
    ier = ier0
  end subroutine c_apex_mall

  ! 准偶极 -> 测地坐标（apex_mall 的反变换）。qdlat/qdlon 度，alt km。
  ! 需先调 apex_mka（Setup）建好插值数组。
  subroutine c_apex_q2g(qdlat, qdlon, alt, gdlat, gdlon, ier) &
      bind(C, name="tiegcm_apex_q2g")
    real(c_double), value, intent(in) :: qdlat, qdlon, alt
    real(c_double), intent(out) :: gdlat, gdlon
    integer(c_int), intent(out) :: ier
    integer :: ier0
    call apex_q2g(qdlat, qdlon, alt, gdlat, gdlon, ier0)
    ier = ier0
  end subroutine c_apex_q2g

  ! 地磁偶极北极：cofrm 载入该日期的 IGRF 系数，dypol 求极位置。
  ! colat 地心余纬(度)，elon 东经(度)，vp 偶极电位幅值(T.m)。
  subroutine c_apex_dypol(date, colat, elon, vp) &
      bind(C, name="tiegcm_apex_dypol")
    real(c_double), value, intent(in) :: date
    real(c_double), intent(out) :: colat, elon, vp
    rtd = 45./atan(1.)
    call cofrm(date)
    call dypol(colat, elon, vp)
  end subroutine c_apex_dypol

  ! 太阳位置（对应 magfield.F 的 sunloc_apex）。secs 是世界时的秒数。
  ! subsol 给日下点地理纬/经(度)，cofrm+dypol+solgmlon 给太阳的地磁偶极经度(度)。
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
