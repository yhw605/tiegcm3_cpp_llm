! divrg.F 的自足参考拷贝，用于对拍 C++ 的 dynamics::Divergence（WP2c）。
!
! 与 tiegcm/src/divrg.F 的差别只有两处，算法逐行照抄：
!   1. 去掉 cons_module / params_module 依赖：nlonp4 与 dlamda_2div3、
!      dlamda_1div12、dphi_2div3、dphi_1div12、racs 全部经 bind(C) 从 C++ 注入。
!      racs 只用到 lat 那一个值，所以传的是标量而不是整张表。
!   2. un、vc、w 换成 assumed-size 的列主序一维数组，槽位算式见下。原版是
!      (lev0:lev1, lon0-2:lon1+2) 与 (lev0:lev1, lon0-2:lon1+2, lat0-2:lat1+2)
!      的假定形状数组，bind(C) 不允许假定形状，所以手工展开下标。
!      被注释掉的 addfld / mp_periodic_f2d 调用原样不搬。
!
! 槽位（层最快，与 C++ Field 的固定时间层切片一致）：
!   un / vc:  (k-lev0+1) + nlev*(i-lon0+2) + nlev*nlontot*(j-lat0+2)
!   w:        (k-lev0+1) + nlev*(i-lon0)
!
! tiegcm/src 下的原版零改动。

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
