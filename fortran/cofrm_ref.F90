! cofrm_ref.F90 — Fortran apex::cofrm 的只读参考包装（用于验证 C++ IgrfTable 移植）。
!
! 不做任何计算：把 tiegcm/src/apex.F90 里写死的 IGRF 表按日期插值出的
! gb/gv（Schmidt 半归一化后再乘 apex 的场系数因子）拷给 C++。
! C++ 侧 igrf.cc 从官方系数文件重建同样的 gb/gv，两者逐系数比对，
! 因此这份参考与 test_igrf 的唯一职责是守住数值等价性。
!
! 注意：cofrm 对 date<1900 或 date>2035 会 stop，调用方必须自己挡在门外；
! date<1995 时 cofrm 只写 gb/gv 的前 121 个元素（nmx=10），其后是模块里
! 上次调用的残留，调用方不应比较那段尾巴。
!
! 用 gfortran -fdefault-real-8 -fdefault-double-8 编译：real 为 8 字节，与
! C++ double / real(c_double) 同 kind，可直接互操作。
module cofrm_ref
  use, intrinsic :: iso_c_binding
  use apex, only: cofrm, apex_gb => gb, apex_gv => gv, apex_ncoef => ncoef
  implicit none
contains

  ! 返回该日期的 gb/gv（各 ncoef 个）。gb_out/gv_out 由调用方分配，长度 >= ncoef。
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

  ! apex 模块里 gb/gv 的长度（nmax^2+2*nmax+1），供 C++ 校验数组尺寸。
  subroutine c_cofrm_ncoef(ncoef) bind(C, name="tiegcm_cofrm_ncoef")
    integer(c_int), intent(out) :: ncoef
    ncoef = apex_ncoef
  end subroutine c_cofrm_ncoef

end module cofrm_ref
