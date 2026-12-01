! fft9.F 的 set999 / fft999 给 C++ 的入口。两边都用 -fdefault-real-8，
! 默认 real 与 c_double 同宽。tiegcm/src 的原版零改动；fft9.F 这份拷贝
! 只把 SET999 里的 shutdown 换成 stop，避免再链 TIEGCM 的停机例程。

subroutine tiegcm_set999(trigs, ntrigs, ifax, n, ok) &
     bind(C, name='tiegcm_set999')
  use, intrinsic :: iso_c_binding, only: c_double, c_int
  implicit none
  integer(c_int), intent(in) :: ntrigs, n
  real(c_double), intent(out) :: trigs(ntrigs)
  integer(c_int), intent(out) :: ifax(13)
  integer(c_int), intent(out) :: ok
  interface
    subroutine set999(trigs, ifax, ntrigs, n)
      import :: c_double, c_int
      integer(c_int), intent(in) :: ntrigs, n
      real(c_double), intent(inout) :: trigs(*)
      integer(c_int), intent(inout) :: ifax(*)
    end subroutine set999
  end interface
  call set999(trigs, ifax, ntrigs, n)
  ok = 0
  if (ifax(1) > 0) ok = 1
end subroutine tiegcm_set999

subroutine tiegcm_fft999(a, na, work, nw, trigs, ntrigs, ifax, inc, jump, &
     n, lot, isign) bind(C, name='tiegcm_fft999')
  use, intrinsic :: iso_c_binding, only: c_double, c_int
  implicit none
  integer(c_int), intent(in) :: na, nw, ntrigs, inc, jump, n, lot, isign
  real(c_double), intent(inout) :: a(na), work(nw)
  real(c_double), intent(in) :: trigs(ntrigs)
  integer(c_int), intent(in) :: ifax(13)
  interface
    subroutine fft999(a, na, work, nw, trigs, ntrigs, ifax, inc, jump, &
         n, lot, isign)
      import :: c_double, c_int
      integer(c_int), intent(in) :: na, nw, ntrigs, inc, jump, n, lot, isign
      real(c_double), intent(inout) :: a(*), work(*)
      real(c_double), intent(in) :: trigs(*)
      integer(c_int), intent(in) :: ifax(*)
    end subroutine fft999
  end interface
  call fft999(a, na, work, nw, trigs, ntrigs, ifax, inc, jump, n, lot, isign)
end subroutine tiegcm_fft999
