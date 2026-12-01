! bind(C) entry points dedicated to Hough unit differential tests. alfk/lfpt reference
! the original tiegcm/src/sphpac.F directly (read-only, not copied); the full bndry chain uses a 1-step reference comparison instead of mocking the lbc module here.
module tide_unit_bind
  use, intrinsic :: iso_c_binding
  implicit none
contains

  ! alfk(n,m) -> cp(n/2+1). cp is preallocated by the caller (same size as ceil((n+1)/2)).
  subroutine t_unit_alfk(n, m, cp, ncp) &
      bind(C, name="t_unit_alfk")
    integer(c_int), value, intent(in) :: n, m, ncp
    real(c_double), intent(out) :: cp(ncp)
    integer :: nn, mm
    real(c_double) :: cploc(11)
    nn = n
    mm = m
    cploc = 0.d0
    call alfk(nn, mm, cploc)
    cp(1:ncp) = cploc(1:ncp)
  end subroutine t_unit_alfk

  ! lfpt(n,m,theta) -> pb. cp is fed from t_unit_alfk's output.
  subroutine t_unit_lfpt(n, m, theta, cp, ncp, pb) &
      bind(C, name="t_unit_lfpt")
    integer(c_int), value, intent(in) :: n, m, ncp
    real(c_double), value, intent(in) :: theta
    real(c_double), intent(in) :: cp(ncp)
    real(c_double), intent(out) :: pb
    integer :: nn, mm, kk
    real(c_double) :: cploc(11)
    real(c_double) :: th, pbloc
    nn = n
    mm = m
    th = theta
    cploc = 0.d0
    do kk = 1, ncp
      cploc(kk) = cp(kk)
    enddo
    call lfpt(nn, mm, th, cploc, pbloc)
    pb = pbloc
  end subroutine t_unit_lfpt

end module tide_unit_bind
