! Root-task branch of laplacian.F when resolution already matches (no MPI or interp2d).
! arg/out are longitude-fastest of length nlon*nlat, matching interior longitudes 3..nlon+2.
! pmn/zmn use the same memory order as LoadHeliumCoefs: latitude-fastest, then m, then n.

subroutine tiegcm_laplacian_ref(arg, out, nlon, nlat, pmn, zmn) &
     bind(C, name='tiegcm_laplacian_ref')
  use, intrinsic :: iso_c_binding, only: c_double, c_int
  implicit none
  integer(c_int), intent(in) :: nlon, nlat
  real(c_double), intent(in) :: arg(nlon*nlat)
  real(c_double), intent(out) :: out(nlon*nlat)
  real(c_double), intent(in) :: pmn(nlat*(nlat-1)*nlat)
  real(c_double), intent(in) :: zmn(nlat*(nlat-1)*nlat)

  integer :: truncdeg, width, nx, nw, ntrigs, lat, m, n, i, ok
  integer :: ifax(13)
  real(c_double), allocatable :: fx(:), work(:), trigs(:)
  real(c_double) :: amn(0:34,0:35), bmn(1:34,0:35)
  real(c_double) :: scale, weight

  interface
    subroutine tiegcm_set999(trigs, ntrigs, ifax, n, ok) bind(C)
      import :: c_double, c_int
      integer(c_int), intent(in) :: ntrigs, n
      real(c_double), intent(out) :: trigs(*)
      integer(c_int), intent(out) :: ifax(*)
      integer(c_int), intent(out) :: ok
    end subroutine
    subroutine tiegcm_fft999(a, na, work, nw, trigs, ntrigs, ifax, inc, &
         jump, n, lot, isign) bind(C)
      import :: c_double, c_int
      integer(c_int), intent(in) :: na, nw, ntrigs, inc, jump, n, lot, isign
      real(c_double), intent(inout) :: a(*), work(*)
      real(c_double), intent(in) :: trigs(*)
      integer(c_int), intent(in) :: ifax(*)
    end subroutine
  end interface

  if (nlat == 36 .and. nlon == 72) then
    truncdeg = 4
  else
    truncdeg = 8
  endif
  width = nlon + 4
  nx = width * nlat
  nw = (nlon + 5) * nlat
  ntrigs = 3 * nlon / 2 + 1
  allocate(fx(nx), work(nw), trigs(ntrigs))
  call tiegcm_set999(trigs, ntrigs, ifax, nlon, ok)

  fx = 0._c_double
  do lat = 1, nlat
    do i = 1, nlon
      fx(i + width*(lat-1)) = arg(i + nlon*(lat-1))
    enddo
  enddo
  call tiegcm_fft999(fx, nx, work, nw, trigs, ntrigs, ifax, 1, width, &
       nlon, nlat, -1)

  amn = 0._c_double
  bmn = 0._c_double
  do n = 0, truncdeg
    do lat = 1, nlat
      amn(0,n) = amn(0,n) + zmn(lat + nlat*(0 + (nlat-1)*n)) * fx(1 + width*(lat-1))
    enddo
    do m = 1, n
      do lat = 1, nlat
        weight = zmn(lat + nlat*(m + (nlat-1)*n))
        amn(m,n) = amn(m,n) + weight * fx(2*m+1 + width*(lat-1))
        bmn(m,n) = bmn(m,n) + weight * fx(2*m+2 + width*(lat-1))
      enddo
    enddo
  enddo

  fx = 0._c_double
  do n = 0, truncdeg
    scale = -real(n*(n+1), c_double)
    do lat = 1, nlat
      fx(1 + width*(lat-1)) = fx(1 + width*(lat-1)) - n*(n+1) * amn(0,n) * &
           pmn(lat + nlat*(0 + (nlat-1)*n))
    enddo
    do m = 1, n
      do lat = 1, nlat
        weight = pmn(lat + nlat*(m + (nlat-1)*n))
        fx(2*m+1 + width*(lat-1)) = fx(2*m+1 + width*(lat-1)) + &
             scale * amn(m,n) * weight
        fx(2*m+2 + width*(lat-1)) = fx(2*m+2 + width*(lat-1)) + &
             scale * bmn(m,n) * weight
      enddo
    enddo
  enddo
  call tiegcm_fft999(fx, nx, work, nw, trigs, ntrigs, ifax, 1, width, &
       nlon, nlat, 1)

  do lat = 1, nlat
    do i = 1, nlon
      out(i + nlon*(lat-1)) = fx(i + width*(lat-1))
    enddo
  enddo
end subroutine tiegcm_laplacian_ref
