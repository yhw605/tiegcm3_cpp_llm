! ringfilter.F 的自足参考拷贝，用于对拍 C++ 的 dynamics::RingFilter（WP2a）。
!
! 与 tiegcm/src/ringfilter.F 的差别只有三处，算法逐行照抄：
!   1. 去掉 params_module / cons_module 依赖：nlon、nlat、dlamda、nlat_filter、
!      chunk_array 全部经 bind(C) 从 C++ 注入。
!   2. f 的布局换成 (层, 经度)、层最快，与 C++ Field<3> 在固定 lat 上的连续切片
!      一致；原版是 (经度, 层)。f 按 assumed-size 传，槽位 = (k-lev0+1) +
!      nlev*(I-1)，I 是 1..nlon+4 的数组经度。
!   3. `trim(name)=='OPLUS'` 换成整数开关 oplus（0=分段线性，1=分段二次）。
!      原版 nchnk 那一段里的 OPLUS 分支只剩一句无副作用的赋值（真正生效的行被
!      注释掉了），这里原样保留。
!
! tiegcm/src 下的原版零改动。

subroutine ringfilter_ref(f, nlon, nlat, lev0, lev1, order, lat, oplus, &
     dlamda, nlat_filter, chunk_array) bind(C, name='ringfilter_ref')

  use, intrinsic :: iso_c_binding, only: c_double, c_int
  implicit none

  integer(c_int), intent(in) :: nlon, nlat, lev0, lev1, order, lat, oplus, &
       nlat_filter
  real(c_double), intent(in) :: dlamda
  integer(c_int), intent(in) :: chunk_array(*)
  real(c_double), intent(inout) :: f(*)

  integer :: i, m, n, nchnk, ichnk, im2, im1, ip1, ip2, k, nlev
  real(c_double) :: ang
  real(c_double), allocatable :: a0(:), left(:), right(:), fa(:), fb(:)
  real(c_double), allocatable :: a(:,:), b(:,:)
  real(c_double), allocatable :: w(:,:), wm(:,:), fx(:,:), avg(:,:)

  nchnk = 0
  if (lat <= nlat_filter) then
    nchnk = chunk_array(lat)
  elseif (lat >= nlat-nlat_filter+1) then
    nchnk = chunk_array(nlat-lat+1)
  else
    if (oplus == 1) then
      i = max(abs(nlat/2-lat),1)
!     if (i <= nlat_filter) nchnk = chunk_array(i)
    endif
  endif
  if (nchnk == 0) return

  nlev = lev1 - lev0 + 1
  allocate(a0(nlev), left(nlev), right(nlev), fa(nlev), fb(nlev))
  allocate(a(order,nlev), b(order,nlev))
  allocate(w(nlon,nlev), wm(nlon,nlev), fx(nlon,nlev), avg(nlon,nlev))

! w = f(3:nlonp2,:)
  do k = 1, nlev
    do i = 1, nlon
      w(i,k) = f(k + nlev*(i+1))
    enddo
  enddo

! Fourier series to nth order
  a0 = sum(w,1)/nlon
  a = 0._c_double
  b = 0._c_double
  do i = 1,nlon
    ang = i*dlamda
    do m = 1,order
      a(m,:) = a(m,:)+w(i,:)*cos(m*ang)
      b(m,:) = b(m,:)+w(i,:)*sin(m*ang)
    enddo
  enddo
  a = 2._c_double*a/nlon
  b = 2._c_double*b/nlon

! reconstruct based on Fourier series (taken as mean)
  do i = 1,nlon
    ang = i*dlamda
    wm(i,:) = a0
    do m = 1,order
      wm(i,:) = wm(i,:)+a(m,:)*cos(m*ang)+b(m,:)*sin(m*ang)
    enddo
  enddo

! deviation field
  fx = w-wm

! divide lon array into chunks and calculate mean in each chunk
  n = nlon/nchnk

  do ichnk = 1,nchnk
    avg(ichnk,:) = sum(fx((ichnk-1)*n+1:ichnk*n,:),1)/n
  enddo

  do ichnk = 1,nchnk
    im2 = ichnk-2
    if (im2 <= 0) im2 = im2+nchnk
    im1 = ichnk-1
    if (im1 <= 0) im1 = im1+nchnk
    ip1 = ichnk+1
    if (ip1 >= nchnk+1) ip1 = ip1-nchnk
    ip2 = ichnk+2
    if (ip2 >= nchnk+1) ip2 = ip2-nchnk
    left = (-avg(im2,:)+7._c_double*avg(im1,:)+ &
       7._c_double*avg(ichnk,:)-avg(ip1,:))/12._c_double
    right = (-avg(im1,:)+7._c_double*avg(ichnk,:)+ &
       7._c_double*avg(ip1,:)-avg(ip2,:))/12._c_double

    fa = (left+right-2._c_double*avg(ichnk,:))/n**2
    fb = (3._c_double*avg(ichnk,:)-2._c_double*left-right)/n

    if (oplus == 1) then
! piece-wise polynomial reconstruction
      do m = 1,n
        fx((ichnk-1)*n+m,:) = fa*(3._c_double*m**2-3._c_double*m+1._c_double)+ &
           fb*(2._c_double*m-1._c_double)+left
      enddo
    else
! piece-wise linear reconstruction
      do m = 1,n
        fx((ichnk-1)*n+m,:) = (left*(n-m)+right*m)/n
      enddo
    endif
  enddo

! full field
  w = fx+wm

  do k = 1, nlev
    do i = 1, nlon
      f(k + nlev*(i+1)) = w(i,k)
    enddo
! f(1:2,:) = w(nlon-1:nlon,:) ; f(nlonp4-1:nlonp4,:) = w(1:2,:)
    f(k) = w(nlon-1,k)
    f(k + nlev) = w(nlon,k)
    f(k + nlev*(nlon+2)) = w(1,k)
    f(k + nlev*(nlon+3)) = w(2,k)
  enddo

  deallocate(a0, left, right, fa, fb, a, b, w, wm, fx, avg)

end subroutine ringfilter_ref
