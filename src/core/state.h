#ifndef TIEGCM_CORE_STATE_H_
#define TIEGCM_CORE_STATE_H_

#include <utility>

#include "field.h"
#include "grid.h"

namespace tiegcm {

// 预报量与 fields.F 里的三维诊断量。短名与 fields.F 实际分配的数组一致。
// 只给 Grid 时按单进程分配；给出 lon0..lat1 时按该子域再各加 2 个晕区。
struct State {
  explicit State(const Grid& grid);
  State(const Grid& grid, int lon0, int lon1, int lat0, int lat1);

  void SwapTime() {
    std::swap(itp, itc);
    itp_halos_valid = false;
  }

  Field<4> tn;
  Field<4> un;
  Field<4> vn;
  Field<4> o2;
  Field<4> o1;
  Field<4> he;
  Field<4> op;
  Field<4> n2d;
  Field<4> n4s;
  Field<4> no;
  Field<4> ar;
  Field<4> ti;
  Field<4> te;
  Field<4> ne;
  Field<4> omega;
  Field<4> o2p;
  Field<4> z;
  Field<4> poten;
  Field<4> tn_nm;
  Field<4> un_nm;
  Field<4> vn_nm;
  Field<4> o2_nm;
  Field<4> o1_nm;
  Field<4> he_nm;
  Field<4> op_nm;
  Field<4> n2d_nm;
  Field<4> n4s_nm;
  Field<4> no_nm;
  Field<4> ar_nm;
  Field<4> mbar;
  Field<4> barm;
  Field<4> xnmbar;
  Field<4> xnmbari;
  Field<4> scht;
  Field<4> schti;
  Field<4> vc;

  // 三维量，对应 fields.F:108-117 那批
  // (levd0:levd1, lond0:lond1, latd0:latd1) 数组，即
  // (1:nlev, lon0-2:lon1+2, lat0-2:lat1+2)，没有时间维。域和晕区与上面的 4 维
  // 场完全一致，所以 ExchangeHalo3d 可以直接作用在它们身上。
  // Field 的构造函数清零，这正好是 E=0 降级配置需要的初值。
  //
  // wn 是 advance.F:969 calc_wn 的产物，只在 idynamo>0 时算、只喂
  // dynamo_inputs（advance.F:637-647）。它**不是**历史里的 WN：那个由
  // swdot.F:57-64 的 filter_w + mkdiag_WN 从 OMEGA 与 Z 现算（diags.F:1170）。
  // 所以 E=0 配置（dynamo=0）下 wn 恒为 0，而输出的 WN 非零。
  Field<3> wn;
  Field<3> ui;  // 以下三个是 ExB 离子速度，ionvel 的产物（WP3）
  Field<3> vi;
  Field<3> wi;
  Field<3> ex;  // 以下四个是地理电场，pefield/pthreed 的产物（WP7）
  Field<3> ey;
  Field<3> ez;
  Field<3> etot;
  Field<3> ped;   // 以下六个是 lamdas 的产物（WP3）。fields.F 里的名字是 lam1，
  Field<3> hall;  // lamdas.F 的形参叫 lamda1；lamda2 只是 lamdas 的局部量，
  Field<3> lam1;  // 不进历史，所以不在这里。
  Field<3> lam2;  // Hall 离子拖曳。lamdas 的局部量，次历史 LAMDA_HAL 要它。
  Field<3>
      q1;  // 电集流湍流加热。半层有值，顶层保持 0。settei 的 et 分支读它们。
  Field<3> q2;
  Field<3> lxx;
  Field<3> lyy;
  Field<3> lxy;
  Field<3> lyx;

  // N2 的混合比，addiag.F:78 每步由 1-O2-O1-He 现算，写在内部格点上。它原来在
  // ThermalWorkspace 里（只给 cpktkm/chapman/qrj/newton 用内部点），提到 State
  // 是因为 dynamics.F:320-323 那三次晕区交换作用于它。
  // 更正一处早期记录：elden 的形参虽然声明到 lon0-2:lon1+2，循环却只到
  // i=lon0:lon1（elden.F:78），所以 elden 不消费经度晕区，需要补好晕区的是
  // oplus。这里是 addiag 时的原值，comp.F:979 的 small 下限要等 WP5 的 comp。
  Field<3> n2;

  // 次要离子数密度（cm^-3），没有时间表征（Fortran 的
  // nplus/n2p/nop(levd0,lond0,lat) 就是这样）。elden（WP3-3）写、lamdas 按
  // ne=op+o2p+nplus+n2p+nop 读，两者都只循环 lon0:lon1，晕区用不上。顶层
  // k=nlevp1 Fortran 从不写，我们保持构造时的 0，这与 Fortran 的 field_initval
  // 初值正好一致。
  Field<3> nplus;
  Field<3> n2p;
  Field<3> nop;

  // oplus 的稳态 O+(2P) / O+(2D) 数密度（dynamics.F:347-348 的三维输出），elden
  // 用它们当 N2+/O2+ 的源（elden.F:107/117-118）。同样无时间层、只内部格点；
  // oplus 在 WP3-4，接上之前保持 0。
  Field<3> xiop2p;
  Field<3> xiop2d;

  // oplus 的场向离子拖曳（oplus.F:1153-1156 的 Fe/Fn，dynamics.F:349-350 的三维
  // 输出）：Fa = 353*k_B*D*sin(I)/(367*m_p*xnmbar) 是 O+ 的部分压梯度，
  // Fe/Fn 是它在地磁 north/east 方向上的投影。消费者是 duv 的 un/vn 拖曳
  // （duv.F:169/172），所以 E=0 时它们并不为 0，UN/VN 要等这两个量接上才判得。
  // 只在最后一个子步写（oplus.F:108-114），无时间层、只内部格点。
  Field<3> fe;
  Field<3> fn;

  // 0 为上一时刻，1 为当前时刻。
  int itp = 0;
  int itc = 1;
  bool itp_halos_valid = false;
};

}  // namespace tiegcm

#endif  // TIEGCM_CORE_STATE_H_
