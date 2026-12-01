#ifndef TIEGCM_CORE_CALENDAR_H_
#define TIEGCM_CORE_CALENDAR_H_

namespace tiegcm {

// advance.F 的 advance_day 用的公历年、年积日。和 input.h 里那份只存
// namelist 的 Calendar 不是同一个东西。
struct CalendarState {
  int year = 0;
  int day = 1;
};

struct CalendarTick {
  bool advanced = false;
  CalendarState now;
  double sfeps = 0;
  double sin_declination = 0;
  double cos_declination = 0;
};

// 公历闰年：被 4 整除，被 100 整除则否，被 400 整除则是。
[[nodiscard]] bool IsGregorianLeap(int year);

// 年积日（1 起）→ 公历月/日（都从 1 起）。只给历史文件的 time 单位用。
void MonthDay(int year, int day_of_year, int* month, int* day);

// 这一天的太阳赤纬正弦、余弦。公式与 advance_day 和 Chapman 相同。
void SolarDeclination(int day, double* sin_declination,
                      double* cos_declination);

// iter 是步首已经加一之后的值（advance.F:219 先 iter=iter+1，再调用这里）。
// iter*step_seconds 正好是 86400 的整数倍时，年积日加一，过了年末再加年份。
// 返回的 sfeps 和赤纬总是「加完之后那一天」的值。
[[nodiscard]] CalendarTick AdvanceCalendar(CalendarState state, int iter,
                                           int step_seconds);

// ModelTime.day 从 start.day 起每个午夜加一，本身不回绕。advance 为真时按公历
// 把越过年末的天数折成下一年的年积日（advance.F:849-865，且只在
// calendar_advance>0 时调用）。advance 为假、start.day 非正、或还没越过
// start.day 时，年不动、日就用 unwrapped_day：day 81→82 的输入与折算前相同，
// sfeps 与赤纬因此不变。
[[nodiscard]] CalendarState CalendarOf(CalendarState start, int unwrapped_day,
                                       bool advance);

}  // namespace tiegcm

#endif  // TIEGCM_CORE_CALENDAR_H_
