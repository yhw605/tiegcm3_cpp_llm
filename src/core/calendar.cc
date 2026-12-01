#include "calendar.h"

#include <cmath>
#include <cstdint>

namespace tiegcm {
namespace {

double SolarDistance(int day) {
  const double pi = 4.0 * std::atan(1.0);
  const double theta = 2.0 * pi * static_cast<double>(day) / 365.0;
  return 1.000110 + 0.034221 * std::cos(theta) + 0.001280 * std::sin(theta) +
         0.000719 * std::cos(2.0 * theta) + 0.000077 * std::sin(2.0 * theta);
}

}  // namespace

bool IsGregorianLeap(const int year) {
  const bool div4 = year % 4 == 0;
  const bool div100 = year % 100 == 0;
  const bool div400 = year % 400 == 0;
  return (div4 && !div100) || div400;
}

void MonthDay(const int year, const int day_of_year, int* month, int* day) {
  constexpr int kMonthLength[12] = {31, 28, 31, 30, 31, 30,
                                    31, 31, 30, 31, 30, 31};
  const int february = 28 + (IsGregorianLeap(year) ? 1 : 0);
  int remaining = day_of_year;
  for (int m = 0; m < 12; ++m) {
    const int length = m == 1 ? february : kMonthLength[m];
    if (remaining <= length) {
      *month = m + 1;
      *day = remaining;
      return;
    }
    remaining -= length;
  }
  *month = 12;
  *day = remaining;
}

void SolarDeclination(const int day, double* sin_declination,
                      double* cos_declination) {
  const double pi = 4.0 * std::atan(1.0);
  const double delta =
      std::atan(std::tan(23.5 * pi / 180.0) *
                std::sin(2.0 * pi * static_cast<double>(day - 80) / 365.0));
  *sin_declination = std::sin(delta);
  *cos_declination = std::cos(delta);
}

CalendarState CalendarOf(const CalendarState start, const int unwrapped_day,
                         const bool advance) {
  if (!advance || start.day <= 0 || unwrapped_day <= start.day) {
    return CalendarState{start.year, unwrapped_day};
  }
  CalendarState now = start;
  int extra = unwrapped_day - start.day;
  while (extra > 0) {
    const int length = 365 + (IsGregorianLeap(now.year) ? 1 : 0);
    const int until_end = length - now.day;
    if (extra <= until_end) {
      now.day += extra;
      return now;
    }
    extra -= until_end + 1;
    ++now.year;
    now.day = 1;
  }
  return now;
}

CalendarTick AdvanceCalendar(CalendarState state, const int iter,
                             const int step_seconds) {
  CalendarTick out;
  out.now = state;
  const std::int64_t elapsed = static_cast<std::int64_t>(iter) * step_seconds;
  if (elapsed % 86400 == 0) {
    out.advanced = true;
    ++out.now.day;
    const int length = 365 + (IsGregorianLeap(state.year) ? 1 : 0);
    if (out.now.day > length) {
      ++out.now.year;
      out.now.day -= length;
    }
  }
  out.sfeps = SolarDistance(out.now.day);
  SolarDeclination(out.now.day, &out.sin_declination, &out.cos_declination);
  return out;
}

}  // namespace tiegcm
