#ifndef TIEGCM_CORE_CALENDAR_H_
#define TIEGCM_CORE_CALENDAR_H_

namespace tiegcm {

// Gregorian year and day-of-year used by advance_day in advance.F.
// Distinct from Calendar in input.h, which only stores namelist fields.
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

// Gregorian leap year: divisible by 4, except 100, unless also divisible by 400.
[[nodiscard]] bool IsGregorianLeap(int year);

// Day-of-year (1-based) -> Gregorian month/day (both 1-based). Used only for history file time units.
void MonthDay(int year, int day_of_year, int* month, int* day);

// Sine and cosine of solar declination for this day. Formula matches advance_day and Chapman.
void SolarDeclination(int day, double* sin_declination,
                      double* cos_declination);

// iter is the post-increment value at step start (advance.F:219 increments iter=iter+1 before calling here).
// When iter*step_seconds is an exact multiple of 86400, day-of-year increments and wraps year after year-end.
// Returned sfeps and declination are always for the post-advance day.
[[nodiscard]] CalendarTick AdvanceCalendar(CalendarState state, int iter,
                                           int step_seconds);

// ModelTime.day increments by 1 each midnight starting from start.day without wrapping.
// When advance is true, days past year-end are folded into next year's day-of-year per the
// Gregorian calendar (advance.F:849-865, called only when calendar_advance>0). When advance
// is false, start.day <= 0, or before passing start.day, year stays fixed and day uses
// unwrapped_day: day 81->82 matches pre-folding inputs, so sfeps and declination are unchanged.
[[nodiscard]] CalendarState CalendarOf(CalendarState start, int unwrapped_day,
                                       bool advance);

}  // namespace tiegcm

#endif  // TIEGCM_CORE_CALENDAR_H_
