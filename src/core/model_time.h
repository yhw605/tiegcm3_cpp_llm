#ifndef TIEGCM_CORE_MODEL_TIME_H_
#define TIEGCM_CORE_MODEL_TIME_H_

#include <cstdint>
#include <string>

namespace tiegcm {

// Model time: day, hour, minute, second, matching the four namelist integers.
// year only carries the Gregorian year (§7-13: multi-day cross-year runs need
// accurate history years) and does not participate in Seconds, operator-, or
// ModelTimeFromSeconds/AddSeconds -- the timeline remains yearless relative
// seconds, and callers populate year via CalendarOf.
struct ModelTime {
  int day = 0;
  int hour = 0;
  int minute = 0;
  int second = 0;
  int year = 0;

  // Elapsed seconds from an arbitrary origin, used only for subtracting two
  // timestamps. Matches modeltime_to_nsecs.
  [[nodiscard]] std::int64_t Seconds() const {
    return 86400LL * day + 3600LL * hour + 60LL * minute + second;
  }

  [[nodiscard]] std::string ToString() const {
    return std::to_string(day) + " " + std::to_string(hour) + " " +
           std::to_string(minute) + " " + std::to_string(second);
  }
};

[[nodiscard]] inline std::int64_t operator-(ModelTime later,
                                            ModelTime earlier) {
  return later.Seconds() - earlier.Seconds();
}

// nsecs_to_modeltime. All four fields are 0 when nsecs==0.
[[nodiscard]] inline ModelTime ModelTimeFromSeconds(std::int64_t nsecs) {
  ModelTime out;
  if (nsecs == 0) {
    return out;
  }
  constexpr std::int64_t kSecondsPerDay = 86400;
  out.day = static_cast<int>(nsecs / kSecondsPerDay);
  std::int64_t rest = nsecs % kSecondsPerDay;
  out.hour = static_cast<int>(rest / 3600);
  rest %= 3600;
  out.minute = static_cast<int>(rest / 60);
  out.second = static_cast<int>(rest % 60);
  return out;
}

// Adds step seconds to modeltime. In advance, nsecs = nsecs + step then
// converts back to the four integers.
[[nodiscard]] inline ModelTime AddSeconds(ModelTime time,
                                          std::int64_t seconds) {
  return ModelTimeFromSeconds(time.Seconds() + seconds);
}

}  // namespace tiegcm

#endif  // TIEGCM_CORE_MODEL_TIME_H_
