#ifndef TIEGCM_CORE_MODEL_TIME_H_
#define TIEGCM_CORE_MODEL_TIME_H_

#include <cstdint>
#include <string>

namespace tiegcm {

// 模式时间：日、时、分、秒。与 namelist 里的四个整数相同。
// year 只带公历年（§7-13：跨年多日算例历史要写对年份），不参与 Seconds、
// operator- 与 ModelTimeFromSeconds/AddSeconds——时间轴仍是无年份的相对秒，
// 年份由调用方按 CalendarOf 折算后填入。
struct ModelTime {
  int day = 0;
  int hour = 0;
  int minute = 0;
  int second = 0;
  int year = 0;

  // 从任意起点累计的秒数，只用于两个时刻相减。与 modeltime_to_nsecs 相同。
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

// nsecs_to_modeltime。nsecs==0 时四个分量都是 0。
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

// 把 step 秒加到 modeltime 上。advance 里 nsecs = nsecs+step 再转回四个整数。
[[nodiscard]] inline ModelTime AddSeconds(ModelTime time,
                                          std::int64_t seconds) {
  return ModelTimeFromSeconds(time.Seconds() + seconds);
}

}  // namespace tiegcm

#endif  // TIEGCM_CORE_MODEL_TIME_H_
