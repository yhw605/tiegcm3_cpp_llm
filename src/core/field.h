#ifndef TIEGCM_CORE_FIELD_H_
#define TIEGCM_CORE_FIELD_H_

#include <array>
#include <cstddef>
#include <cstdlib>
#include <print>
#include <vector>

namespace tiegcm {

// Column-major field. operator() uses inclusive Fortran indices; origins may be negative.
template <std::size_t Rank>
class Field {
 public:
  Field() = default;

  Field(std::array<int, Rank> first, std::array<int, Rank> last) {
    origin_ = first;
    std::size_t count = 1;
    for (std::size_t axis = 0; axis < Rank; ++axis) {
      const int length = last[axis] - first[axis] + 1;
      if (length <= 0) {
        std::print(stderr, "Field 每一维的长度必须为正\n");
        std::abort();
      }
      extent_[axis] = static_cast<std::size_t>(length);
      count *= extent_[axis];
    }
    storage_.assign(count, 0.0);
  }

  // Read-only index origin and per-axis extent for tests asserting allocation
  // bounds (operator() itself performs no bounds checking; out-of-range
  // indices silently wrap).
  [[nodiscard]] const std::array<int, Rank>& Origin() const { return origin_; }
  [[nodiscard]] const std::array<std::size_t, Rank>& Extent() const {
    return extent_;
  }

  // Whole-array assignment matching Fortran array assignment (`he = pshelb`, rdsource.F:181-182):
  // writes halos and the other time level together; this is part of Fortran semantics, not an optimization.
  void Fill(double value) { storage_.assign(storage_.size(), value); }

  [[nodiscard]] double& operator()(int k, int i, int j)
    requires(Rank == 3)
  {
    return At(k, i, j);
  }
  [[nodiscard]] const double& operator()(int k, int i, int j) const
    requires(Rank == 3)
  {
    return At(k, i, j);
  }
  [[nodiscard]] double& operator()(int k, int i, int j, int t)
    requires(Rank == 4)
  {
    return At(k, i, j, t);
  }
  [[nodiscard]] const double& operator()(int k, int i, int j, int t) const
    requires(Rank == 4)
  {
    return At(k, i, j, t);
  }

  // Fortran array slice f(:, lon_first:lon_last, j), used by kernels such as
  // trsolv that flatten (k,i) indexing. Under column-major layout, this
  // fixed-j slice is already contiguous: leading dimension k has stride 1, and
  // i has stride equal to the k extent, so no copy is needed. Length = levels per column * number of longitudes.
  [[nodiscard]] std::span<double> LongitudeSlice(int lon_first, int lon_last,
                                                 int j)
    requires(Rank == 3)
  {
    const std::size_t count =
        extent_[0] * static_cast<std::size_t>(lon_last - lon_first + 1);
    return std::span<double>(storage_.data() + Offset(origin_[0], lon_first, j),
                             count);
  }
  [[nodiscard]] std::span<const double> LongitudeSlice(int lon_first,
                                                       int lon_last,
                                                       int j) const
    requires(Rank == 3)
  {
    const std::size_t count =
        extent_[0] * static_cast<std::size_t>(lon_last - lon_first + 1);
    return std::span<const double>(
        storage_.data() + Offset(origin_[0], lon_first, j), count);
  }

  // Slice along i (other indices fixed): first-axis stride is always 1
  // (contiguous), mirroring ColumnK for i-inner loops (such as comp assembly).
  template <typename... Suf>
  [[nodiscard]] std::span<double> ISlice(int i_first, int i_last, Suf... suf) {
    static_assert(1 + sizeof...(Suf) == Rank);
    return std::span<double>(
        storage_.data() + Offset(i_first, suf...),
        static_cast<std::size_t>(i_last - i_first + 1));
  }
  template <typename... Suf>
  [[nodiscard]] std::span<const double> ISlice(int i_first, int i_last,
                                               Suf... suf) const {
    static_assert(1 + sizeof...(Suf) == Rank);
    return std::span<const double>(
        storage_.data() + Offset(i_first, suf...),
        static_cast<std::size_t>(i_last - i_first + 1));
  }

  // Column along k (other indices fixed): leading dimension k has stride 1
  // (contiguous). Used in hot loops instead of per-element operator() -- avoids
  // the Offset multiply-add chain per cell and exposes unit stride to -O3
  // auto-vectorization. Arithmetic order is identical to per-cell indexing, bit-for-bit unchanged.
  [[nodiscard]] std::span<double> ColumnK(int k_first, int k_last, int i, int j)
    requires(Rank == 3)
  {
    return std::span<double>(storage_.data() + Offset(k_first, i, j),
                             static_cast<std::size_t>(k_last - k_first + 1));
  }
  [[nodiscard]] std::span<const double> ColumnK(int k_first, int k_last, int i,
                                                int j) const
    requires(Rank == 3)
  {
    return std::span<const double>(
        storage_.data() + Offset(k_first, i, j),
        static_cast<std::size_t>(k_last - k_first + 1));
  }
  [[nodiscard]] std::span<double> ColumnK(int k_first, int k_last, int i, int j,
                                          int t)
    requires(Rank == 4)
  {
    return std::span<double>(storage_.data() + Offset(k_first, i, j, t),
                             static_cast<std::size_t>(k_last - k_first + 1));
  }
  [[nodiscard]] std::span<const double> ColumnK(int k_first, int k_last, int i,
                                                int j, int t) const
    requires(Rank == 4)
  {
    return std::span<const double>(
        storage_.data() + Offset(k_first, i, j, t),
        static_cast<std::size_t>(k_last - k_first + 1));
  }

 private:
  template <typename... Indices>
  [[nodiscard]] double& At(Indices... indices) {
    return storage_[Offset(indices...)];
  }
  template <typename... Indices>
  [[nodiscard]] const double& At(Indices... indices) const {
    return storage_[Offset(indices...)];
  }

  template <typename... Indices>
  [[nodiscard]] std::size_t Offset(Indices... indices) const {
    static_assert(sizeof...(Indices) == Rank);
    const int fortran[Rank] = {indices...};
    std::size_t offset = 0;
    std::size_t stride = 1;
    for (std::size_t axis = 0; axis < Rank; ++axis) {
#ifndef NDEBUG
      const int index = fortran[axis];
      if (index < origin_[axis] ||
          static_cast<std::size_t>(index - origin_[axis]) >= extent_[axis]) {
        std::print(stderr, "Field 下标越界：轴 {} 下标 {}，范围 {}..{}\n", axis,
                   index, origin_[axis],
                   origin_[axis] + static_cast<int>(extent_[axis]) - 1);
        std::abort();
      }
#endif
      const auto slot = static_cast<std::size_t>(fortran[axis] - origin_[axis]);
      offset += slot * stride;
      stride *= extent_[axis];
    }
    return offset;
  }

  std::vector<double> storage_;
  std::array<int, Rank> origin_{};
  std::array<std::size_t, Rank> extent_{};
};

}  // namespace tiegcm

#endif  // TIEGCM_CORE_FIELD_H_
