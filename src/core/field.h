#ifndef TIEGCM_CORE_FIELD_H_
#define TIEGCM_CORE_FIELD_H_

#include <array>
#include <cstddef>
#include <cstdlib>
#include <print>
#include <vector>

namespace tiegcm {

// 列主序场。operator() 使用包含端点的 Fortran 下标，原点可以为负。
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

  // 只读的下标原点与每维长度，供测试断言分配范围（operator() 本身不做边界
  // 检查，越界下标会静默回绕）。
  [[nodiscard]] const std::array<int, Rank>& Origin() const { return origin_; }
  [[nodiscard]] const std::array<std::size_t, Rank>& Extent() const {
    return extent_;
  }

  // 整块赋值，对应 Fortran 的数组值赋值（`he = pshelb`，rdsource.F:181-182）：
  // 连晕区与另一个时间层一起写，这是 Fortran 语义的一部分，不是优化。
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

  // Fortran 的数组切片 f(:, lon_first:lon_last, j)，trsolv 那一类按 (k,i) 扁平
  // 索引的内核就靠它。列主序下固定 j 的这一段本来就是连续的：先导维 k 的步长为 1，
  // i 的步长正好是 k 的长度，所以不需要搬一遍。长度 = 每列的层数 × 经度个数。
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

  // i 方向的一段（其余下标固定）：第一轴步长恒为 1，连续，是 ColumnK 在
  // i 循环上的镜像（comp 装配那类 k 在外、i 在内的循环用它）。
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

  // k 方向的一列（固定其余下标）：先导维 k 的步长为 1，连续。热循环里用它
  // 代替逐格 operator()——既省掉每格的 Offset 乘加链，也让 -O3 看到单元步长
  // 做自动向量化。算术次序与逐格写法逐字相同，逐位不变。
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
