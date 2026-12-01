#include "igrf.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <sstream>
#include <string_view>
#include <system_error>
#include <utility>

namespace tiegcm {
namespace {

// Column labels in the header: 1900.0 is an epoch; 2025-30 is the post-final-epoch secular variation interval.
bool IsSecularVariationLabel(std::string_view label) {
  return label.find('-') != std::string_view::npos;
}

template <typename T>
bool ParseNumber(std::string_view text, T* out) {
  const char* first = text.data();
  const char* last = first + static_cast<std::ptrdiff_t>(text.size());
  const std::from_chars_result result = std::from_chars(first, last, *out);
  return result.ec == std::errc{} && result.ptr == last;
}

bool IsAllDigits(std::string_view text) {
  return std::ranges::all_of(text, [](char c) { return c >= '0' && c <= '9'; });
}

std::vector<std::string> SplitWhitespace(std::string_view line) {
  std::istringstream stream{std::string(line)};
  std::vector<std::string> out;
  for (std::string token; stream >> token;) {
    out.push_back(std::move(token));
  }
  return out;
}

// Official text uses fixed-width formatting, so some values split into two
// tokens ("-29619." and "4"). Only join when token count exceeds the header
// column count, leaving shortfalls to caller validation to avoid merging two
// valid values.
std::vector<std::string> JoinSplitValues(const std::vector<std::string>& raw,
                                         std::size_t want) {
  std::vector<std::string> out;
  out.reserve(raw.size());
  for (std::size_t i = 0; i < raw.size(); ++i) {
    const bool has_next = i + 1 < raw.size();
    const bool too_many = out.size() + (raw.size() - i) > want;
    if (!too_many || !has_next || raw[i].back() != '.' ||
        !IsAllDigits(raw[i + 1])) {
      out.push_back(raw[i]);
      continue;
    }
    std::string merged = raw[i];
    std::size_t j = i + 1;
    while (j < raw.size() && out.size() + (raw.size() - j) > want &&
           IsAllDigits(raw[j])) {
      merged += raw[j];
      ++j;
    }
    out.push_back(std::move(merged));
    i = j - 1;
  }
  return out;
}

struct CoefficientRow {
  char kind = 'g';
  int n = 0;
  int m = 0;
  std::vector<double> values;  // Same order as header columns
};

}  // namespace

std::expected<IgrfTable, std::string> IgrfTable::Load(
    const std::filesystem::path& file) {
  std::ifstream input(file);
  if (!input) {
    return std::unexpected("打不开 IGRF 系数文件：" + file.string());
  }

  std::vector<double> epoch_list;       // Epochs from header, ascending
  std::vector<std::size_t> epoch_slot;  // Index of each epoch in values
  std::vector<std::size_t> sv_slot;
  std::vector<CoefficientRow> rows;
  const std::string where = file.string();

  std::string line;
  bool have_header = false;
  for (int line_no = 0; std::getline(input, line); ++line_no) {
    const std::vector<std::string> raw = SplitWhitespace(line);
    if (raw.empty()) {
      continue;
    }
    if (!have_header && raw[0] == "g/h") {
      if (raw.size() <= 3) {
        return std::unexpected(where + ": 表头没有系数列");
      }
      for (std::size_t col = 3; col < raw.size(); ++col) {
        if (IsSecularVariationLabel(raw[col])) {
          sv_slot.push_back(col - 3);
          continue;
        }
        double epoch = 0;
        if (!ParseNumber(raw[col], &epoch)) {
          return std::unexpected(where + ": 表头第 " + std::to_string(col + 1) +
                                 " 列不是历元：" + raw[col]);
        }
        epoch_list.push_back(epoch);
        epoch_slot.push_back(col - 3);
      }
      have_header = true;
      continue;
    }
    if (raw[0] != "g" && raw[0] != "h") {
      continue;  // Comments and blank lines
    }
    if (!have_header) {
      return std::unexpected(
          where + ": 数据行出现在 g/h n m 表头之前，不是 IAGA V-MOD 系数文件");
    }
    const std::size_t wanted = 3 + epoch_slot.size() + sv_slot.size();
    const std::vector<std::string> tokens = JoinSplitValues(raw, wanted);
    if (tokens.size() != wanted) {
      return std::unexpected(where + ": 第 " + std::to_string(line_no + 1) +
                             " 行有 " + std::to_string(tokens.size()) +
                             " 个字段，应为 " + std::to_string(wanted));
    }
    CoefficientRow row;
    row.kind = tokens[0][0];
    if (!ParseNumber(tokens[1], &row.n) || !ParseNumber(tokens[2], &row.m)) {
      return std::unexpected(where + ": 第 " + std::to_string(line_no + 1) +
                             " 行的阶/度不是整数");
    }
    row.values.resize(wanted - 3);
    for (std::size_t col = 0; col < row.values.size(); ++col) {
      if (!ParseNumber(tokens[3 + col], &row.values[col])) {
        return std::unexpected(where + ": 第 " + std::to_string(line_no + 1) +
                               " 行第 " + std::to_string(col + 4) + " 列不是数字");
      }
    }
    if (row.n < 1 || row.m > row.n || (row.kind == 'h' && row.m < 1)) {
      return std::unexpected(where + ": 第 " + std::to_string(line_no + 1) +
                             " 行阶次非法 n=" + std::to_string(row.n) +
                             " m=" + std::to_string(row.m));
    }
    rows.push_back(std::move(row));
  }

  if (!have_header) {
    return std::unexpected(where + ": 没找到 g/h n m 表头");
  }
  if (rows.empty()) {
    return std::unexpected(where + ": 没有任何系数行");
  }
  if (epoch_list.size() < 2) {
    return std::unexpected(where + ": 至少需要两个历元");
  }
  if (sv_slot.size() > 1) {
    return std::unexpected(where + ": 只支持一列长期变化");
  }
  for (std::size_t e = 1; e < epoch_list.size(); ++e) {
    if (epoch_list[e] <= epoch_list[e - 1]) {
      return std::unexpected(where + ": 历元不是升序");
    }
  }

  int nmax = 0;
  for (const CoefficientRow& row : rows) {
    nmax = std::max(nmax, row.n);
  }
  if (nmax > kApexMaxDegree) {
    // If degree increases in a future generation, update apex gb/gv size (196) and feldg recurrence together.
    return std::unexpected(where + ": 系数到 " + std::to_string(nmax) +
                           " 阶，超过 apex 支持的 " +
                           std::to_string(kApexMaxDegree) + " 阶");
  }

  IgrfTable table;
  table.nmax_ = nmax;
  table.stride_ = static_cast<std::size_t>(nmax + 1) *
                  static_cast<std::size_t>(nmax + 1);
  table.epochs_ = std::move(epoch_list);
  const std::size_t epochs = table.epochs_.size();
  table.g_.assign(epochs * table.stride_, 0.0);
  table.h_.assign(epochs * table.stride_, 0.0);
  table.sv_g_.assign(table.stride_, 0.0);
  table.sv_h_.assign(table.stride_, 0.0);
  table.has_sv_ = !sv_slot.empty();

  auto slot = [](int n, int m) { return static_cast<std::size_t>(n * n + m); };
  for (std::size_t e = 0; e < epochs; ++e) {
    for (const CoefficientRow& row : rows) {
      const std::size_t position = e * table.stride_ + slot(row.n, row.m);
      if (row.kind == 'g') {
        table.g_[position] = row.values[epoch_slot[e]];
      } else {
        table.h_[position] = row.values[epoch_slot[e]];
      }
    }
  }
  if (table.has_sv_) {
    for (const CoefficientRow& row : rows) {
      const std::size_t position = slot(row.n, row.m);
      if (row.kind == 'g') {
        table.sv_g_[position] = row.values[sv_slot[0]];
      } else {
        table.sv_h_[position] = row.values[sv_slot[0]];
      }
    }
  }

  // Highest degree actually present per epoch: higher degrees are all 0 in this
  // file and excluded from interpolation (matches the IAGA reference
  // implementation truncating pre-1995 epochs to degree 10).
  auto available_degree = [&](std::size_t e, bool secular_variation) {
    int highest = 0;
    for (int n = 1; n <= nmax; ++n) {
      for (int m = 0; m <= n; ++m) {
        const double g = secular_variation ? table.sv_g(n, m) : table.g(e, n, m);
        const double h = m == 0
                             ? 0.0
                             : (secular_variation ? table.sv_h(n, m)
                                                  : table.h(e, n, m));
        if (g != 0.0 || h != 0.0) {
          highest = n;
        }
      }
    }
    return highest;
  };
  table.epoch_nmax_.resize(epochs);
  for (std::size_t e = 0; e < epochs; ++e) {
    table.epoch_nmax_[e] = available_degree(e, false);
  }
  table.sv_nmax_ = table.has_sv_ ? available_degree(0, true) : 0;

  // Generation number inferred from last epoch (2025.0 -> IGRF-14), for log readability only.
  const int generation =
      static_cast<int>(std::lround((table.epochs_.back() - 2020.0) / 5.0)) + 13;
  table.generation_ = "IGRF-" + std::to_string(generation);
  return table;
}

std::expected<ApexFieldCoefficients, std::string> ApexCoefficients(
    const IgrfTable& table, double date) {
  const std::span<const double> epochs = table.epochs();
  if (date < epochs.front()) {
    return std::unexpected("日期 " + std::format("{:.2f}", date) + " 早于 " +
                           table.generation() + " 的首历元 " +
                           std::format("{:.1f}", epochs.front()) +
                           "，没有可外推的系数");
  }

  std::size_t lo = 0;
  while (lo + 1 < epochs.size() && epochs[lo + 1] <= date) {
    ++lo;
  }
  const bool beyond_last = lo + 1 == epochs.size();

  // Matches apex.F90::cofrm: (1-f)*C_lo + f*C_hi inside interval; after the
  // last epoch, C_last + (date-last)*SV, i.e. w_lo fixed at 1.
  double w_lo = 1.0;
  double w_hi = 0.0;
  if (beyond_last) {
    w_hi = date - epochs.back();
  } else {
    const double span = epochs[lo + 1] - epochs[lo];
    const double f = span > 0.0 ? (date - epochs[lo]) / span : 0.0;
    w_lo = 1.0 - f;
    w_hi = f;
  }

  ApexFieldCoefficients out;
  // Inside an interval, use the right-endpoint epoch's degree: degrees >10
  // are all 0 in 1995 and populated in 2000, so 1995-2000 ramps linearly from
  // 0 to those values (matches Fortran nmx=13 branch).
  out.nmax = beyond_last ? std::max(table.epoch_nmax(lo), table.sv_nmax())
                         : std::max(table.epoch_nmax(lo),
                                    table.epoch_nmax(lo + 1));
  if (beyond_last && w_hi > 0.0) {
    if (table.has_secular_variation()) {
      out.note = table.generation() + " 在 " + std::format("{:.1f}", epochs.back()) +
                 " 之后按长期变化线性外推";
      if (date > epochs.back() + 5.0) {
        out.note += "，已超出该长期变化的 5 年适用区间";
      }
    } else {
      out.note = table.generation() + " 晚于末历元 " +
                 std::format("{:.1f}", epochs.back()) +
                 " 且文件没有长期变化，磁场按末历元固定";
      w_hi = 0.0;
    }
  }

  const std::size_t hi = beyond_last ? lo : lo + 1;
  auto coefficient = [&](bool is_h, int n, int m) {
    const double lower = is_h ? table.h(lo, n, m) : table.g(lo, n, m);
    const double upper =
        beyond_last ? (is_h ? table.sv_h(n, m) : table.sv_g(n, m))
                    : (is_h ? table.h(hi, n, m) : table.g(hi, n, m));
    return w_lo * lower + w_hi * upper;
  };

  // Same loop order and multiply/divide sequence as cofrm k=2..kmx for bitwise
  // comparability with Fortran. Index 0 is Fortran gb(1), always 0.
  double f0 = -1.0e-5;
  std::size_t i = 1;
  for (int n = 1; n <= out.nmax; ++n) {
    const double nn = static_cast<double>(n) + 1.0;
    double f = 0.0;
    for (int m = 0; m <= n; ++m) {
      if (m == 0) {
        f0 = f0 * static_cast<double>(n) / 2.0;
        f = f0 / std::sqrt(2.0);
        out.gb[i] = coefficient(false, n, 0) * f0;
        out.gv[i] = out.gb[i] / nn;
        i += 1;
        continue;
      }
      f = f / std::sqrt(static_cast<double>(n - m + 1) /
                        static_cast<double>(n + m));
      out.gb[i] = coefficient(false, n, m) * f;
      out.gv[i] = out.gb[i] / nn;
      out.gb[i + 1] = coefficient(true, n, m) * f;
      out.gv[i + 1] = out.gb[i + 1] / nn;
      i += 2;
    }
  }
  return out;
}

const std::filesystem::path& DefaultIgrfCoeffsPath() {
  static const std::filesystem::path path(TIEGCM_IGRF_COEFFS_DEFAULT);
  return path;
}

}  // namespace tiegcm
