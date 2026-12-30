/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/types.hpp>

#include <cstring>
#include <string_view>

namespace cudf::strings::detail {

constexpr size_type kMaxInlineStringScalarBytes = 64;

struct inline_string_scalar {
  size_type size{};
  char bytes[kMaxInlineStringScalarBytes]{};

  __device__ inline string_view view() const noexcept { return string_view{bytes, size}; }

  __device__ inline bool empty() const noexcept { return size == 0; }
};

inline bool try_make_inline_string_scalar(string_scalar const& s, inline_string_scalar& out)
{
  if (!s.has_host_value()) { return false; }
  auto const hv = s.host_value();
  if (hv.size() > static_cast<std::size_t>(kMaxInlineStringScalarBytes)) { return false; }
  out.size = static_cast<size_type>(hv.size());
  if (!hv.empty()) { std::memcpy(out.bytes, hv.data(), hv.size()); }
  return true;
}

}  // namespace cudf::strings::detail
