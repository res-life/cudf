/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cudf/utilities/default_stream.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/fill.hpp>
#include <cudf/detail/gather.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/lists/detail/lists_column_factories.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/detail/inline_string_scalar.cuh>
#include <cudf/strings/detail/strings_column_factories.cuh>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <thrust/tabulate.h>
#include <thrust/uninitialized_fill.h>

#include <limits>

namespace cudf {

namespace {

struct column_from_scalar_dispatch {
  template <typename T>
  std::unique_ptr<cudf::column> operator()(scalar const& value,
                                           size_type size,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr) const
  {
    if (size == 0) return make_empty_column(value.type());
    if (!value.is_valid(stream))
      return make_fixed_width_column(value.type(), size, mask_state::ALL_NULL, stream, mr);
    auto output_column =
      make_fixed_width_column(value.type(), size, mask_state::UNALLOCATED, stream, mr);
    auto view          = output_column->mutable_view();
    auto const temp_mr = mr.get_temporary_mr();
    detail::fill_in_place(view, 0, size, value, stream, cudf::memory_resources{temp_mr, temp_mr});
    return output_column;
  }
};

struct fill_inline_string_chars_fn {
  char* d_chars;
  strings::detail::inline_string_scalar str;

  __device__ void operator()(size_type idx) const
  {
    auto const len = str.size;
    char* dst      = d_chars + static_cast<int64_t>(idx) * len;
    for (size_type j = 0; j < len; ++j) {
      dst[j] = str.bytes[j];
    }
  }
};

struct inline_string_offset_fn {
  size_type len;
  __device__ size_type operator()(size_type idx) const { return idx * len; }
};

template <>
std::unique_ptr<cudf::column> column_from_scalar_dispatch::operator()<cudf::string_view>(
  scalar const& value, size_type size, cuda::stream_ref stream, cudf::memory_resources mr) const
{
  if (size == 0) return make_empty_column(value.type());

  if (!value.is_valid(stream)) {
    return make_strings_column(
      size,
      make_column_from_scalar(
        numeric_scalar<int32_t>(0, true, stream, mr.as_temporary()), size + 1, stream, mr),
      cuda::device_buffer<char>{stream, mr.get_output_mr()},
      size,
      cudf::detail::create_null_mask(size, mask_state::ALL_NULL, stream, mr));
  }

  auto& ss = static_cast<scalar_type_t<cudf::string_view> const&>(value);
  strings::detail::inline_string_scalar h_str{};
  if (strings::detail::try_make_inline_string_scalar(ss, h_str)) {
    int64_t const total_bytes = static_cast<int64_t>(size) * static_cast<int64_t>(h_str.size);
    if (total_bytes <= static_cast<int64_t>(std::numeric_limits<size_type>::max())) {
      auto offsets = make_numeric_column(
        data_type{type_id::INT32}, size + 1, mask_state::UNALLOCATED, stream, mr);
      auto d_offsets = offsets->mutable_view().data<size_type>();
      thrust::tabulate(cudf::detail::exec_policy_nosync(stream, mr),
                       d_offsets,
                       d_offsets + size + 1,
                       inline_string_offset_fn{h_str.size});
      cuda::device_buffer<char> chars(
        stream, mr.get_output_mr(), static_cast<std::size_t>(total_bytes), cuda::no_init);
      if (h_str.size > 0) {
        thrust::for_each_n(cudf::detail::exec_policy_nosync(stream, mr),
                           cuda::counting_iterator<size_type>{0},
                           size,
                           fill_inline_string_chars_fn{chars.data(), h_str});
      }
      return make_strings_column(size,
                                 std::move(offsets),
                                 std::move(chars),
                                 0,
                                 cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
    }
  }

  auto const d_str = ss.value(stream);  // no actual data is copied

  // fill the column with the scalar
  cuda::device_buffer<cudf::strings::detail::string_index_pair> indices(
    stream, mr.get_temporary_mr(), size, cuda::no_init);
  auto const row_value =
    d_str.empty() ? cudf::strings::detail::string_index_pair{"", 0}
                  : cudf::strings::detail::string_index_pair{d_str.data(), d_str.size_bytes()};
  thrust::uninitialized_fill(
    cudf::detail::exec_policy_nosync(stream, mr), indices.begin(), indices.end(), row_value);
  return cudf::make_strings_column(indices, stream, mr);
}

template <>
std::unique_ptr<cudf::column> column_from_scalar_dispatch::operator()<cudf::dictionary32>(
  scalar const&, size_type, cuda::stream_ref, cudf::memory_resources) const
{
  CUDF_FAIL("dictionary not supported when creating from scalar");
}

template <>
std::unique_ptr<cudf::column> column_from_scalar_dispatch::operator()<cudf::list_view>(
  scalar const& value, size_type size, cuda::stream_ref stream, cudf::memory_resources mr) const
{
  auto lv = static_cast<list_scalar const*>(&value);
  return lists::detail::make_lists_column_from_scalar(*lv, size, stream, mr);
}

template <>
std::unique_ptr<cudf::column> column_from_scalar_dispatch::operator()<cudf::struct_view>(
  scalar const& value, size_type size, cuda::stream_ref stream, cudf::memory_resources mr) const
{
  auto& ss  = static_cast<scalar_type_t<cudf::struct_view> const&>(value);
  auto iter = cuda::make_constant_iterator(0);

  auto children =
    detail::gather(ss.view(), iter, iter + size, out_of_bounds_policy::NULLIFY, stream, mr);
  auto const is_valid = ss.is_valid(stream);
  return make_structs_column(size,
                             std::move(children->release()),
                             is_valid ? 0 : size,
                             is_valid
                               ? cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED)
                               : detail::create_null_mask(size, mask_state::ALL_NULL, stream, mr),
                             stream,
                             mr);
}

}  // anonymous namespace

std::unique_ptr<column> make_column_from_scalar(scalar const& s,
                                                size_type size,
                                                cuda::stream_ref stream,
                                                cudf::memory_resources mr)
{
  return type_dispatcher(s.type(), column_from_scalar_dispatch{}, s, size, stream, mr);
}

}  // namespace cudf
