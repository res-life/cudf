/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/detail/algorithms/copy_if.cuh>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/copy_if_else.cuh>
#include <cudf/detail/gather.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/offsets_iterator_factory.cuh>
#include <cudf/detail/scatter.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/detail/valid_if.cuh>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/detail/copy_if_else.cuh>
#include <cudf/strings/detail/inline_string_scalar.cuh>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/strings/string_view.cuh>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_checks.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/stream>
#include <thrust/for_each.h>

#include <stdexcept>

namespace cudf {
namespace detail {
namespace {

template <typename T>
struct copy_if_else_functor_impl {
  template <typename... Args>
  std::unique_ptr<column> operator()(Args&&...)
  {
    CUDF_FAIL("Unsupported type for copy_if_else.");
  }
};

/**
 * @brief Functor to fetch a device-view for the specified scalar/column_view.
 */
struct get_iterable_device_view {
  template <cuda::std::same_as<cudf::column_view> T>
  auto operator()(T const& input, cuda::stream_ref stream)
  {
    return cudf::column_device_view::create(input, stream);
  }

  template <cuda::std::same_as<cudf::scalar> T>
  auto operator()(T const& input, cuda::stream_ref)
  {
    return &input;
  }
};

template <cudf::concepts::rep_layout_compatible T>
struct copy_if_else_functor_impl<T> {
  template <typename Left, typename Right, typename Filter>
  std::unique_ptr<column> operator()(Left const& lhs_h,
                                     Right const& rhs_h,
                                     size_type size,
                                     bool left_nullable,
                                     bool right_nullable,
                                     Filter filter,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    auto p_lhs      = get_iterable_device_view{}(lhs_h, stream);
    auto p_rhs      = get_iterable_device_view{}(rhs_h, stream);
    auto const& lhs = *p_lhs;
    auto const& rhs = *p_rhs;

    auto lhs_iter = cudf::detail::make_optional_iterator<T>(lhs, nullate::DYNAMIC{left_nullable});
    auto rhs_iter = cudf::detail::make_optional_iterator<T>(rhs, nullate::DYNAMIC{right_nullable});
    return detail::copy_if_else(left_nullable || right_nullable,
                                lhs_iter,
                                lhs_iter + size,
                                rhs_iter,
                                filter,
                                lhs.type(),
                                stream,
                                mr);
  }
};

struct inline_string_col_source {
  column_device_view d_col;
  bool nullable;
  __device__ bool is_valid(size_type i) const noexcept
  {
    return !nullable || d_col.is_valid_nocheck(i);
  }
  __device__ string_view element(size_type i) const noexcept
  {
    return d_col.element<string_view>(i);
  }
};

struct inline_string_scalar_source {
  strings::detail::inline_string_scalar str;
  bool valid;
  __device__ bool is_valid(size_type) const noexcept { return valid; }
  __device__ string_view element(size_type) const noexcept { return str.view(); }
};

inline bool try_make_inline_string_source(scalar const& s,
                                          cuda::stream_ref stream,
                                          inline_string_scalar_source& out)
{
  auto const& ss = static_cast<string_scalar const&>(s);
  bool const v   = ss.is_valid(stream);
  out.valid      = v;
  if (!v) {
    out.str.size = 0;
    return true;
  }
  return strings::detail::try_make_inline_string_scalar(ss, out.str);
}

template <typename LhsSrc, typename RhsSrc, typename Filter>
std::unique_ptr<column> inline_string_copy_if_else(LhsSrc lhs,
                                                   RhsSrc rhs,
                                                   size_type size,
                                                   bool has_nulls,
                                                   Filter filter,
                                                   cuda::stream_ref stream,
                                                   cudf::memory_resources mr)
{
  cuda::device_buffer<bitmask_type> null_mask{stream, mr.get_output_mr()};
  size_type null_count = 0;
  if (has_nulls) {
    auto [mask, nc] = cudf::detail::valid_if(
      cuda::counting_iterator<size_type>{0},
      cuda::counting_iterator<size_type>{size},
      [lhs, rhs, filter] __device__(size_type i) {
        return filter(i) ? lhs.is_valid(i) : rhs.is_valid(i);
      },
      stream,
      mr);
    null_mask  = std::move(mask);
    null_count = nc;
  }

  auto offsets_iter = cudf::detail::make_counting_transform_iterator(
    0, cuda::proclaim_return_type<size_type>([lhs, rhs, filter] __device__(size_type i) {
      if (filter(i)) { return lhs.is_valid(i) ? lhs.element(i).size_bytes() : 0; }
      return rhs.is_valid(i) ? rhs.element(i).size_bytes() : 0;
    }));
  auto [offsets_column, bytes] =
    strings::detail::make_offsets_child_column(offsets_iter, offsets_iter + size, stream, mr);
  auto d_offsets = cudf::detail::offsetalator_factory::make_input_iterator(offsets_column->view());

  cuda::device_buffer<char> chars(stream, mr.get_output_mr(), bytes, cuda::no_init);
  auto d_chars = chars.data();
  thrust::for_each_n(cudf::detail::exec_policy_nosync(stream, mr),
                     cuda::counting_iterator<size_type>{0},
                     size,
                     [lhs, rhs, filter, d_offsets, d_chars] __device__(size_type i) {
                       bool const pick_lhs = filter(i);
                       bool const valid    = pick_lhs ? lhs.is_valid(i) : rhs.is_valid(i);
                       if (valid) {
                         auto const s = pick_lhs ? lhs.element(i) : rhs.element(i);
                         memcpy(d_chars + d_offsets[i], s.data(), s.size_bytes());
                       }
                     });

  return make_strings_column(
    size, std::move(offsets_column), std::move(chars), null_count, std::move(null_mask));
}

/**
 * @brief Specialization of copy_if_else_functor for string_views.
 */
template <>
struct copy_if_else_functor_impl<string_view> {
  template <typename Left, typename Right, typename Filter>
  std::unique_ptr<column> operator()(Left const& lhs_h,
                                     Right const& rhs_h,
                                     size_type size,
                                     bool left_nullable,
                                     bool right_nullable,
                                     Filter filter,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    using T = string_view;

    if constexpr (std::is_same_v<Left, scalar> && std::is_same_v<Right, column_view>) {
      inline_string_scalar_source lhs_src{};
      if (try_make_inline_string_source(lhs_h, stream, lhs_src)) {
        auto p_rhs = column_device_view::create(rhs_h, stream, mr.as_temporary());
        return inline_string_copy_if_else(lhs_src,
                                          inline_string_col_source{*p_rhs, right_nullable},
                                          size,
                                          left_nullable || right_nullable,
                                          filter,
                                          stream,
                                          mr);
      }
    } else if constexpr (std::is_same_v<Left, column_view> && std::is_same_v<Right, scalar>) {
      inline_string_scalar_source rhs_src{};
      if (try_make_inline_string_source(rhs_h, stream, rhs_src)) {
        auto p_lhs = column_device_view::create(lhs_h, stream, mr.as_temporary());
        return inline_string_copy_if_else(inline_string_col_source{*p_lhs, left_nullable},
                                          rhs_src,
                                          size,
                                          left_nullable || right_nullable,
                                          filter,
                                          stream,
                                          mr);
      }
    } else if constexpr (std::is_same_v<Left, scalar> && std::is_same_v<Right, scalar>) {
      inline_string_scalar_source lhs_src{};
      inline_string_scalar_source rhs_src{};
      if (try_make_inline_string_source(lhs_h, stream, lhs_src) &&
          try_make_inline_string_source(rhs_h, stream, rhs_src)) {
        return inline_string_copy_if_else(
          lhs_src, rhs_src, size, left_nullable || right_nullable, filter, stream, mr);
      }
    }

    auto p_lhs      = get_iterable_device_view{}(lhs_h, stream);
    auto p_rhs      = get_iterable_device_view{}(rhs_h, stream);
    auto const& lhs = *p_lhs;
    auto const& rhs = *p_rhs;

    auto lhs_iter = cudf::detail::make_optional_iterator<T>(lhs, nullate::DYNAMIC{left_nullable});
    auto rhs_iter = cudf::detail::make_optional_iterator<T>(rhs, nullate::DYNAMIC{right_nullable});
    return strings::detail::copy_if_else(lhs_iter, lhs_iter + size, rhs_iter, filter, stream, mr);
  }
};

/**
 * @brief Adapter to negate predicates.
 */
template <typename Predicate>
class logical_not {
 public:
  explicit logical_not(Predicate predicate) : _pred{predicate} {}
  bool __device__ operator()(size_type i) const { return not _pred(i); }

 private:
  Predicate _pred;
};

/**
 * @brief Implementation of copy_if_else() with gather()/scatter().
 *
 * Handles nested-typed column views. Uses the iterator `is_left` to decide what row to pick for
 * the output column.
 *
 * Uses `rhs` as the destination for scatter. First gathers indices of rows to copy from lhs.
 *
 * @tparam Filter Bool iterator producing `true` for indices of output rows to copy from `lhs` and
 * `false` for indices of output rows to copy from `rhs`
 * @param lhs Left-hand side input column view
 * @param rhs Right-hand side input column view
 * @param size The size of the output column, inputs rows are iterated from 0 to `size - 1`
 * @param is_left Predicate for picking rows from `lhs` on `true` or `rhs` on `false`
 * @param stream The stream on which to perform the allocation
 * @param mr The resource used to allocate the device storage
 * @return Column with rows populated according to the `is_left` predicate
 */
template <typename Filter>
std::unique_ptr<column> scatter_gather_based_if_else(cudf::column_view const& lhs,
                                                     cudf::column_view const& rhs,
                                                     size_type size,
                                                     Filter is_left,
                                                     cuda::stream_ref stream,
                                                     cudf::memory_resources mr)
{
  cudf::memory_resources mrs{mr};
  // TODO: switch these to resizable buffers once https://github.com/NVIDIA/cccl/issues/12051
  // is resolved
  auto gather_map_storage = cuda::device_buffer<size_type>{
    stream, mrs.get_temporary_mr(), static_cast<std::size_t>(size), cuda::no_init};
  auto const gather_map_end = cudf::detail::copy_if(cuda::counting_iterator<size_type>{0},
                                                    cuda::counting_iterator<size_type>{size},
                                                    gather_map_storage.begin(),
                                                    is_left,
                                                    stream,
                                                    mrs.as_temporary());

  auto const gather_map = device_span<size_type const>{
    gather_map_storage.data(),
    static_cast<std::size_t>(cuda::std::distance(gather_map_storage.begin(), gather_map_end))};

  auto const scatter_src_lhs = cudf::detail::gather(table_view{std::vector<column_view>{lhs}},
                                                    gather_map,
                                                    out_of_bounds_policy::DONT_CHECK,
                                                    negative_index_policy::NOT_ALLOWED,
                                                    stream,
                                                    mrs.as_temporary());

  auto result = cudf::detail::scatter(
    table_view{std::vector<column_view>{scatter_src_lhs->get_column(0).view()}},
    gather_map,
    table_view{std::vector<column_view>{rhs}},
    stream,
    mr);

  return std::move(result->release()[0]);
}

template <typename Filter>
std::unique_ptr<column> scatter_gather_based_if_else(cudf::scalar const& lhs,
                                                     cudf::column_view const& rhs,
                                                     size_type size,
                                                     Filter is_left,
                                                     cuda::stream_ref stream,
                                                     cudf::memory_resources mr)
{
  cudf::memory_resources mrs{mr};
  auto scatter_map = cuda::device_buffer<size_type>(
    stream, mrs.get_temporary_mr(), static_cast<std::size_t>(size), cuda::no_init);
  auto const scatter_map_end = cudf::detail::copy_if(cuda::counting_iterator<size_type>{0},
                                                     cuda::counting_iterator<size_type>{size},
                                                     scatter_map.begin(),
                                                     is_left,
                                                     stream,
                                                     mrs.as_temporary());

  auto const scatter_map_size  = std::distance(scatter_map.begin(), scatter_map_end);
  auto scatter_source          = std::vector<std::reference_wrapper<scalar const>>{std::ref(lhs)};
  auto scatter_map_column_view = cudf::column_view{cudf::data_type{cudf::type_id::INT32},
                                                   static_cast<cudf::size_type>(scatter_map_size),
                                                   scatter_map.data(),
                                                   nullptr,
                                                   0};

  auto result = cudf::detail::scatter(
    scatter_source, scatter_map_column_view, table_view{std::vector<column_view>{rhs}}, stream, mr);

  return std::move(result->release()[0]);
}

template <typename Filter>
std::unique_ptr<column> scatter_gather_based_if_else(cudf::column_view const& lhs,
                                                     cudf::scalar const& rhs,
                                                     size_type size,
                                                     Filter is_left,
                                                     cuda::stream_ref stream,
                                                     cudf::memory_resources mr)
{
  return scatter_gather_based_if_else(rhs, lhs, size, logical_not{is_left}, stream, mr);
}

template <typename Filter>
std::unique_ptr<column> scatter_gather_based_if_else(cudf::scalar const& lhs,
                                                     cudf::scalar const& rhs,
                                                     size_type size,
                                                     Filter is_left,
                                                     cuda::stream_ref stream,
                                                     cudf::memory_resources mr)
{
  auto rhs_col = cudf::make_column_from_scalar(rhs, size, stream, mr);
  return scatter_gather_based_if_else(lhs, rhs_col->view(), size, is_left, stream, mr);
}

template <>
struct copy_if_else_functor_impl<struct_view> {
  template <typename Left, typename Right, typename Filter>
  std::unique_ptr<column> operator()(Left const& lhs,
                                     Right const& rhs,
                                     size_type size,
                                     bool,
                                     bool,
                                     Filter filter,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    return scatter_gather_based_if_else(lhs, rhs, size, filter, stream, mr);
  }
};

template <>
struct copy_if_else_functor_impl<list_view> {
  template <typename Left, typename Right, typename Filter>
  std::unique_ptr<column> operator()(Left const& lhs,
                                     Right const& rhs,
                                     size_type size,
                                     bool,
                                     bool,
                                     Filter filter,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    return scatter_gather_based_if_else(lhs, rhs, size, filter, stream, mr);
  }
};

template <>
struct copy_if_else_functor_impl<dictionary32> {
  template <typename Left, typename Right, typename Filter>
  std::unique_ptr<column> operator()(Left const& lhs,
                                     Right const& rhs,
                                     size_type size,
                                     bool,
                                     bool,
                                     Filter filter,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    return scatter_gather_based_if_else(lhs, rhs, size, filter, stream, mr);
  }
};

/**
 * @brief Functor called by the `type_dispatcher` to invoke copy_if_else on combinations
 *        of column_view and scalar
 */
struct copy_if_else_functor {
  template <typename T, typename Left, typename Right, typename Filter>
  std::unique_ptr<column> operator()(Left const& lhs,
                                     Right const& rhs,
                                     size_type size,
                                     bool left_nullable,
                                     bool right_nullable,
                                     Filter filter,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    copy_if_else_functor_impl<T> copier{};
    return copier(lhs, rhs, size, left_nullable, right_nullable, filter, stream, mr);
  }
};

// wrap up boolean_mask into a filter lambda
template <typename Left, typename Right>
std::unique_ptr<column> copy_if_else(Left const& lhs,
                                     Right const& rhs,
                                     bool left_nullable,
                                     bool right_nullable,
                                     column_view const& boolean_mask,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  CUDF_EXPECTS(boolean_mask.type() == data_type(type_id::BOOL8),
               "Boolean mask column must be of type type_id::BOOL8",
               cudf::data_type_error);

  if (boolean_mask.is_empty()) { return cudf::empty_like(lhs); }

  auto bool_mask_device_p             = column_device_view::create(boolean_mask, stream);
  column_device_view bool_mask_device = *bool_mask_device_p;

  auto const has_nulls = boolean_mask.has_nulls();
  auto filter          = [bool_mask_device, has_nulls] __device__(cudf::size_type i) -> bool {
    return (!has_nulls || bool_mask_device.is_valid_nocheck(i)) and
           bool_mask_device.element<bool>(i);
  };

  // always dispatch on dictionary-type if either input is a dictionary
  auto dispatch_type = cudf::is_dictionary(rhs.type()) ? rhs.type() : lhs.type();

  return cudf::type_dispatcher<dispatch_storage_type>(dispatch_type,
                                                      copy_if_else_functor{},
                                                      lhs,
                                                      rhs,
                                                      boolean_mask.size(),
                                                      left_nullable,
                                                      right_nullable,
                                                      filter,
                                                      stream,
                                                      mr);
}

};  // namespace

std::unique_ptr<column> copy_if_else(column_view const& lhs,
                                     column_view const& rhs,
                                     column_view const& boolean_mask,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  CUDF_EXPECTS(boolean_mask.size() == lhs.size(),
               "Boolean mask column must be the same size as lhs and rhs columns",
               std::invalid_argument);
  CUDF_EXPECTS(
    lhs.size() == rhs.size(), "Both columns must be of the same size", std::invalid_argument);
  CUDF_EXPECTS(
    cudf::have_same_types(lhs, rhs), "Both inputs must be of the same type", cudf::data_type_error);

  return copy_if_else(lhs, rhs, lhs.has_nulls(), rhs.has_nulls(), boolean_mask, stream, mr);
}

std::unique_ptr<column> copy_if_else(scalar const& lhs,
                                     column_view const& rhs,
                                     column_view const& boolean_mask,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  CUDF_EXPECTS(boolean_mask.size() == rhs.size(),
               "Boolean mask column must be the same size as rhs column",
               std::invalid_argument);
  CUDF_EXPECTS(
    cudf::have_same_types(rhs, lhs), "Both inputs must be of the same type", cudf::data_type_error);

  return copy_if_else(lhs, rhs, !lhs.is_valid(stream), rhs.has_nulls(), boolean_mask, stream, mr);
}

std::unique_ptr<column> copy_if_else(column_view const& lhs,
                                     scalar const& rhs,
                                     column_view const& boolean_mask,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  CUDF_EXPECTS(boolean_mask.size() == lhs.size(),
               "Boolean mask column must be the same size as lhs column",
               std::invalid_argument);
  CUDF_EXPECTS(
    cudf::have_same_types(lhs, rhs), "Both inputs must be of the same type", cudf::data_type_error);

  return copy_if_else(lhs, rhs, lhs.has_nulls(), !rhs.is_valid(stream), boolean_mask, stream, mr);
}

std::unique_ptr<column> copy_if_else(scalar const& lhs,
                                     scalar const& rhs,
                                     column_view const& boolean_mask,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  CUDF_EXPECTS(
    cudf::have_same_types(lhs, rhs), "Both inputs must be of the same type", cudf::data_type_error);
  return copy_if_else(
    lhs, rhs, !lhs.is_valid(stream), !rhs.is_valid(stream), boolean_mask, stream, mr);
}

};  // namespace detail

std::unique_ptr<column> copy_if_else(column_view const& lhs,
                                     column_view const& rhs,
                                     column_view const& boolean_mask,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::copy_if_else(lhs, rhs, boolean_mask, stream, mr);
}

std::unique_ptr<column> copy_if_else(scalar const& lhs,
                                     column_view const& rhs,
                                     column_view const& boolean_mask,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::copy_if_else(lhs, rhs, boolean_mask, stream, mr);
}

std::unique_ptr<column> copy_if_else(column_view const& lhs,
                                     scalar const& rhs,
                                     column_view const& boolean_mask,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::copy_if_else(lhs, rhs, boolean_mask, stream, mr);
}

std::unique_ptr<column> copy_if_else(scalar const& lhs,
                                     scalar const& rhs,
                                     column_view const& boolean_mask,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::copy_if_else(lhs, rhs, boolean_mask, stream, mr);
}

}  // namespace cudf
