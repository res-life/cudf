/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "binary_ops.hpp"
#include "operation.cuh"
#include "struct_binary_ops.cuh"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/offsets_iterator.cuh>
#include <cudf/detail/structs/utilities.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/scalar/scalar_device_view.cuh>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/concepts>
#include <cuda/std/optional>
#include <cuda/stream>
#include <thrust/transform.h>

#include <cstring>

namespace cudf {
namespace binops {
namespace compiled {

namespace {
/**
 * @brief Converts scalar to column_view with single element.
 *
 * @return pair with column_view and column containing any auxiliary data to create column_view from
 * scalar
 */
struct scalar_as_column_view {
  using return_type = typename std::pair<column_view, std::unique_ptr<column>>;
  template <cudf::concepts::fixed_width T>
  return_type operator()(scalar const& s, cuda::stream_ref stream, cudf::memory_resources mr)
  {
    auto& h_scalar_type_view = static_cast<cudf::scalar_type_t<T>&>(const_cast<scalar&>(s));

    // Valid scalar needs no null mask
    if (s.is_valid(stream)) {
      auto col_v = column_view(s.type(), 1, h_scalar_type_view.data(), nullptr, 0);
      return std::pair{col_v, nullptr};
    }

    // Null scalar needs a single-element null mask (kept alive by an auxiliary column) as its
    // validity (bool) cannot be reinterpreted as `bitmask_type` without reading out of bounds.
    auto null_mask = cudf::detail::create_null_mask(1, cudf::mask_state::ALL_NULL, stream, mr);
    auto const* null_mask_ptr = null_mask.data();
    auto aux_col              = std::make_unique<column>(
      data_type{type_id::INT8},
      0,
      cuda::device_buffer<std::byte>{cudf::get_default_stream(),
                                                  cudf::get_current_device_resource_ref()},
      std::move(null_mask),
      1);
    auto col_v = column_view(s.type(), 1, h_scalar_type_view.data(), null_mask_ptr, 1);
    return std::pair{col_v, std::move(aux_col)};
  }
  template <typename T>
  return_type operator()(scalar const&, cuda::stream_ref, cudf::memory_resources)
  {
    CUDF_FAIL("Unsupported type");
  }
};
// specialization for cudf::string_view
template <>
scalar_as_column_view::return_type scalar_as_column_view::operator()<cudf::string_view>(
  scalar const& s, cuda::stream_ref stream, cudf::memory_resources mr)
{
  using T                  = cudf::string_view;
  auto& h_scalar_type_view = static_cast<cudf::scalar_type_t<T>&>(const_cast<scalar&>(s));

  // build offsets column from the string size
  auto offsets_transformer_itr = cuda::make_constant_iterator<size_type>(h_scalar_type_view.size());
  auto offsets_column          = std::get<0>(cudf::detail::make_offsets_child_column(
    offsets_transformer_itr, offsets_transformer_itr + 1, stream, mr));

  // Valid scalar needs no null mask. The offsets child column is kept alive to back the returned
  // string column_view.
  if (s.is_valid(stream)) {
    auto col_v = cudf::column_view(
      s.type(), 1, h_scalar_type_view.data(), nullptr, 0, 0, {offsets_column->view()});
    return std::pair{col_v, std::move(offsets_column)};
  }

  // Null scalar needs a single-element null mask and offsets (kepy alive by an auxiliary column) as
  // its validity (bool) cannot be reinterpreted as `bitmask_type` without reading out of bounds.
  auto null_mask = cudf::detail::create_null_mask(1, cudf::mask_state::ALL_NULL, stream, mr);
  auto const* null_mask_ptr = null_mask.data();
  auto col_v                = cudf::column_view(
    s.type(), 1, h_scalar_type_view.data(), null_mask_ptr, 1, 0, {offsets_column->view()});
  std::vector<std::unique_ptr<column>> children;
  children.push_back(std::move(offsets_column));
  auto aux_col =
    std::make_unique<column>(data_type{type_id::INT8},
                             0,
                             cuda::device_buffer<std::byte>{
                               cudf::get_default_stream(), cudf::get_current_device_resource_ref()},
                             std::move(null_mask),
                             1,
                             std::move(children));
  return std::pair{col_v, std::move(aux_col)};
}

// specializing for struct column
template <>
scalar_as_column_view::return_type scalar_as_column_view::operator()<cudf::struct_view>(
  scalar const& s, cuda::stream_ref stream, cudf::memory_resources mr)
{
  auto col = make_column_from_scalar(s, 1, stream, mr);
  return std::pair{col->view(), std::move(col)};
}

/**
 * @brief Converts scalar to column_view with single element.
 *
 * @param scal    scalar to convert
 * @param stream  CUDA stream used for device memory operations and kernel launches.
 * @param mr      Device memory resource used to allocate the returned column's device memory
 * @return        pair with column_view and column containing any auxiliary data to create
 * column_view from scalar
 */
auto scalar_to_column_view(scalar const& scal, cuda::stream_ref stream, cudf::memory_resources mr)
{
  return type_dispatcher(scal.type(), scalar_as_column_view{}, scal, stream, mr);
}

// This functor does the actual comparison between string column value and a scalar string
// or between two string column values using a comparator
template <typename LhsDeviceViewT, typename RhsDeviceViewT, typename OutT, typename CompareFunc>
struct compare_functor {
  LhsDeviceViewT const lhs_dev_view_;  // Scalar or a column device view - lhs
  RhsDeviceViewT const rhs_dev_view_;  // Scalar or a column device view - rhs
  CompareFunc const cfunc_;            // Comparison function

  compare_functor(LhsDeviceViewT const& lhs_dev_view,
                  RhsDeviceViewT const& rhs_dev_view,
                  CompareFunc cf)
    : lhs_dev_view_(lhs_dev_view), rhs_dev_view_(rhs_dev_view), cfunc_(cf)
  {
  }

  // This is used to compare a scalar and a column value
  template <typename LhsViewT = LhsDeviceViewT, typename RhsViewT = RhsDeviceViewT>
  __device__ inline OutT operator()(cudf::size_type i) const
    requires(cuda::std::same_as<LhsViewT, column_device_view> &&
             !cuda::std::same_as<RhsViewT, column_device_view>)
  {
    return cfunc_(lhs_dev_view_.is_valid(i),
                  rhs_dev_view_.is_valid(),
                  lhs_dev_view_.is_valid(i) ? lhs_dev_view_.template element<cudf::string_view>(i)
                                            : cudf::string_view{},
                  rhs_dev_view_.is_valid() ? rhs_dev_view_.value() : cudf::string_view{});
  }

  // This is used to compare a scalar and a column value
  template <typename LhsViewT = LhsDeviceViewT, typename RhsViewT = RhsDeviceViewT>
  __device__ inline OutT operator()(cudf::size_type i) const
    requires(!cuda::std::same_as<LhsViewT, column_device_view> &&
             cuda::std::same_as<RhsViewT, column_device_view>)
  {
    return cfunc_(lhs_dev_view_.is_valid(),
                  rhs_dev_view_.is_valid(i),
                  lhs_dev_view_.is_valid() ? lhs_dev_view_.value() : cudf::string_view{},
                  rhs_dev_view_.is_valid(i) ? rhs_dev_view_.template element<cudf::string_view>(i)
                                            : cudf::string_view{});
  }

  // This is used to compare 2 column values
  template <cuda::std::same_as<column_device_view> LhsViewT = LhsDeviceViewT,
            cuda::std::same_as<column_device_view> RhsViewT = RhsDeviceViewT>
  __device__ inline OutT operator()(cudf::size_type i) const
  {
    return cfunc_(lhs_dev_view_.is_valid(i),
                  rhs_dev_view_.is_valid(i),
                  lhs_dev_view_.is_valid(i) ? lhs_dev_view_.template element<cudf::string_view>(i)
                                            : cudf::string_view{},
                  rhs_dev_view_.is_valid(i) ? rhs_dev_view_.template element<cudf::string_view>(i)
                                            : cudf::string_view{});
  }
};

// This functor performs null aware binop between two columns or a column and a scalar by
// iterating over them on the device
struct null_considering_binop {
  [[nodiscard]] auto get_device_view(cudf::scalar const& scalar_item) const
  {
    return get_scalar_device_view(
      static_cast<cudf::scalar_type_t<cudf::string_view>&>(const_cast<scalar&>(scalar_item)));
  }

  [[nodiscard]] auto get_device_view(column_device_view const& col_item) const { return col_item; }

  template <typename LhsViewT, typename RhsViewT, typename OutT, typename CompareFunc>
  void populate_out_col(LhsViewT const& lhsv,
                        RhsViewT const& rhsv,
                        cudf::size_type col_size,
                        cuda::stream_ref stream,
                        CompareFunc cfunc,
                        OutT* out_col,
                        cudf::memory_resources mr) const
  {
    // Create binop functor instance
    compare_functor<LhsViewT, RhsViewT, OutT, CompareFunc> binop_func{lhsv, rhsv, cfunc};

    // Execute it on every element
    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                      cuda::counting_iterator<cudf::size_type>{0},
                      cuda::counting_iterator{col_size},
                      out_col,
                      binop_func);
  }

  // This is invoked to perform comparison between cudf string types
  template <typename LhsT, typename RhsT>
  std::unique_ptr<column> operator()(LhsT const& lhs,
                                     RhsT const& rhs,
                                     binary_operator op,
                                     data_type output_type,
                                     cudf::size_type col_size,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr) const
  {
    // Create device views for inputs
    auto const lhs_dev_view = get_device_view(lhs);
    auto const rhs_dev_view = get_device_view(rhs);
    // Validate input
    CUDF_EXPECTS(output_type.id() == lhs.type().id(),
                 "Output column type should match input column type");

    // Shallow copy of the resultant strings
    cuda::device_buffer<cudf::string_view> out_col_strings(
      stream, mr.get_temporary_mr(), col_size, cuda::no_init);

    // Invalid output column strings - null rows
    cudf::string_view const invalid_str{nullptr, 0};

    // Create a compare function lambda
    auto minmax_func = cuda::proclaim_return_type<cudf::string_view>(
      [op, invalid_str] __device__(
        bool lhs_valid, bool rhs_valid, cudf::string_view lhs_value, cudf::string_view rhs_value) {
        auto const lhs    = lhs_valid ? cuda::std::optional{lhs_value} : cuda::std::nullopt;
        auto const rhs    = rhs_valid ? cuda::std::optional{rhs_value} : cuda::std::nullopt;
        auto const result = op == binary_operator::NULL_MAX ? cudf::detail::ops::null_max(lhs, rhs)
                                                            : cudf::detail::ops::null_min(lhs, rhs);
        if (!result.has_value()) { return invalid_str; }
        // A valid empty string may carry a null data pointer, which make_strings_column would
        // treat as the null placeholder. Normalize it to the canonical (non-null) empty string.
        return result->empty() ? cudf::string_view{} : *result;
      });

    // Populate output column
    populate_out_col(
      lhs_dev_view, rhs_dev_view, col_size, stream, minmax_func, out_col_strings.data(), mr);

    // Create an output column with the resultant strings
    return cudf::make_strings_column(out_col_strings, invalid_str, stream, mr);
  }
};

}  // namespace

std::unique_ptr<column> string_null_min_max(scalar const& lhs,
                                            column_view const& rhs,
                                            binary_operator op,
                                            data_type output_type,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr)
{
  // hard-coded to only work with cudf::string_view so we don't explode compile times
  CUDF_EXPECTS(lhs.type().id() == cudf::type_id::STRING, "Invalid/Unsupported lhs datatype");
  CUDF_EXPECTS(rhs.type().id() == cudf::type_id::STRING, "Invalid/Unsupported rhs datatype");
  CUDF_EXPECTS(op == binary_operator::NULL_MAX or op == binary_operator::NULL_MIN,
               "Unsupported binary operation");
  if (rhs.is_empty()) return cudf::make_empty_column(output_type);
  auto rhs_device_view = cudf::column_device_view::create(rhs, stream, mr.get_temporary_mr());
  return null_considering_binop{}(lhs, *rhs_device_view, op, output_type, rhs.size(), stream, mr);
}

std::unique_ptr<column> string_null_min_max(column_view const& lhs,
                                            scalar const& rhs,
                                            binary_operator op,
                                            data_type output_type,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr)
{
  // hard-coded to only work with cudf::string_view so we don't explode compile times
  CUDF_EXPECTS(lhs.type().id() == cudf::type_id::STRING, "Invalid/Unsupported lhs datatype");
  CUDF_EXPECTS(rhs.type().id() == cudf::type_id::STRING, "Invalid/Unsupported rhs datatype");
  CUDF_EXPECTS(op == binary_operator::NULL_MAX or op == binary_operator::NULL_MIN,
               "Unsupported binary operation");
  if (lhs.is_empty()) return cudf::make_empty_column(output_type);
  auto lhs_device_view = cudf::column_device_view::create(lhs, stream, mr.get_temporary_mr());
  return null_considering_binop{}(*lhs_device_view, rhs, op, output_type, lhs.size(), stream, mr);
}

std::unique_ptr<column> string_null_min_max(column_view const& lhs,
                                            column_view const& rhs,
                                            binary_operator op,
                                            data_type output_type,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr)
{
  // hard-coded to only work with cudf::string_view so we don't explode compile times
  CUDF_EXPECTS(lhs.type().id() == cudf::type_id::STRING, "Invalid/Unsupported lhs datatype");
  CUDF_EXPECTS(rhs.type().id() == cudf::type_id::STRING, "Invalid/Unsupported rhs datatype");
  CUDF_EXPECTS(op == binary_operator::NULL_MAX or op == binary_operator::NULL_MIN,
               "Unsupported binary operation");
  CUDF_EXPECTS(lhs.size() == rhs.size(), "Column sizes do not match");
  if (lhs.is_empty()) return cudf::make_empty_column(output_type);
  auto lhs_device_view = cudf::column_device_view::create(lhs, stream, mr.as_temporary());
  auto rhs_device_view = cudf::column_device_view::create(rhs, stream, mr.as_temporary());
  return null_considering_binop{}(
    *lhs_device_view, *rhs_device_view, op, output_type, lhs.size(), stream, mr);
}

template <typename T, int CmpKind>
__global__ void host_scalar_cmp_kernel(T const* __restrict__ col,
                                       T scalar_val,
                                       bool* __restrict__ out,
                                       size_type n)
{
  size_type const tid    = static_cast<size_type>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_type const stride = static_cast<size_type>(blockDim.x) * gridDim.x;
  for (size_type i = tid; i < n; i += stride) {
    T const v = col[i];
    if constexpr (CmpKind == 0) {
      out[i] = (v == scalar_val);
    } else if constexpr (CmpKind == 1) {
      out[i] = (v != scalar_val);
    } else if constexpr (CmpKind == 2) {
      out[i] = (v < scalar_val);
    } else if constexpr (CmpKind == 3) {
      out[i] = (v <= scalar_val);
    } else if constexpr (CmpKind == 4) {
      out[i] = (v > scalar_val);
    } else {
      out[i] = (v >= scalar_val);
    }
  }
}

template <typename T, bool IsNotEq>
__global__ void host_scalar_null_eq_kernel(T const* __restrict__ col,
                                           bitmask_type const* __restrict__ col_mask,
                                           size_type col_offset,
                                           bool col_nullable,
                                           T scalar_val,
                                           bool scalar_valid,
                                           bool* __restrict__ out,
                                           size_type n)
{
  size_type const tid    = static_cast<size_type>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_type const stride = static_cast<size_type>(blockDim.x) * gridDim.x;
  for (size_type i = tid; i < n; i += stride) {
    bool const cv = !col_nullable || bit_is_set(col_mask, i + col_offset);
    bool eq       = false;
    if (cv && scalar_valid) {
      eq = (col[i] == scalar_val);
    } else if (!cv && !scalar_valid) {
      eq = true;
    }
    out[i] = IsNotEq ? !eq : eq;
  }
}

template <typename T, int ArithKind>
__global__ void host_scalar_arith_kernel(T const* __restrict__ col,
                                         T scalar_val,
                                         T* __restrict__ out,
                                         size_type n)
{
  size_type const tid    = static_cast<size_type>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_type const stride = static_cast<size_type>(blockDim.x) * gridDim.x;
  for (size_type i = tid; i < n; i += stride) {
    T const v = col[i];
    if constexpr (ArithKind == 0) {
      out[i] = v + scalar_val;
    } else if constexpr (ArithKind == 1) {
      out[i] = v - scalar_val;
    } else if constexpr (ArithKind == 2) {
      out[i] = scalar_val - v;
    } else if constexpr (ArithKind == 3) {
      out[i] = v * scalar_val;
    } else if constexpr (ArithKind == 4) {
      out[i] = v / scalar_val;
    } else {
      out[i] = scalar_val / v;
    }
  }
}

template <typename T, int BitKind>
__global__ void host_scalar_bitwise_kernel(T const* __restrict__ col,
                                           T scalar_val,
                                           T* __restrict__ out,
                                           size_type n)
{
  size_type const tid    = static_cast<size_type>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_type const stride = static_cast<size_type>(blockDim.x) * gridDim.x;
  for (size_type i = tid; i < n; i += stride) {
    T const v = col[i];
    if constexpr (BitKind == 0) {
      out[i] = v & scalar_val;
    } else if constexpr (BitKind == 1) {
      out[i] = v | scalar_val;
    } else {
      out[i] = v ^ scalar_val;
    }
  }
}

template <typename T, int ShiftKind>
__global__ void host_scalar_shift_kernel(T const* __restrict__ col,
                                         int32_t shift_amt,
                                         T* __restrict__ out,
                                         size_type n)
{
  size_type const tid    = static_cast<size_type>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_type const stride = static_cast<size_type>(blockDim.x) * gridDim.x;
  for (size_type i = tid; i < n; i += stride) {
    T const v = col[i];
    if constexpr (ShiftKind == 0) {
      out[i] = static_cast<T>(v << shift_amt);
    } else if constexpr (ShiftKind == 1) {
      out[i] = static_cast<T>(v >> shift_amt);
    } else {
      out[i] = static_cast<T>(static_cast<cuda::std::make_unsigned_t<T>>(v) >> shift_amt);
    }
  }
}

template <bool IsAnd>
__global__ void fast_bool_scalar_logical_nonnull_kernel(bool const* __restrict__ col,
                                                        bool scalar_val,
                                                        bool* __restrict__ out,
                                                        size_type n)
{
  size_type const tid    = static_cast<size_type>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_type const stride = static_cast<size_type>(blockDim.x) * gridDim.x;
  for (size_type i = tid; i < n; i += stride) {
    if constexpr (IsAnd) {
      out[i] = col[i] && scalar_val;
    } else {
      out[i] = col[i] || scalar_val;
    }
  }
}

template <bool IsAnd>
__global__ void fast_bool_scalar_null_logical_kernel(bool const* __restrict__ col,
                                                     bitmask_type const* __restrict__ col_mask,
                                                     size_type col_offset,
                                                     bool col_nullable,
                                                     bool scalar_val,
                                                     bool scalar_valid,
                                                     bool* __restrict__ out,
                                                     bitmask_type* __restrict__ out_mask,
                                                     size_type n)
{
  size_type const num_words = (n + 31) / 32;
  size_type const warp_id   = (static_cast<size_type>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  size_type const num_warps = (static_cast<size_type>(gridDim.x) * blockDim.x) >> 5;
  int const lane            = threadIdx.x & 31;
  for (size_type w = warp_id; w < num_words; w += num_warps) {
    size_type const i = (w << 5) + lane;
    bool ov           = true;
    if (i < n) {
      bool const cv = !col_nullable || bit_is_set(col_mask, i + col_offset);
      bool const x  = col[i];
      if constexpr (IsAnd) {
        bool const lf = cv && !x;
        bool const rf = scalar_valid && !scalar_val;
        bool const bv = cv && scalar_valid;
        ov            = lf || rf || bv;
        out[i]        = bv && !lf && !rf;
      } else {
        bool const lt = cv && x;
        bool const rt = scalar_valid && scalar_val;
        bool const bv = cv && scalar_valid;
        ov            = lt || rt || bv;
        out[i]        = lt || rt;
      }
    }
    bitmask_type const word = __ballot_sync(0xffffffffu, ov);
    if (lane == 0) { out_mask[w] = word; }
  }
}

template <typename Rep>
bool launch_host_scalar_rep_op(mutable_column_view& out,
                               column_view const& col,
                               Rep scalar_val,
                               bool scalar_valid,
                               bool scalar_is_lhs,
                               binary_operator op,
                               bool allow_arith_add_sub,
                               bool allow_arith_mul,
                               bool allow_arith_div,
                               cuda::stream_ref stream)
{
  size_type const n = out.size();
  if (n == 0) { return true; }
  constexpr int kBlock = 256;
  int const grid       = static_cast<int>(std::min<int64_t>((n + kBlock - 1) / kBlock, 4096));
  auto const* d_col    = col.data<Rep>();

  if (out.type().id() == type_id::BOOL8) {
    auto* d_out = out.data<bool>();
    switch (op) {
      case binary_operator::EQUAL:
        host_scalar_cmp_kernel<Rep, 0>
          <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
        return true;
      case binary_operator::NOT_EQUAL:
        host_scalar_cmp_kernel<Rep, 1>
          <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
        return true;
      case binary_operator::LESS:
        if (scalar_is_lhs) {
          host_scalar_cmp_kernel<Rep, 4>
            <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
        } else {
          host_scalar_cmp_kernel<Rep, 2>
            <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
        }
        return true;
      case binary_operator::LESS_EQUAL:
        if (scalar_is_lhs) {
          host_scalar_cmp_kernel<Rep, 5>
            <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
        } else {
          host_scalar_cmp_kernel<Rep, 3>
            <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
        }
        return true;
      case binary_operator::GREATER:
        if (scalar_is_lhs) {
          host_scalar_cmp_kernel<Rep, 2>
            <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
        } else {
          host_scalar_cmp_kernel<Rep, 4>
            <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
        }
        return true;
      case binary_operator::GREATER_EQUAL:
        if (scalar_is_lhs) {
          host_scalar_cmp_kernel<Rep, 3>
            <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
        } else {
          host_scalar_cmp_kernel<Rep, 5>
            <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
        }
        return true;
      case binary_operator::NULL_EQUALS:
        host_scalar_null_eq_kernel<Rep, false><<<grid, kBlock, 0, stream.get()>>>(
          d_col, col.null_mask(), col.offset(), col.nullable(), scalar_val, scalar_valid, d_out, n);
        return true;
      case binary_operator::NULL_NOT_EQUALS:
        host_scalar_null_eq_kernel<Rep, true><<<grid, kBlock, 0, stream.get()>>>(
          d_col, col.null_mask(), col.offset(), col.nullable(), scalar_val, scalar_valid, d_out, n);
        return true;
      default: break;
    }
  }

  if constexpr (std::is_same_v<Rep, bool>) {
    if (col.type().id() == type_id::BOOL8 && out.type().id() == type_id::BOOL8 &&
        out.offset() == 0) {
      auto* d_out = out.data<bool>();
      if (op == binary_operator::LOGICAL_AND ||
          (op == binary_operator::NULL_LOGICAL_AND && !out.nullable())) {
        fast_bool_scalar_logical_nonnull_kernel<true>
          <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
        return true;
      }
      if (op == binary_operator::LOGICAL_OR ||
          (op == binary_operator::NULL_LOGICAL_OR && !out.nullable())) {
        fast_bool_scalar_logical_nonnull_kernel<false>
          <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
        return true;
      }
      if (op == binary_operator::NULL_LOGICAL_AND || op == binary_operator::NULL_LOGICAL_OR) {
        size_type const num_words = (n + 31) / 32;
        int const wgrid           = static_cast<int>(std::min<int64_t>((num_words + 7) / 8, 4096));
        if (op == binary_operator::NULL_LOGICAL_AND) {
          fast_bool_scalar_null_logical_kernel<true>
            <<<wgrid, kBlock, 0, stream.get()>>>(d_col,
                                                 col.null_mask(),
                                                 col.offset(),
                                                 col.nullable(),
                                                 scalar_val,
                                                 scalar_valid,
                                                 d_out,
                                                 out.null_mask(),
                                                 n);
        } else {
          fast_bool_scalar_null_logical_kernel<false>
            <<<wgrid, kBlock, 0, stream.get()>>>(d_col,
                                                 col.null_mask(),
                                                 col.offset(),
                                                 col.nullable(),
                                                 scalar_val,
                                                 scalar_valid,
                                                 d_out,
                                                 out.null_mask(),
                                                 n);
        }
        return true;
      }
    }
    return false;
  } else {
    if (out.type() != col.type()) { return false; }
    auto* d_out = out.data<Rep>();
    if (allow_arith_add_sub && op == binary_operator::ADD) {
      host_scalar_arith_kernel<Rep, 0>
        <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
      return true;
    }
    if (allow_arith_add_sub && op == binary_operator::SUB) {
      if (scalar_is_lhs) {
        host_scalar_arith_kernel<Rep, 2>
          <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
      } else {
        host_scalar_arith_kernel<Rep, 1>
          <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
      }
      return true;
    }
    if constexpr (!std::is_same_v<Rep, __int128_t>) {
      if (allow_arith_mul && op == binary_operator::MUL) {
        host_scalar_arith_kernel<Rep, 3>
          <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
        return true;
      }
      if constexpr (std::is_floating_point_v<Rep>) {
        if (allow_arith_div && (op == binary_operator::DIV || op == binary_operator::TRUE_DIV)) {
          if (scalar_is_lhs) {
            host_scalar_arith_kernel<Rep, 5>
              <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
          } else {
            host_scalar_arith_kernel<Rep, 4>
              <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
          }
          return true;
        }
      } else if constexpr (cuda::std::is_integral_v<Rep>) {
        if (allow_arith_div && op == binary_operator::DIV && !scalar_is_lhs && scalar_val != 0 &&
            (!cuda::std::is_signed_v<Rep> || scalar_val != static_cast<Rep>(-1))) {
          host_scalar_arith_kernel<Rep, 4>
            <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
          return true;
        }
        if (allow_arith_add_sub) {
          if (op == binary_operator::BITWISE_AND) {
            host_scalar_bitwise_kernel<Rep, 0>
              <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
            return true;
          }
          if (op == binary_operator::BITWISE_OR) {
            host_scalar_bitwise_kernel<Rep, 1>
              <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
            return true;
          }
          if (op == binary_operator::BITWISE_XOR) {
            host_scalar_bitwise_kernel<Rep, 2>
              <<<grid, kBlock, 0, stream.get()>>>(d_col, scalar_val, d_out, n);
            return true;
          }
        }
      }
    }
    return false;
  }
}

template <typename Rep>
bool launch_host_scalar_shift_op(mutable_column_view& out,
                                 column_view const& col,
                                 int32_t shift_amt,
                                 binary_operator op,
                                 cuda::stream_ref stream)
{
  size_type const n = out.size();
  if (n == 0) { return true; }
  constexpr int kBlock = 256;
  int const grid       = static_cast<int>(std::min<int64_t>((n + kBlock - 1) / kBlock, 4096));
  auto const* d_col    = col.data<Rep>();
  auto* d_out          = out.data<Rep>();
  if (op == binary_operator::SHIFT_LEFT) {
    host_scalar_shift_kernel<Rep, 0><<<grid, kBlock, 0, stream.get()>>>(d_col, shift_amt, d_out, n);
    return true;
  }
  if (op == binary_operator::SHIFT_RIGHT) {
    host_scalar_shift_kernel<Rep, 1><<<grid, kBlock, 0, stream.get()>>>(d_col, shift_amt, d_out, n);
    return true;
  }
  if (op == binary_operator::SHIFT_RIGHT_UNSIGNED) {
    host_scalar_shift_kernel<Rep, 2><<<grid, kBlock, 0, stream.get()>>>(d_col, shift_amt, d_out, n);
    return true;
  }
  return false;
}

bool try_host_fixed_width_scalar_binary_op(mutable_column_view& out,
                                           column_view const& col,
                                           scalar const& s,
                                           bool scalar_is_lhs,
                                           binary_operator op,
                                           nan_semantics semantics,
                                           cuda::stream_ref stream)
{
  if (!scalar_is_lhs &&
      (op == binary_operator::SHIFT_LEFT || op == binary_operator::SHIFT_RIGHT ||
       op == binary_operator::SHIFT_RIGHT_UNSIGNED) &&
      s.type().id() == type_id::INT32 && out.type() == col.type() && s.has_host_valid()) {
    auto const& ns = static_cast<numeric_scalar<int32_t> const&>(s);
    if (s.host_valid() && ns.has_host_value()) {
      int32_t const shift_amt = ns.host_value();
      switch (col.type().id()) {
        case type_id::INT8:
          return launch_host_scalar_shift_op<int8_t>(out, col, shift_amt, op, stream);
        case type_id::INT16:
          return launch_host_scalar_shift_op<int16_t>(out, col, shift_amt, op, stream);
        case type_id::INT32:
          return launch_host_scalar_shift_op<int32_t>(out, col, shift_amt, op, stream);
        case type_id::INT64:
          return launch_host_scalar_shift_op<int64_t>(out, col, shift_amt, op, stream);
        case type_id::UINT8:
          return launch_host_scalar_shift_op<uint8_t>(out, col, shift_amt, op, stream);
        case type_id::UINT16:
          return launch_host_scalar_shift_op<uint16_t>(out, col, shift_amt, op, stream);
        case type_id::UINT32:
          return launch_host_scalar_shift_op<uint32_t>(out, col, shift_amt, op, stream);
        case type_id::UINT64:
          return launch_host_scalar_shift_op<uint64_t>(out, col, shift_amt, op, stream);
        default: break;
      }
    }
  }
  if (col.type() != s.type() || !is_fixed_width(s.type()) || !s.has_host_valid()) { return false; }
  bool const sv = s.host_valid();
  switch (s.type().id()) {
    case type_id::BOOL8: {
      auto const& ns = static_cast<numeric_scalar<bool> const&>(s);
      if (sv && !ns.has_host_value()) { return false; }
      return launch_host_scalar_rep_op<bool>(
        out, col, sv ? ns.host_value() : false, sv, scalar_is_lhs, op, false, false, false, stream);
    }
    case type_id::INT8: {
      auto const& ns = static_cast<numeric_scalar<int8_t> const&>(s);
      if (sv && !ns.has_host_value()) { return false; }
      return launch_host_scalar_rep_op<int8_t>(out,
                                               col,
                                               sv ? ns.host_value() : int8_t{0},
                                               sv,
                                               scalar_is_lhs,
                                               op,
                                               true,
                                               true,
                                               false,
                                               stream);
    }
    case type_id::INT16: {
      auto const& ns = static_cast<numeric_scalar<int16_t> const&>(s);
      if (sv && !ns.has_host_value()) { return false; }
      return launch_host_scalar_rep_op<int16_t>(out,
                                                col,
                                                sv ? ns.host_value() : int16_t{0},
                                                sv,
                                                scalar_is_lhs,
                                                op,
                                                true,
                                                true,
                                                false,
                                                stream);
    }
    case type_id::INT32: {
      auto const& ns = static_cast<numeric_scalar<int32_t> const&>(s);
      if (sv && !ns.has_host_value()) { return false; }
      return launch_host_scalar_rep_op<int32_t>(out,
                                                col,
                                                sv ? ns.host_value() : int32_t{0},
                                                sv,
                                                scalar_is_lhs,
                                                op,
                                                true,
                                                true,
                                                false,
                                                stream);
    }
    case type_id::INT64: {
      auto const& ns = static_cast<numeric_scalar<int64_t> const&>(s);
      if (sv && !ns.has_host_value()) { return false; }
      return launch_host_scalar_rep_op<int64_t>(out,
                                                col,
                                                sv ? ns.host_value() : int64_t{0},
                                                sv,
                                                scalar_is_lhs,
                                                op,
                                                true,
                                                true,
                                                false,
                                                stream);
    }
    case type_id::UINT8: {
      auto const& ns = static_cast<numeric_scalar<uint8_t> const&>(s);
      if (sv && !ns.has_host_value()) { return false; }
      return launch_host_scalar_rep_op<uint8_t>(out,
                                                col,
                                                sv ? ns.host_value() : uint8_t{0},
                                                sv,
                                                scalar_is_lhs,
                                                op,
                                                true,
                                                true,
                                                false,
                                                stream);
    }
    case type_id::UINT16: {
      auto const& ns = static_cast<numeric_scalar<uint16_t> const&>(s);
      if (sv && !ns.has_host_value()) { return false; }
      return launch_host_scalar_rep_op<uint16_t>(out,
                                                 col,
                                                 sv ? ns.host_value() : uint16_t{0},
                                                 sv,
                                                 scalar_is_lhs,
                                                 op,
                                                 true,
                                                 true,
                                                 false,
                                                 stream);
    }
    case type_id::UINT32: {
      auto const& ns = static_cast<numeric_scalar<uint32_t> const&>(s);
      if (sv && !ns.has_host_value()) { return false; }
      return launch_host_scalar_rep_op<uint32_t>(out,
                                                 col,
                                                 sv ? ns.host_value() : uint32_t{0},
                                                 sv,
                                                 scalar_is_lhs,
                                                 op,
                                                 true,
                                                 true,
                                                 false,
                                                 stream);
    }
    case type_id::UINT64: {
      auto const& ns = static_cast<numeric_scalar<uint64_t> const&>(s);
      if (sv && !ns.has_host_value()) { return false; }
      return launch_host_scalar_rep_op<uint64_t>(out,
                                                 col,
                                                 sv ? ns.host_value() : uint64_t{0},
                                                 sv,
                                                 scalar_is_lhs,
                                                 op,
                                                 true,
                                                 true,
                                                 false,
                                                 stream);
    }
    case type_id::FLOAT32: {
      if (semantics != nan_semantics::DEFAULT && semantics != nan_semantics::UNORDERED &&
          out.type().id() == type_id::BOOL8) {
        return false;
      }
      auto const& ns = static_cast<numeric_scalar<float> const&>(s);
      if (sv && !ns.has_host_value()) { return false; }
      return launch_host_scalar_rep_op<float>(
        out, col, sv ? ns.host_value() : 0.0f, sv, scalar_is_lhs, op, true, true, true, stream);
    }
    case type_id::FLOAT64: {
      if (semantics != nan_semantics::DEFAULT && semantics != nan_semantics::UNORDERED &&
          out.type().id() == type_id::BOOL8) {
        return false;
      }
      auto const& ns = static_cast<numeric_scalar<double> const&>(s);
      if (sv && !ns.has_host_value()) { return false; }
      return launch_host_scalar_rep_op<double>(
        out, col, sv ? ns.host_value() : 0.0, sv, scalar_is_lhs, op, true, true, true, stream);
    }
    case type_id::DECIMAL32: {
      auto const& fp = static_cast<fixed_point_scalar<numeric::decimal32> const&>(s);
      if (sv && !fp.has_host_value()) { return false; }
      return launch_host_scalar_rep_op<int32_t>(out,
                                                col,
                                                sv ? fp.host_value() : int32_t{0},
                                                sv,
                                                scalar_is_lhs,
                                                op,
                                                true,
                                                false,
                                                false,
                                                stream);
    }
    case type_id::DECIMAL64: {
      auto const& fp = static_cast<fixed_point_scalar<numeric::decimal64> const&>(s);
      if (sv && !fp.has_host_value()) { return false; }
      return launch_host_scalar_rep_op<int64_t>(out,
                                                col,
                                                sv ? fp.host_value() : int64_t{0},
                                                sv,
                                                scalar_is_lhs,
                                                op,
                                                true,
                                                false,
                                                false,
                                                stream);
    }
    case type_id::DECIMAL128: {
      auto const& fp = static_cast<fixed_point_scalar<numeric::decimal128> const&>(s);
      if (sv && !fp.has_host_value()) { return false; }
      return launch_host_scalar_rep_op<__int128_t>(out,
                                                   col,
                                                   sv ? fp.host_value() : __int128_t{0},
                                                   sv,
                                                   scalar_is_lhs,
                                                   op,
                                                   true,
                                                   false,
                                                   false,
                                                   stream);
    }
    case type_id::TIMESTAMP_DAYS: {
      auto const& ts = static_cast<timestamp_scalar<timestamp_D> const&>(s);
      if (sv && !ts.has_host_value()) { return false; }
      int32_t const v = sv ? ts.host_value().time_since_epoch().count() : 0;
      return launch_host_scalar_rep_op<int32_t>(
        out, col, v, sv, scalar_is_lhs, op, false, false, false, stream);
    }
    case type_id::TIMESTAMP_SECONDS: {
      auto const& ts = static_cast<timestamp_scalar<timestamp_s> const&>(s);
      if (sv && !ts.has_host_value()) { return false; }
      int64_t const v = sv ? ts.host_value().time_since_epoch().count() : 0;
      return launch_host_scalar_rep_op<int64_t>(
        out, col, v, sv, scalar_is_lhs, op, false, false, false, stream);
    }
    case type_id::TIMESTAMP_MILLISECONDS: {
      auto const& ts = static_cast<timestamp_scalar<timestamp_ms> const&>(s);
      if (sv && !ts.has_host_value()) { return false; }
      int64_t const v = sv ? ts.host_value().time_since_epoch().count() : 0;
      return launch_host_scalar_rep_op<int64_t>(
        out, col, v, sv, scalar_is_lhs, op, false, false, false, stream);
    }
    case type_id::TIMESTAMP_MICROSECONDS: {
      auto const& ts = static_cast<timestamp_scalar<timestamp_us> const&>(s);
      if (sv && !ts.has_host_value()) { return false; }
      int64_t const v = sv ? ts.host_value().time_since_epoch().count() : 0;
      return launch_host_scalar_rep_op<int64_t>(
        out, col, v, sv, scalar_is_lhs, op, false, false, false, stream);
    }
    case type_id::TIMESTAMP_NANOSECONDS: {
      auto const& ts = static_cast<timestamp_scalar<timestamp_ns> const&>(s);
      if (sv && !ts.has_host_value()) { return false; }
      int64_t const v = sv ? ts.host_value().time_since_epoch().count() : 0;
      return launch_host_scalar_rep_op<int64_t>(
        out, col, v, sv, scalar_is_lhs, op, false, false, false, stream);
    }
    case type_id::DURATION_DAYS: {
      auto const& ds = static_cast<duration_scalar<duration_D> const&>(s);
      if (sv && !ds.has_host_value()) { return false; }
      int32_t const v = sv ? ds.host_value().count() : 0;
      return launch_host_scalar_rep_op<int32_t>(
        out, col, v, sv, scalar_is_lhs, op, false, false, false, stream);
    }
    case type_id::DURATION_SECONDS: {
      auto const& ds = static_cast<duration_scalar<duration_s> const&>(s);
      if (sv && !ds.has_host_value()) { return false; }
      int64_t const v = sv ? ds.host_value().count() : 0;
      return launch_host_scalar_rep_op<int64_t>(
        out, col, v, sv, scalar_is_lhs, op, false, false, false, stream);
    }
    case type_id::DURATION_MILLISECONDS: {
      auto const& ds = static_cast<duration_scalar<duration_ms> const&>(s);
      if (sv && !ds.has_host_value()) { return false; }
      int64_t const v = sv ? ds.host_value().count() : 0;
      return launch_host_scalar_rep_op<int64_t>(
        out, col, v, sv, scalar_is_lhs, op, false, false, false, stream);
    }
    case type_id::DURATION_MICROSECONDS: {
      auto const& ds = static_cast<duration_scalar<duration_us> const&>(s);
      if (sv && !ds.has_host_value()) { return false; }
      int64_t const v = sv ? ds.host_value().count() : 0;
      return launch_host_scalar_rep_op<int64_t>(
        out, col, v, sv, scalar_is_lhs, op, false, false, false, stream);
    }
    case type_id::DURATION_NANOSECONDS: {
      auto const& ds = static_cast<duration_scalar<duration_ns> const&>(s);
      if (sv && !ds.has_host_value()) { return false; }
      int64_t const v = sv ? ds.host_value().count() : 0;
      return launch_host_scalar_rep_op<int64_t>(
        out, col, v, sv, scalar_is_lhs, op, false, false, false, stream);
    }
    default: return false;
  }
}

constexpr size_type kMaxInlineStringScalarBytes = 64;

struct inline_string_scalar_cmp_functor {
  char const* d_chars;
  void const* d_offsets;
  data_type offsets_type;
  bitmask_type const* d_null_mask;
  size_type col_offset;
  bool col_nullable;
  bool scalar_is_lhs;
  bool scalar_valid;
  binary_operator op;
  size_type scalar_len;
  char scalar_bytes[kMaxInlineStringScalarBytes];

  __device__ bool operator()(size_type i) const
  {
    bool const col_valid = !col_nullable || bit_is_set(d_null_mask, i + col_offset);
    if (op == binary_operator::NULL_EQUALS || op == binary_operator::NULL_NOT_EQUALS) {
      bool eq = false;
      if (!col_valid && !scalar_valid) {
        eq = true;
      } else if (col_valid && scalar_valid) {
        auto const itr   = cudf::detail::input_offsetalator(d_offsets, offsets_type);
        auto const idx   = i + col_offset;
        auto const start = itr[idx];
        auto const len   = static_cast<size_type>(itr[idx + 1] - start);
        if (len == scalar_len) {
          eq = (cudf::string_view{d_chars + start, len}.compare(scalar_bytes, scalar_len) == 0);
        }
      }
      return (op == binary_operator::NULL_EQUALS) ? eq : !eq;
    }
    if (!col_valid || !scalar_valid) { return false; }
    auto const itr   = cudf::detail::input_offsetalator(d_offsets, offsets_type);
    auto const idx   = i + col_offset;
    auto const start = itr[idx];
    auto const len   = static_cast<size_type>(itr[idx + 1] - start);
    if (op == binary_operator::EQUAL || op == binary_operator::NOT_EQUAL) {
      bool const eq = (len == scalar_len) && (cudf::string_view{d_chars + start, len}.compare(
                                                scalar_bytes, scalar_len) == 0);
      return (op == binary_operator::EQUAL) ? eq : !eq;
    }
    int const cmp_col_vs_scalar =
      cudf::string_view{d_chars + start, len}.compare(scalar_bytes, scalar_len);
    int const cmp = scalar_is_lhs ? -cmp_col_vs_scalar : cmp_col_vs_scalar;
    switch (op) {
      case binary_operator::LESS: return cmp < 0;
      case binary_operator::LESS_EQUAL: return cmp <= 0;
      case binary_operator::GREATER: return cmp > 0;
      case binary_operator::GREATER_EQUAL: return cmp >= 0;
      default: return false;
    }
  }
};

bool try_inline_string_scalar_comparison(mutable_column_view& out,
                                         column_view const& col,
                                         scalar const& s,
                                         bool scalar_is_lhs,
                                         binary_operator op,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  if (col.type().id() != type_id::STRING || s.type().id() != type_id::STRING ||
      out.type().id() != type_id::BOOL8) {
    return false;
  }
  switch (op) {
    case binary_operator::EQUAL:
    case binary_operator::NOT_EQUAL:
    case binary_operator::LESS:
    case binary_operator::LESS_EQUAL:
    case binary_operator::GREATER:
    case binary_operator::GREATER_EQUAL:
    case binary_operator::NULL_EQUALS:
    case binary_operator::NULL_NOT_EQUALS: break;
    default: return false;
  }
  if (col.num_children() == 0 || !s.has_host_valid()) { return false; }
  auto const& str_scalar = static_cast<string_scalar const&>(s);
  bool const s_valid     = s.host_valid();
  if (s_valid && !str_scalar.has_host_value()) { return false; }
  size_type const s_len = s_valid ? static_cast<size_type>(str_scalar.host_value().size()) : 0;
  if (s_len > kMaxInlineStringScalarBytes) { return false; }
  auto const offsets_col = col.child(strings_column_view::offsets_column_index);
  if (offsets_col.offset() != 0) { return false; }

  inline_string_scalar_cmp_functor func{};
  func.d_chars       = col.head<char>();
  func.d_offsets     = offsets_col.head();
  func.offsets_type  = offsets_col.type();
  func.d_null_mask   = col.null_mask();
  func.col_offset    = col.offset();
  func.col_nullable  = col.nullable();
  func.scalar_is_lhs = scalar_is_lhs;
  func.scalar_valid  = s_valid;
  func.op            = op;
  func.scalar_len    = s_len;
  if (s_valid && s_len > 0) {
    std::memcpy(func.scalar_bytes, str_scalar.host_value().data(), s_len);
  }

  thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                    cuda::counting_iterator<size_type>{0},
                    cuda::counting_iterator<size_type>{out.size()},
                    out.data<bool>(),
                    func);
  return true;
}

void operator_dispatcher(mutable_column_view& out,
                         column_view const& lhs,
                         column_view const& rhs,
                         bool is_lhs_scalar,
                         bool is_rhs_scalar,
                         binary_operator op,
                         nan_semantics semantics,
                         cuda::stream_ref stream)
{
  // clang-format off
switch (op) {
case binary_operator::ADD:                  apply_binary_op<ops::Add>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::SUB:                  apply_binary_op<ops::Sub>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::MUL:                  apply_binary_op<ops::Mul>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::DIV:                  apply_binary_op<ops::Div>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::TRUE_DIV:             apply_binary_op<ops::TrueDiv>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::FLOOR_DIV:            apply_binary_op<ops::FloorDiv>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::MOD:                  apply_binary_op<ops::Mod>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::PYMOD:                apply_binary_op<ops::PyMod>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::POW:                  apply_binary_op<ops::Pow>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::INT_POW:               apply_binary_op<ops::IntPow>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::EQUAL:
case binary_operator::NOT_EQUAL:
if(out.type().id() != type_id::BOOL8) CUDF_FAIL("Output type of Comparison operator should be bool type");
dispatch_equality_op(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, op, semantics, stream); break;
case binary_operator::LESS:                 apply_binary_op<ops::Less>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::GREATER:              apply_binary_op<ops::Greater>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::LESS_EQUAL:           apply_binary_op<ops::LessEqual>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::GREATER_EQUAL:        apply_binary_op<ops::GreaterEqual>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::BITWISE_AND:          apply_binary_op<ops::BitwiseAnd>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::BITWISE_OR:           apply_binary_op<ops::BitwiseOr>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::BITWISE_XOR:          apply_binary_op<ops::BitwiseXor>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::LOGICAL_AND:          apply_binary_op<ops::LogicalAnd>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::LOGICAL_OR:           apply_binary_op<ops::LogicalOr>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
/*
case binary_operator::GENERIC_BINARY:      // Cannot be compiled, should be called by jit::binary_operation
*/
case binary_operator::SHIFT_LEFT:           apply_binary_op<ops::ShiftLeft>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::SHIFT_RIGHT:          apply_binary_op<ops::ShiftRight>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::SHIFT_RIGHT_UNSIGNED: apply_binary_op<ops::ShiftRightUnsigned>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::LOG_BASE:             apply_binary_op<ops::LogBase>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::ATAN2:                apply_binary_op<ops::ATan2>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::PMOD:                 apply_binary_op<ops::PMod>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::NULL_EQUALS:          apply_binary_op<ops::NullEquals>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::NULL_NOT_EQUALS:      apply_binary_op<ops::NullNotEquals>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::NULL_MAX:             apply_binary_op<ops::NullMax>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::NULL_MIN:             apply_binary_op<ops::NullMin>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::NULL_LOGICAL_AND:     apply_binary_op<ops::NullLogicalAnd>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
case binary_operator::NULL_LOGICAL_OR:      apply_binary_op<ops::NullLogicalOr>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics, stream); break;
default:;
}
  // clang-format on
}

// vector_vector
void binary_operation(mutable_column_view& out,
                      column_view const& lhs,
                      column_view const& rhs,
                      binary_operator op,
                      nan_semantics semantics,
                      cuda::stream_ref stream,
                      cudf::memory_resources)
{
  operator_dispatcher(out, lhs, rhs, false, false, op, semantics, stream);
}
// scalar_vector
void binary_operation(mutable_column_view& out,
                      scalar const& lhs,
                      column_view const& rhs,
                      binary_operator op,
                      nan_semantics semantics,
                      cuda::stream_ref stream,
                      cudf::memory_resources mr)
{
  if (try_host_fixed_width_scalar_binary_op(out, rhs, lhs, true, op, semantics, stream)) { return; }
  if (try_inline_string_scalar_comparison(out, rhs, lhs, true, op, stream, mr)) { return; }
  auto const temp_mr = mr.get_temporary_mr();
  auto [lhsv, aux]   = scalar_to_column_view(lhs, stream, cudf::memory_resources{temp_mr, temp_mr});
  operator_dispatcher(out, lhsv, rhs, true, false, op, semantics, stream);
}
// vector_scalar
void binary_operation(mutable_column_view& out,
                      column_view const& lhs,
                      scalar const& rhs,
                      binary_operator op,
                      nan_semantics semantics,
                      cuda::stream_ref stream,
                      cudf::memory_resources mr)
{
  if (try_host_fixed_width_scalar_binary_op(out, lhs, rhs, false, op, semantics, stream)) {
    return;
  }
  if (try_inline_string_scalar_comparison(out, lhs, rhs, false, op, stream, mr)) { return; }
  auto const temp_mr = mr.get_temporary_mr();
  auto [rhsv, aux]   = scalar_to_column_view(rhs, stream, cudf::memory_resources{temp_mr, temp_mr});
  operator_dispatcher(out, lhs, rhsv, false, true, op, semantics, stream);
}

namespace detail {
void apply_sorting_struct_binary_op(mutable_column_view& out,
                                    column_view const& lhs,
                                    column_view const& rhs,
                                    bool is_lhs_scalar,
                                    bool is_rhs_scalar,
                                    binary_operator op,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr)
{
  CUDF_EXPECTS(lhs.type().id() == type_id::STRUCT && rhs.type().id() == type_id::STRUCT,
               "Both columns must be struct columns");
  CUDF_EXPECTS(!cudf::structs::detail::is_or_has_nested_lists(lhs) and
                 !cudf::structs::detail::is_or_has_nested_lists(rhs),
               "List type is not supported");
  // Struct child column type and structure mismatches are caught within the two_table_comparator
  switch (op) {
    case binary_operator::EQUAL: [[fallthrough]];
    case binary_operator::NOT_EQUAL: [[fallthrough]];
    case binary_operator::NULL_EQUALS: [[fallthrough]];
    case binary_operator::NULL_NOT_EQUALS:
      detail::apply_struct_equality_op(
        out,
        lhs,
        rhs,
        is_lhs_scalar,
        is_rhs_scalar,
        op,
        cudf::detail::row::equality::nan_equal_physical_equality_comparator{},
        stream,
        mr);
      break;
    case binary_operator::LESS:
      detail::apply_struct_binary_op<ops::Less>(
        out,
        lhs,
        rhs,
        is_lhs_scalar,
        is_rhs_scalar,
        cudf::detail::row::lexicographic::sorting_physical_element_comparator{},
        stream,
        mr);
      break;
    case binary_operator::GREATER:
      detail::apply_struct_binary_op<ops::Greater>(
        out,
        lhs,
        rhs,
        is_lhs_scalar,
        is_rhs_scalar,
        cudf::detail::row::lexicographic::sorting_physical_element_comparator{},
        stream,
        mr);
      break;
    case binary_operator::LESS_EQUAL:
      detail::apply_struct_binary_op<ops::LessEqual>(
        out,
        lhs,
        rhs,
        is_lhs_scalar,
        is_rhs_scalar,
        cudf::detail::row::lexicographic::sorting_physical_element_comparator{},
        stream,
        mr);
      break;
    case binary_operator::GREATER_EQUAL:
      detail::apply_struct_binary_op<ops::GreaterEqual>(
        out,
        lhs,
        rhs,
        is_lhs_scalar,
        is_rhs_scalar,
        cudf::detail::row::lexicographic::sorting_physical_element_comparator{},
        stream,
        mr);
      break;
    default: CUDF_FAIL("Unsupported operator for structs");
  }
}
}  // namespace detail
}  // namespace compiled
}  // namespace binops
}  // namespace cudf
