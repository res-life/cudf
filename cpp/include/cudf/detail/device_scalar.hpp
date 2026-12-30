/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/host_vector.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/stream>

#include <type_traits>
#include <utility>

namespace CUDF_EXPORT cudf {
namespace detail {

template <typename T>
class device_scalar {
 public:
  static_assert(std::is_trivially_copyable_v<T>,
                "cudf::detail::device_scalar<T> requires T to be trivially copyable");
  using value_type = T;

#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
  ~device_scalar() = default;

  device_scalar(device_scalar&& other) noexcept      = default;
  device_scalar& operator=(device_scalar&&) noexcept = default;

  device_scalar(device_scalar const&)            = delete;
  device_scalar& operator=(device_scalar const&) = delete;

  device_scalar() = delete;

  explicit device_scalar(cuda::stream_ref stream,
                         cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref())
    : _storage{stream, mr, 1, cuda::no_init},
      _mr{mr},
      _stream{stream},
      _host_valid{false},
      _device_allocated{true},
      _mutable_ptr_exposed{false}
  {
  }

  explicit device_scalar(T const& initial_value,
                         cuda::stream_ref stream,
                         cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref())
    : _storage{stream, mr},
      _mr{mr},
      _stream{stream},
      _host_value{initial_value},
      _host_valid{true},
      _device_allocated{false},
      _mutable_ptr_exposed{false}
  {
  }

  device_scalar(device_scalar const& other,
                cuda::stream_ref stream,
                cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref())
    : _storage{other._host_valid ? cuda::device_buffer<T>{stream, mr}
                                 : cuda::device_buffer<T>{stream, mr, other._storage}},
      _mr{mr},
      _stream{stream},
      _host_value{other._host_value},
      _host_valid{other._host_valid},
      _device_allocated{!other._host_valid},
      _mutable_ptr_exposed{false}
  {
  }

  [[nodiscard]] bool has_host_value() const noexcept { return _host_valid; }

  [[nodiscard]] T const& host_value() const noexcept { return _host_value; }

  [[nodiscard]] T value(cuda::stream_ref stream) const
  {
    if (_host_valid) { return _host_value; }
    T result{};
    cuda_memcpy<T>(host_span<T>{&result, 1}, device_span<T const>{_storage.data(), 1}, stream);
    return result;
  }

  void set_value_async(T const& value, cuda::stream_ref stream)
  {
    _host_value = value;
    _host_valid = !_mutable_ptr_exposed;
    _stream     = stream;
    if (_device_allocated) {
      async_write_small_device_bytes(_storage.data(), &_host_value, sizeof(T), stream);
    }
  }

  void set_value_async(T&& value, cuda::stream_ref stream)
  {
    _host_value = std::move(value);
    _host_valid = !_mutable_ptr_exposed;
    _stream     = stream;
    if (_device_allocated) {
      async_write_small_device_bytes(_storage.data(), &_host_value, sizeof(T), stream);
    }
  }

  void set_value_to_zero_async(cuda::stream_ref stream) { set_value_async(T{}, stream); }

  [[nodiscard]] T* data()
  {
    materialize_device();
    _host_valid          = false;
    _mutable_ptr_exposed = true;
    return _storage.data();
  }

  [[nodiscard]] T const* data() const
  {
    materialize_device();
    return _storage.data();
  }

 private:
  void materialize_device() const
  {
    if (!_device_allocated) {
      _storage = cuda::device_buffer<T>{_stream, _mr, 1, cuda::no_init};
      if (_host_valid) {
        async_write_small_device_bytes(_storage.data(), &_host_value, sizeof(T), _stream);
      }
      _device_allocated = true;
    }
  }

  mutable cuda::device_buffer<T> _storage;
  cuda::mr::device_resource_ref _mr;
  mutable cuda::stream_ref _stream;
  T _host_value{};
  bool _host_valid{false};
  mutable bool _device_allocated{false};
  bool _mutable_ptr_exposed{false};
};

}  // namespace detail
}  // namespace CUDF_EXPORT cudf
