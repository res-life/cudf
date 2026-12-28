/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "cudf_jni_apis.hpp"

#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <cstring>
#include <memory>
#include <string_view>

namespace cudf::jni {

inline cudf::string_scalar make_host_string_scalar(JNIEnv* env,
                                                   jboolean j_valid,
                                                   jbyteArray j_bytes)
{
  bool const valid = static_cast<bool>(j_valid);
  if (!valid || j_bytes == nullptr) { return cudf::string_scalar(std::string_view{}, false); }
  jsize const len = env->GetArrayLength(j_bytes);
  if (len <= 64) {
    jbyte stack_buf[64];
    if (len > 0) { env->GetByteArrayRegion(j_bytes, 0, len, stack_buf); }
    return cudf::string_scalar(
      std::string_view(reinterpret_cast<char const*>(stack_buf), static_cast<size_t>(len)), true);
  }
  cudf::jni::native_jbyteArray arr(env, j_bytes);
  return cudf::string_scalar(
    std::string_view(reinterpret_cast<char const*>(arr.data()), static_cast<size_t>(arr.size())),
    true);
}

inline std::unique_ptr<cudf::scalar> make_host_scalar_unique(JNIEnv* env,
                                                             jint dtype_id,
                                                             jint scale,
                                                             jboolean j_valid,
                                                             jlong primitive_bits,
                                                             jbyteArray j_bytes)
{
  bool const valid = static_cast<bool>(j_valid);
  switch (static_cast<cudf::type_id>(dtype_id)) {
    case cudf::type_id::EMPTY:
    case cudf::type_id::BOOL8:
      return std::make_unique<cudf::numeric_scalar<bool>>(primitive_bits != 0, valid);
    case cudf::type_id::INT8:
      return std::make_unique<cudf::numeric_scalar<int8_t>>(static_cast<int8_t>(primitive_bits),
                                                            valid);
    case cudf::type_id::UINT8:
      return std::make_unique<cudf::numeric_scalar<uint8_t>>(static_cast<uint8_t>(primitive_bits),
                                                             valid);
    case cudf::type_id::INT16:
      return std::make_unique<cudf::numeric_scalar<int16_t>>(static_cast<int16_t>(primitive_bits),
                                                             valid);
    case cudf::type_id::UINT16:
      return std::make_unique<cudf::numeric_scalar<uint16_t>>(static_cast<uint16_t>(primitive_bits),
                                                              valid);
    case cudf::type_id::INT32:
      return std::make_unique<cudf::numeric_scalar<int32_t>>(static_cast<int32_t>(primitive_bits),
                                                             valid);
    case cudf::type_id::UINT32:
      return std::make_unique<cudf::numeric_scalar<uint32_t>>(static_cast<uint32_t>(primitive_bits),
                                                              valid);
    case cudf::type_id::INT64:
      return std::make_unique<cudf::numeric_scalar<int64_t>>(static_cast<int64_t>(primitive_bits),
                                                             valid);
    case cudf::type_id::UINT64:
      return std::make_unique<cudf::numeric_scalar<uint64_t>>(static_cast<uint64_t>(primitive_bits),
                                                              valid);
    case cudf::type_id::FLOAT32: {
      int32_t const bits = static_cast<int32_t>(primitive_bits);
      float val{};
      std::memcpy(&val, &bits, sizeof(float));
      return std::make_unique<cudf::numeric_scalar<float>>(val, valid);
    }
    case cudf::type_id::FLOAT64: {
      double val{};
      std::memcpy(&val, &primitive_bits, sizeof(double));
      return std::make_unique<cudf::numeric_scalar<double>>(val, valid);
    }
    case cudf::type_id::TIMESTAMP_DAYS:
      return std::make_unique<cudf::timestamp_scalar<cudf::timestamp_D>>(
        static_cast<int32_t>(primitive_bits), valid);
    case cudf::type_id::TIMESTAMP_SECONDS:
      return std::make_unique<cudf::timestamp_scalar<cudf::timestamp_s>>(
        static_cast<int64_t>(primitive_bits), valid);
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return std::make_unique<cudf::timestamp_scalar<cudf::timestamp_ms>>(
        static_cast<int64_t>(primitive_bits), valid);
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      return std::make_unique<cudf::timestamp_scalar<cudf::timestamp_us>>(
        static_cast<int64_t>(primitive_bits), valid);
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return std::make_unique<cudf::timestamp_scalar<cudf::timestamp_ns>>(
        static_cast<int64_t>(primitive_bits), valid);
    case cudf::type_id::DURATION_DAYS:
      return std::make_unique<cudf::duration_scalar<cudf::duration_D>>(
        static_cast<int32_t>(primitive_bits), valid);
    case cudf::type_id::DURATION_SECONDS:
      return std::make_unique<cudf::duration_scalar<cudf::duration_s>>(
        static_cast<int64_t>(primitive_bits), valid);
    case cudf::type_id::DURATION_MILLISECONDS:
      return std::make_unique<cudf::duration_scalar<cudf::duration_ms>>(
        static_cast<int64_t>(primitive_bits), valid);
    case cudf::type_id::DURATION_MICROSECONDS:
      return std::make_unique<cudf::duration_scalar<cudf::duration_us>>(
        static_cast<int64_t>(primitive_bits), valid);
    case cudf::type_id::DURATION_NANOSECONDS:
      return std::make_unique<cudf::duration_scalar<cudf::duration_ns>>(
        static_cast<int64_t>(primitive_bits), valid);
    case cudf::type_id::DECIMAL32:
      return std::make_unique<cudf::fixed_point_scalar<numeric::decimal32>>(
        static_cast<int32_t>(primitive_bits), numeric::scale_type{scale}, valid);
    case cudf::type_id::DECIMAL64:
      return std::make_unique<cudf::fixed_point_scalar<numeric::decimal64>>(
        static_cast<int64_t>(primitive_bits), numeric::scale_type{scale}, valid);
    case cudf::type_id::DECIMAL128: {
      __int128_t val = 0;
      if (valid && j_bytes != nullptr) {
        jbyte stack_buf[16];
        jsize const len = env->GetArrayLength(j_bytes);
        CUDF_EXPECTS(len == 16, "Invalid DECIMAL128 byte array length");
        env->GetByteArrayRegion(j_bytes, 0, 16, stack_buf);
        std::memcpy(&val, stack_buf, sizeof(__int128_t));
      }
      return std::make_unique<cudf::fixed_point_scalar<numeric::decimal128>>(
        val, numeric::scale_type{scale}, valid);
    }
    case cudf::type_id::STRING:
      return std::make_unique<cudf::string_scalar>(make_host_string_scalar(env, j_valid, j_bytes));
    default: CUDF_FAIL("Unsupported host scalar type");
  }
}

template <typename Fn>
auto with_host_scalar(JNIEnv* env,
                      jint dtype_id,
                      jint scale,
                      jboolean j_valid,
                      jlong primitive_bits,
                      jbyteArray j_bytes,
                      Fn&& fn)
{
  bool const valid = static_cast<bool>(j_valid);
  switch (static_cast<cudf::type_id>(dtype_id)) {
    case cudf::type_id::EMPTY:
    case cudf::type_id::BOOL8: {
      cudf::numeric_scalar<bool> s(primitive_bits != 0, valid);
      return fn(s);
    }
    case cudf::type_id::INT8: {
      cudf::numeric_scalar<int8_t> s(static_cast<int8_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::UINT8: {
      cudf::numeric_scalar<uint8_t> s(static_cast<uint8_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::INT16: {
      cudf::numeric_scalar<int16_t> s(static_cast<int16_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::UINT16: {
      cudf::numeric_scalar<uint16_t> s(static_cast<uint16_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::INT32: {
      cudf::numeric_scalar<int32_t> s(static_cast<int32_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::UINT32: {
      cudf::numeric_scalar<uint32_t> s(static_cast<uint32_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::INT64: {
      cudf::numeric_scalar<int64_t> s(static_cast<int64_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::UINT64: {
      cudf::numeric_scalar<uint64_t> s(static_cast<uint64_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::FLOAT32: {
      int32_t const bits = static_cast<int32_t>(primitive_bits);
      float val{};
      std::memcpy(&val, &bits, sizeof(float));
      cudf::numeric_scalar<float> s(val, valid);
      return fn(s);
    }
    case cudf::type_id::FLOAT64: {
      double val{};
      std::memcpy(&val, &primitive_bits, sizeof(double));
      cudf::numeric_scalar<double> s(val, valid);
      return fn(s);
    }
    case cudf::type_id::TIMESTAMP_DAYS: {
      cudf::timestamp_scalar<cudf::timestamp_D> s(static_cast<int32_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::TIMESTAMP_SECONDS: {
      cudf::timestamp_scalar<cudf::timestamp_s> s(static_cast<int64_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::TIMESTAMP_MILLISECONDS: {
      cudf::timestamp_scalar<cudf::timestamp_ms> s(static_cast<int64_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::TIMESTAMP_MICROSECONDS: {
      cudf::timestamp_scalar<cudf::timestamp_us> s(static_cast<int64_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::TIMESTAMP_NANOSECONDS: {
      cudf::timestamp_scalar<cudf::timestamp_ns> s(static_cast<int64_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::DURATION_DAYS: {
      cudf::duration_scalar<cudf::duration_D> s(static_cast<int32_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::DURATION_SECONDS: {
      cudf::duration_scalar<cudf::duration_s> s(static_cast<int64_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::DURATION_MILLISECONDS: {
      cudf::duration_scalar<cudf::duration_ms> s(static_cast<int64_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::DURATION_MICROSECONDS: {
      cudf::duration_scalar<cudf::duration_us> s(static_cast<int64_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::DURATION_NANOSECONDS: {
      cudf::duration_scalar<cudf::duration_ns> s(static_cast<int64_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::DECIMAL32: {
      cudf::fixed_point_scalar<numeric::decimal32> s(
        static_cast<int32_t>(primitive_bits), numeric::scale_type{scale}, valid);
      return fn(s);
    }
    case cudf::type_id::DECIMAL64: {
      cudf::fixed_point_scalar<numeric::decimal64> s(
        static_cast<int64_t>(primitive_bits), numeric::scale_type{scale}, valid);
      return fn(s);
    }
    case cudf::type_id::DECIMAL128: {
      __int128_t val = 0;
      if (valid && j_bytes != nullptr) {
        jbyte stack_buf[16];
        jsize const len = env->GetArrayLength(j_bytes);
        CUDF_EXPECTS(len == 16, "Invalid DECIMAL128 byte array length");
        env->GetByteArrayRegion(j_bytes, 0, 16, stack_buf);
        std::memcpy(&val, stack_buf, sizeof(__int128_t));
      }
      cudf::fixed_point_scalar<numeric::decimal128> s(val, numeric::scale_type{scale}, valid);
      return fn(s);
    }
    case cudf::type_id::STRING: {
      if (!valid || j_bytes == nullptr) {
        cudf::string_scalar s(std::string_view{}, false);
        return fn(s);
      }
      jsize const len = env->GetArrayLength(j_bytes);
      if (len <= 64) {
        jbyte stack_buf[64];
        if (len > 0) { env->GetByteArrayRegion(j_bytes, 0, len, stack_buf); }
        cudf::string_scalar s(
          std::string_view(reinterpret_cast<char const*>(stack_buf), static_cast<size_t>(len)),
          true);
        return fn(s);
      }
      cudf::jni::native_jbyteArray arr(env, j_bytes);
      cudf::string_scalar s(std::string_view(reinterpret_cast<char const*>(arr.data()),
                                             static_cast<size_t>(arr.size())),
                            true);
      return fn(s);
    }
    default: CUDF_FAIL("Unsupported host scalar type");
  }
}

}  // namespace cudf::jni
