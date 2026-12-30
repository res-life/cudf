/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "io/utilities/block_utils.cuh"
#include "parquet_gpu.hpp"

#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>

#include <cooperative_groups.h>
#include <cuda/barrier>
#include <cuda/cmath>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/iterator>
#include <cuda/std/memory>
#include <cuda/std/type_traits>

namespace cudf::io::parquet::detail {

namespace cg = cooperative_groups;

template <int num_threads>
__device__ constexpr int rle_stream_required_run_buffer_size()
{
  constexpr int num_rle_stream_decode_warps = (num_threads / cudf::detail::warp_size) - 1;
  return (num_rle_stream_decode_warps * 2);
}

/**
 * @brief Read a 32-bit varint integer
 *
 * @param[in,out] cur The current data position, updated after the read
 * @param[in] end The end data position
 *
 * @return The 32-bit value read
 */
inline __device__ uint32_t get_vlq32(uint8_t const*& cur, uint8_t const* end)
{
  uint32_t v = *cur++;
  if (v >= 0x80 && cur < end) {
    v = (v & 0x7f) | ((*cur++) << 7);
    if (v >= (0x80 << 7) && cur < end) {
      v = (v & ((0x7f << 7) | 0x7f)) | ((*cur++) << 14);
      if (v >= (0x80 << 14) && cur < end) {
        v = (v & ((0x7f << 14) | (0x7f << 7) | 0x7f)) | ((*cur++) << 21);
        if (v >= (0x80 << 21) && cur < end) {
          v = (v & ((0x7f << 21) | (0x7f << 14) | (0x7f << 7) | 0x7f)) | ((*cur++) << 28);
        }
      }
    }
  }
  return v;
}

/**
 * @brief RLE run decode function per warp.
 *
 * @param output output data buffer
 * @param level_run RLE run header
 * @param run_start beginning of data for RLE run
 * @param end pointer to the end of data for RLE run
 * @param run_output_pos absolute output position for this run
 * @param run_offset offset after run_output_pos this call to decode starts outputting at
 * @param size length that will be decoded in this decode call, truncated to fit output buffer
 * @param level_bits bits needed to encode max values in the run (definition, dictionary)
 * @param lane warp lane that is executing this decode call
 */
template <typename level_t, int max_output_values>
__device__ inline void decode(level_t* const output,
                              int const level_run,
                              uint8_t const* const run_start,
                              uint8_t const* const end,
                              int const run_output_pos,
                              int const run_offset,
                              int const size,
                              int level_bits,
                              int lane)
{
  // local output_pos for this `decode` call.
  int decode_output_pos = 0;
  int remain            = size;

  // for bitpacked/literal runs, total size is always a multiple of 8. so we need to take care if
  // we are not starting/ending exactly on a run boundary
  uint8_t const* cur;
  if (is_literal_run(level_run)) {
    int const effective_offset = cuda::round_down(run_offset, 8);
    int const lead_values      = (run_offset - effective_offset);
    decode_output_pos -= lead_values;
    remain += lead_values;
    cur = run_start + ((effective_offset >> 3) * level_bits);
  }

  // if this is a repeated run, compute the repeated value
  int level_val;
  if (is_repeated_run(level_run)) {
    level_val = run_start[0];
    if constexpr (sizeof(level_t) > 1) {
      if (level_bits > 8) {
        level_val |= run_start[1] << 8;
        if constexpr (sizeof(level_t) > 2) {
          if (level_bits > 16) {
            level_val |= run_start[2] << 16;
            if (level_bits > 24) { level_val |= run_start[3] << 24; }
          }
        }
      }
    }
  }

  // process
  while (remain > 0) {
    int const batch_len = min(32, remain);

    // if this is a literal run. each thread computes its own level_val
    if (is_literal_run(level_run)) {
      int const batch_len8 = (batch_len + 7) >> 3;
      if (lane < batch_len) {
        int bitpos                = lane * level_bits;
        uint8_t const* cur_thread = cur + (bitpos >> 3);
        bitpos &= 7;
        level_val = 0;
        if (cur_thread < end) { level_val = cur_thread[0]; }
        cur_thread++;
        if (level_bits > 8 - bitpos && cur_thread < end) {
          level_val |= cur_thread[0] << 8;
          cur_thread++;
          if (level_bits > 16 - bitpos && cur_thread < end) {
            level_val |= cur_thread[0] << 16;
            cur_thread++;
            if (level_bits > 24 - bitpos && cur_thread < end) { level_val |= cur_thread[0] << 24; }
          }
        }
        level_val = (level_val >> bitpos) & ((1 << level_bits) - 1);
      }

      cur += batch_len8 * level_bits;
    }

    // store level_val
    if (lane < batch_len && (lane + decode_output_pos) >= 0) {
      auto const idx = lane + run_output_pos + run_offset + decode_output_pos;
      output[rolling_index<max_output_values>(idx)] = level_val;
    }
    remain -= batch_len;
    decode_output_pos += batch_len;
  }
}

// a single rle run. may be broken up into multiple rle_batches
struct rle_run {
  int size;        // total size of the run
  int output_pos;  // absolute position of this run w.r.t output
  uint8_t const* start;
  int level_run;  // level_run header value
  int remaining;  // number of output items remaining to be decoded
};

// a stream of rle_runs
template <typename level_t,
          int decode_threads,
          int max_output_values,
          bool use_chunked_expand   = false,
          int smem_stage_size_bytes = 8 * 1024>
struct rle_stream {
  static constexpr int num_rle_stream_decode_threads = decode_threads;
  // the -1 here is for the look-ahead warp that fills in the list of runs to be decoded
  // in an overlapped manner. so if we had 16 total warps:
  // - warp 0 would be filling in batches of runs to be processed
  // - warps 1-15 would be decoding the previous batch of runs generated
  static constexpr int num_rle_stream_decode_warps =
    (num_rle_stream_decode_threads / cudf::detail::warp_size) - 1;

  static constexpr int run_buffer_size = rle_stream_required_run_buffer_size<decode_threads>();

  // Bit packing of `run_desc` (chunked-expand path). The 32-bit descriptor
  // stores a byte offset into the encoded level stream (`cur - s_start`) in
  // its low 31 bits and uses the top bit as a flag: 1 = literal (bit-packed)
  // run, 0 = RLE (repeated-value) run. Keeping both in one word lets Phase 1
  // publish a single 32-bit value per run into shared memory and lets Phase 2
  // dispatch on the flag without a second load.
  //
  // Invariant enforced by `cudf_assert` at parse time: (cur - s_start) fits in
  // 31 bits, i.e. the encoded level stream for a single Parquet page is < 2
  // GiB. Parquet page payloads are orders of magnitude smaller than this in
  // practice.
  static constexpr uint32_t run_desc_literal_flag = 1u << 31;
  static constexpr uint32_t run_desc_offset_mask  = 0x7fffffffu;

  int level_bits;
  uint8_t const* s_start;
  uint8_t const* cur;
  uint8_t const* end;

  int total_values;
  int cur_values;

  level_t* output;

  rle_run* runs;

  int output_pos;

  int fill_index;
  int decode_index;

  // Values of the next run already skipped by `skip_runs`
  int first_run_skip;

  // Partial-run resume state for chunked-expand across rolling-buffer calls and skip_runs.
  int pending_run_len;
  int pending_run_offset;
  uint32_t pending_run_meta;

  // Persistent sm.run cache cursor for bounded rolling-buffer chunked-expand callers.
  int cache_pos;
  int cache_total;

  // Optional shared-memory staging of the encoded byte stream. When init() is
  // given a scratch buffer large enough to hold [start, end), the stream is
  // copied into it once (block-cooperatively) and cur/end are rebased into
  // shared memory. This turns the serial run-header parse that dominates
  // fill_run_batch() from a chain of dependent L2 loads into shared-memory
  // loads. It stages *raw encoded bytes*, so it is level_t- and
  // level_bits-agnostic: definition/repetition levels, dictionary indices, and
  // boolean streams all benefit with identical code. Streams that do not fit
  // the budget transparently fall back to parsing from global.
  static constexpr int smem_stage_size = smem_stage_size_bytes;

  // Ring-mode streams need a shared-memory ring buffer of run headers to
  // coordinate the producer/consumer warps in decode_next_ring. Chunked-expand
  // streams parse run headers directly into per-chunk shared tables and never
  // touch `runs`, so we forbid supplying one to catch accidental waste.
  __device__ rle_stream(rle_run* _runs)
    requires(!use_chunked_expand)
    : runs(_runs)
  {
  }
  __device__ rle_stream()
    requires(use_chunked_expand)
    : runs(nullptr)
  {
  }

  __device__ inline bool is_last_decode_warp(int warp_id)
  {
    return warp_id == num_rle_stream_decode_warps;
  }

  template <typename Group>
  __device__ void init(Group const& group,
                       int _level_bits,
                       uint8_t const* _start,
                       uint8_t const* _end,
                       level_t* _output,
                       int _total_values,
                       uint8_t* _smem_stage                                   = nullptr,
                       cuda::barrier<cuda::thread_scope_block>* _copy_barrier = nullptr,
                       int stage_capacity                                     = smem_stage_size)
  {
    level_bits = _level_bits;
    // s_start is set below after any smem-staging rebase, so downstream code
    // that stores offsets relative to s_start (chunked-expand meta) works
    // uniformly whether cur points into global or shared memory.
    cur = _start;
    end = _end;

    output = _output;

    output_pos = 0;

    total_values       = _total_values;
    cur_values         = 0;
    fill_index         = 0;
    decode_index       = -1;  // signals the first iteration. Nothing to decode.
    first_run_skip     = 0;
    pending_run_len    = 0;
    pending_run_offset = 0;
    pending_run_meta   = 0;
    cache_pos          = -1;
    cache_total        = 0;

    cudf_assert(stage_capacity >= 0 and stage_capacity <= smem_stage_size);

    // If smem staging is active, use cuda::memcpy_async for a
    // block-cooperative global-to-shared copy that automatically dispatches to
    // the best copy path (cp.async, cp.async.bulk, or TMA) depending on the
    // hardware. Callers must provide a copy_barrier when using smem staging,
    // and must issue copy_barrier->arrive_and_wait() after init() to complete
    // the async copy.
    if (_smem_stage != nullptr) {
      auto* const smem_stage =
        static_cast<uint8_t const*>(cuda::std::assume_aligned<16>(_smem_stage));
      auto const len = static_cast<int>(cuda::std::distance(_start, _end));
      cudf_assert(len >= 0 && "rle_stream::init: _end must be >= _start");
      if (len > 0 && len <= stage_capacity) {
        cuda::memcpy_async(group, _smem_stage, _start, static_cast<size_t>(len), *_copy_barrier);
        // Rebase the parse cursor and end onto the shared copy. All downstream
        // reads (get_rle_run_info, decode, skip_runs) follow cur/end and now hit
        // shared memory with no other changes required.
        cur = smem_stage;
        end = smem_stage + len;
      }
    }
    // Anchor s_start to the (possibly rebased) cur so chunked-expand meta
    // offsets index into the same memory space that the parse cursor uses.
    s_start = cur;
  }

  __device__ inline int get_rle_run_info(rle_run& run)
  {
    run.start     = cur;
    run.level_run = get_vlq32(run.start, end);

    // run_bytes includes the header size
    int run_bytes = run.start - cur;
    if (is_literal_run(run.level_run)) {
      // from the parquet spec: literal runs always come in multiples of 8 values.
      run.size = (run.level_run >> 1) * 8;
      run_bytes += cuda::ceil_div(run.size * level_bits, 8);
    } else {
      // repeated value run
      run.size = (run.level_run >> 1);
      run_bytes += cuda::ceil_div(level_bits, 8);
    }

    return run_bytes;
  }

  __device__ inline void fill_run_batch()
  {
    // decode_index == -1 means we are on the very first decode iteration for this stream.
    // In this first iteration we are filling up to half of the runs array to decode in the next
    // iteration. On subsequent iterations, decode_index >= 0 and we are going to fill as many run
    // slots available as we can, to fill up to the slot before decode_index. We are also always
    // bound by cur < end, making sure we stop decoding once we've reached the end of the stream.
    while (((decode_index == -1 && fill_index < num_rle_stream_decode_warps) ||
            fill_index < decode_index + run_buffer_size) &&
           cur < end) {
      // Encoding::RLE
      // Pass by reference to fill the runs shared memory with the run data
      auto& run           = runs[rolling_index<run_buffer_size>(fill_index)];
      int const run_bytes = get_rle_run_info(run);

      // the first run may start partway through, after values skipped by `skip_runs`
      run.remaining  = run.size - first_run_skip;
      run.output_pos = output_pos;
      first_run_skip = 0;

      cur += run_bytes;
      output_pos += run.size;
      fill_index++;
    }
  }

  template <typename Group>
  __device__ inline int decode_next_ring(Group const& group, int count)
  {
    int const output_count = min(count, total_values - cur_values);

    auto const warp          = cg::tiled_partition<cudf::detail::warp_size>(group);
    int const warp_id        = warp.meta_group_rank();
    int const warp_decode_id = warp_id - 1;
    int const warp_lane      = warp.thread_rank();

    __shared__ int values_processed_shared;
    __shared__ int decode_index_shared;
    __shared__ int fill_index_shared;
    // Do not use cg::invoke_one here: rle_stream member state is per-thread,
    // so persistent state must be owned by a stable, well-defined thread.
    if (group.thread_rank() == 0) {
      values_processed_shared = 0;
      decode_index_shared     = decode_index;
      fill_index_shared       = fill_index;
    }

    group.sync();

    fill_index = fill_index_shared;

    while (true) {
      // protect against threads advancing past the end of this loop
      // and updating shared variables.
      group.sync();

      // warp 0 reads ahead and fills `runs` array to be decoded by remaining warps.
      if (warp_id == 0) {
        // fill the next set of runs. fill_runs will generally be the bottleneck for any
        // kernel that uses an rle_stream.
        // Do not use cg::invoke_one here: fill_run_batch() advances per-thread
        // stream cursors, so the ring producer must always be lane 0.
        if (warp_lane == 0) {
          fill_run_batch();
          if (decode_index == -1) {
            // first time, set it to the beginning of the buffer (rolled)
            decode_index        = 0;
            decode_index_shared = decode_index;
          }
          fill_index_shared = fill_index;
        }
      }
      // remaining warps decode the runs, starting on the second iteration of this. the pipeline of
      // runs is also persistent across calls to decode_next, so on the second call to decode_next,
      // this branch will start doing work immediately.
      // decode_index == -1 means "first iteration", so we should skip decoding.
      else if (decode_index >= 0 && decode_index + warp_decode_id < fill_index) {
        int const run_index = decode_index + warp_decode_id;
        auto& run           = runs[rolling_index<run_buffer_size>(run_index)];
        // this is the total amount (absolute) we will write in this invocation
        // of `decode_next`.
        int const max_count = cur_values + output_count;
        // run.output_pos is absolute position, we start decoding
        // if it's supposed to fit in this call to `decode_next`.
        if (max_count > run.output_pos) {
          int remaining        = run.remaining;
          int const run_offset = run.size - remaining;
          // last_run_pos is the absolute position of the run, including
          // what was decoded last time.
          int const last_run_pos = run.output_pos + run_offset;

          // the amount we should process is the smallest of current remaining, or
          // space available in the output buffer (for that last run at the end of
          // a call to decode_next).
          int const batch_len = min(remaining, max_count - last_run_pos);
          decode<level_t, max_output_values>(output,
                                             run.level_run,
                                             run.start,
                                             end,
                                             run.output_pos,
                                             run_offset,
                                             batch_len,
                                             level_bits,
                                             warp_lane);

          warp.sync();
          if (warp_lane == 0) {
            // after writing this batch, are we at the end of the output buffer?
            auto const at_end = ((last_run_pos + batch_len - cur_values) == output_count);

            // update remaining for my warp
            remaining -= batch_len;
            // this is the last batch we will process this iteration if:
            // - either this run still has remaining values
            // - or it is consumed fully and its last index corresponds to output_count
            if (remaining > 0 || at_end) { values_processed_shared = output_count; }
            if (remaining == 0 && (at_end || is_last_decode_warp(warp_id))) {
              decode_index_shared = run_index + 1;
            }
            run.remaining = remaining;
          }
        }
      }
      group.sync();
      decode_index = decode_index_shared;
      fill_index   = fill_index_shared;
      if (values_processed_shared >= output_count) { break; }
    }

    cur_values += values_processed_shared;

    // valid for every thread
    return values_processed_shared;
  }

  /* Alternate decode path used when `use_chunked_expand` is true.
   *
   * Parses run headers cooperatively across the whole thread block using
   * parallel pointer-doubling over a shared-memory byte window (with a
   * single-thread fast path when the leading run already saturates the block),
   * then expands the resulting run table across all warps in contiguous
   * warp-aligned slices. Supports partial-run resume across rolling-buffer
   * calls and `skip_runs`.
   */
  // Aligned 2x32-bit funnel-shift unaligned 32-bit load.
  // Precondition: both [align_down(p, 4), align_down(p, 4) + 4) and (when unaligned) the next
  // 4-byte word lie within the accessible source buffer.
  __device__ static __forceinline__ uint32_t fast_unaligned_u32(uint8_t const* p)
  {
    auto const addr      = reinterpret_cast<uintptr_t>(p);
    auto const off       = static_cast<uint32_t>(addr & 3u);
    auto const* const ap = reinterpret_cast<uint32_t const*>(addr & ~uintptr_t{3});
    uint32_t const lo    = ap[0];
    return (off == 0u) ? lo : __funnelshift_r(lo, ap[1], off * 8u);
  }

  template <typename Group>
  __device__ inline int decode_next_chunked(Group const& group, int count)
  {
    int const output_count = min(count, total_values - cur_values);
    if (output_count <= 0) { return 0; }
    constexpr int bytes_per_thread  = 2;
    constexpr int win_bytes         = decode_threads * bytes_per_thread;
    constexpr int max_heads         = win_bytes + 2;
    constexpr int max_rounds        = (win_bytes <= 256) ? 8 : ((win_bytes <= 512) ? 9 : 10);
    constexpr int num_warps_t       = decode_threads / cudf::detail::warp_size;
    constexpr bool enable_run_cache = (max_output_values > 0 && max_output_values <= 32768);
    using off_t                     = cuda::std::conditional_t<enable_run_cache, uint16_t, int>;

    __shared__ __align__(16) uint8_t s_bytes[win_bytes + 16];
    __shared__ union {
      struct {
        uint16_t jmp[2][win_bytes];
        uint8_t mark[2][win_bytes];
      } pd;
      struct {
        off_t off[max_heads + 2];
        uint32_t meta[max_heads + 1];
      } run;
    } sm;
    __shared__ uint32_t s_warp_cnt[num_warps_t];
    __shared__ uint64_t s_warp_val[num_warps_t];

    // Double-buffered stream cursor and partial-run state so each iteration reads `cur_buf`
    // while writing `nxt_buf` without requiring an extra barrier before Phase 1 writes.
    __shared__ uint8_t const* s_cur[2];
    __shared__ int s_pend_len[2];
    __shared__ int s_pend_off[2];
    __shared__ uint32_t s_pend_meta[2];

    __shared__ uint32_t s_wbase_off;
    __shared__ int s_load_len;
    __shared__ int s_chunk_runs;
    __shared__ int s_chunk_total;
    __shared__ int s_first_run_off;

    int const tid             = group.thread_rank();
    auto const warp           = cg::tiled_partition<cudf::detail::warp_size>(group);
    int const lane            = warp.thread_rank();
    int const warp_id         = warp.meta_group_rank();
    int const value_width     = cuda::ceil_div(level_bits, 8);
    uint32_t const level_mask = (level_bits == 32) ? 0xffffffffu : ((1u << level_bits) - 1u);
    auto const start_addr     = reinterpret_cast<uintptr_t>(s_start);
    auto const end_addr       = reinterpret_cast<uintptr_t>(end);

    if constexpr (smem_stage_size > 0) { group.sync(); }

    int cur_buf       = 0;
    bool cur_synced   = false;
    int out_pos_total = cur_values;
    int const out_end = cur_values + output_count;

    while (out_pos_total < out_end) {
      int const room        = out_end - out_pos_total;
      int const nxt_buf     = cur_buf ^ 1;
      bool const from_cache = enable_run_cache && (cache_pos >= 0);
      if (!from_cache) {
        uint8_t const* const wstart = cur_synced ? s_cur[cur_buf] : cur;
        int const plen              = cur_synced ? s_pend_len[cur_buf] : pending_run_len;
        int const poff              = cur_synced ? s_pend_off[cur_buf] : pending_run_offset;
        uint32_t const pmeta        = cur_synced ? s_pend_meta[cur_buf] : pending_run_meta;
        bool const all_from_pending = (plen >= room);

        if (all_from_pending) {
          if (tid == 0) {
            int const take_pend =
              enable_run_cache ? min(plen, min(total_values - out_pos_total, 16384)) : room;
            sm.run.off[0]        = static_cast<off_t>(0);
            sm.run.off[1]        = static_cast<off_t>(take_pend);
            sm.run.meta[0]       = pmeta;
            s_chunk_runs         = 1;
            s_chunk_total        = take_pend;
            s_first_run_off      = poff;
            s_load_len           = 0;
            s_wbase_off          = 0u;
            s_cur[nxt_buf]       = wstart;
            s_pend_len[nxt_buf]  = plen - take_pend;
            s_pend_off[nxt_buf]  = (plen > take_pend) ? (poff + take_pend) : 0;
            s_pend_meta[nxt_buf] = pmeta;
          }
          group.sync();
        } else {
          size_t const rem_bytes = (wstart < end) ? static_cast<size_t>(end - wstart) : size_t{0};
          int const win_len =
            static_cast<int>(cuda::std::min<size_t>(static_cast<size_t>(win_bytes), rem_bytes));
          int const prefix_runs = (plen > 0) ? 1 : 0;
          int const prefix_vals = plen;

          bool fast_long_run = false;
          if (win_len > 0) {
            // Zero-barrier L1 broadcast peek of the first run header byte at wstart[0].
            // When the first run alone saturates a thread block (>=500 literal values, >=256 packed
            // bytes, or >=512 repeated values), walking consecutive saturating run headers on
            // tid==0 and jumping straight into Warp-Coalesced Phase 2 skips s_bytes copy,
            // 512-thread VLQ decode, pointer doubling, and warp-scan compaction (2x-3.5x faster on
            // unsorted dict pages) while adding zero barriers to dense short-run streams.
            uint8_t const b0 = wstart[0];
            if (b0 & 1u) {
              if (b0 & 0x80u) {
                fast_long_run = true;
              } else {
                int const ng  = static_cast<int>(b0 >> 1);
                fast_long_run = (ng * 8 >= 500) || (ng * level_bits >= 256);
              }
            } else if (b0 & 0x80u) {
              uint8_t const b1  = (rem_bytes > 1u) ? wstart[1] : 0u;
              uint32_t const rv = ((b0 & 0x7fu) >> 1) | (static_cast<uint32_t>(b1 & 0x7fu) << 6);
              fast_long_run     = ((b1 & 0x80u) != 0u) || (rv >= 512u);
            }
          }

          if (fast_long_run) {
            if (tid == 0) {
              int nr          = 0;
              uint64_t ftot   = 0ULL;
              sm.run.off[0]   = static_cast<off_t>(0);
              s_first_run_off = prefix_runs ? poff : 0;
              if (prefix_runs) {
                sm.run.off[1]  = static_cast<off_t>(prefix_vals);
                sm.run.meta[0] = pmeta;
                nr             = 1;
                ftot           = static_cast<uint64_t>(prefix_vals);
              }
              s_pend_len[nxt_buf]  = 0;
              s_pend_off[nxt_buf]  = 0;
              s_pend_meta[nxt_buf] = 0u;
              s_wbase_off          = 0u;
              s_load_len           = 0;

              uint8_t const* p            = wstart;
              constexpr int kMaxFastRuns  = 32;
              uint64_t const max_rem_page = static_cast<uint64_t>(total_values - out_pos_total);
              uint64_t const fast_cap     = enable_run_cache
                                              ? cuda::std::min<uint64_t>(max_rem_page, 16384ULL)
                                              : static_cast<uint64_t>(room);
              while (nr < kMaxFastRuns && ftot < fast_cap && p < end) {
                uint8_t const* q = p;
                uint32_t v       = *q++;
                if (v >= 0x80u && q < end) {
                  v = (v & 0x7fu) | (static_cast<uint32_t>(*q++) << 7);
                  if (v >= (0x80u << 7) && q < end) {
                    v = (v & ((0x7fu << 7) | 0x7fu)) | (static_cast<uint32_t>(*q++) << 14);
                    if (v >= (0x80u << 14) && q < end) {
                      v = (v & ((0x7fu << 14) | (0x7fu << 7) | 0x7fu)) |
                          (static_cast<uint32_t>(*q++) << 21);
                      if (v >= (0x80u << 21) && q < end) {
                        v = (v & ((0x7fu << 21) | (0x7fu << 14) | (0x7fu << 7) | 0x7fu)) |
                            (static_cast<uint32_t>(*q++) << 28);
                      }
                    }
                  }
                }
                uint32_t const pay_off = static_cast<uint32_t>(q - s_start);
                uint64_t r_vals;
                uint64_t pay_bytes;
                uint32_t meta;
                uint64_t const rem_allowed = (ftot < max_rem_page) ? (max_rem_page - ftot) : 0ULL;
                if (v & 1u) {
                  uint64_t const g = static_cast<uint64_t>(v >> 1);
                  r_vals           = cuda::std::min<uint64_t>(g * 8ULL, rem_allowed);
                  pay_bytes        = g * static_cast<uint64_t>(level_bits);
                  meta             = pay_off | run_desc_literal_flag;
                } else {
                  r_vals    = cuda::std::min<uint64_t>(static_cast<uint64_t>(v >> 1), rem_allowed);
                  pay_bytes = static_cast<uint64_t>(value_width);
                  if (level_bits < 32) {
                    uint32_t rv = (q < end) ? q[0] : 0u;
                    if constexpr (sizeof(level_t) > 1) {
                      if (level_bits > 8 && q + 1 < end) {
                        rv |= static_cast<uint32_t>(q[1]) << 8;
                        if constexpr (sizeof(level_t) > 2) {
                          if (level_bits > 16 && q + 2 < end) {
                            rv |= static_cast<uint32_t>(q[2]) << 16;
                            if (level_bits > 24 && q + 3 < end) {
                              rv |= static_cast<uint32_t>(q[3]) << 24;
                            }
                          }
                        }
                      }
                    }
                    meta = rv & run_desc_offset_mask;
                  } else {
                    meta = pay_off & run_desc_offset_mask;
                  }
                }
                if (r_vals == 0ULL) { break; }
                uint64_t const run_total_bytes = static_cast<uint64_t>(q - p) + pay_bytes;
                if (nr > prefix_runs && r_vals < 256ULL && run_total_bytes < 256ULL) { break; }

                uint64_t const re      = ftot + r_vals;
                uint64_t const clamp_e = cuda::std::min<uint64_t>(re, fast_cap);
                sm.run.off[nr + 1]     = static_cast<off_t>(clamp_e);
                sm.run.meta[nr]        = meta;
                ++nr;
                p = (static_cast<size_t>(end - q) > pay_bytes) ? (q + pay_bytes) : end;
                if (re > fast_cap) {
                  s_pend_len[nxt_buf]  = static_cast<int>(re - fast_cap);
                  s_pend_off[nxt_buf]  = static_cast<int>(fast_cap - ftot);
                  s_pend_meta[nxt_buf] = meta;
                }
                ftot = clamp_e;
              }
              s_cur[nxt_buf] = p;
              s_chunk_runs   = nr;
              s_chunk_total  = static_cast<int>(ftot);
            }
            group.sync();
          } else if (win_len > 0) {
            int const load_len = static_cast<int>(
              cuda::std::min<size_t>(static_cast<size_t>(win_bytes + 12), rem_bytes));
            // Strict in-bounds vectorized 4-byte load of s_bytes (zero out-of-bounds reads)
            if ((reinterpret_cast<uintptr_t>(wstart) & 3u) == 0u) {
              int const n_u32 = load_len >> 2;
              auto const* w32 = reinterpret_cast<uint32_t const*>(wstart);
              if (tid < n_u32) { reinterpret_cast<uint32_t*>(s_bytes)[tid] = w32[tid]; }
              if (tid + decode_threads < n_u32) {
                reinterpret_cast<uint32_t*>(s_bytes)[tid + decode_threads] =
                  w32[tid + decode_threads];
              }
              int const tail_b = (n_u32 << 2) + tid;
              if (tail_b < load_len) { s_bytes[tail_b] = wstart[tail_b]; }
            } else {
              // Safe interior [4 .. (n_u32*4)): ap[0] >= wstart and ap[1] < wstart + load_len.
              int const n_u32 = (load_len >= 8) ? ((load_len - 4) >> 2) : 0;
              if (tid >= 1 && tid < n_u32) {
                reinterpret_cast<uint32_t*>(s_bytes)[tid] = fast_unaligned_u32(wstart + (tid << 2));
              }
              if (tid + decode_threads < n_u32) {
                reinterpret_cast<uint32_t*>(s_bytes)[tid + decode_threads] =
                  fast_unaligned_u32(wstart + ((tid + decode_threads) << 2));
              }
              if (tid < 4 && tid < load_len) { s_bytes[tid] = wstart[tid]; }
              int const tail_start = (n_u32 > 1) ? (n_u32 << 2) : cuda::std::min(4, load_len);
              if (tail_start + tid < load_len) {
                s_bytes[tail_start + tid] = wstart[tail_start + tid];
              }
            }
            group.sync();

            uint64_t const max_rem_vals = static_cast<uint64_t>(total_values - out_pos_total);
            uint32_t const wbase_off    = static_cast<uint32_t>(wstart - s_start);
            uint32_t rlen[2]            = {0u, 0u};
            uint64_t fend[2]  = {static_cast<uint64_t>(win_len), static_cast<uint64_t>(win_len)};
            uint32_t rmeta[2] = {0u, 0u};

#pragma unroll
            for (int s = 0; s < 2; ++s) {
              int const pos = 2 * tid + s;
              uint16_t nxt  = static_cast<uint16_t>(win_len);
              if (pos < win_len) {
                int p      = pos;
                uint32_t v = s_bytes[p++];
                if (v >= 0x80u && p < load_len) {
                  v = (v & 0x7fu) | (static_cast<uint32_t>(s_bytes[p++]) << 7);
                  if (v >= (0x80u << 7) && p < load_len) {
                    v = (v & ((0x7fu << 7) | 0x7fu)) | (static_cast<uint32_t>(s_bytes[p++]) << 14);
                    if (v >= (0x80u << 14) && p < load_len) {
                      v = (v & ((0x7fu << 14) | (0x7fu << 7) | 0x7fu)) |
                          (static_cast<uint32_t>(s_bytes[p++]) << 21);
                      if (v >= (0x80u << 21) && p < load_len) {
                        v = (v & ((0x7fu << 21) | (0x7fu << 14) | (0x7fu << 7) | 0x7fu)) |
                            (static_cast<uint32_t>(s_bytes[p++]) << 28);
                      }
                    }
                  }
                }
                uint32_t const pay_off = wbase_off + static_cast<uint32_t>(p);
                uint64_t pay_bytes;
                if (v & 1u) {
                  uint64_t const g = static_cast<uint64_t>(v >> 1);
                  rlen[s] = static_cast<uint32_t>(cuda::std::min<uint64_t>(g * 8ULL, max_rem_vals));
                  pay_bytes = g * static_cast<uint64_t>(level_bits);
                  rmeta[s]  = pay_off | run_desc_literal_flag;
                } else {
                  rlen[s] = static_cast<uint32_t>(
                    cuda::std::min<uint64_t>(static_cast<uint64_t>(v >> 1), max_rem_vals));
                  pay_bytes = static_cast<uint64_t>(value_width);
                  if (level_bits < 32) {
                    uint32_t rv = (p < load_len) ? s_bytes[p] : 0u;
                    if constexpr (sizeof(level_t) > 1) {
                      if (level_bits > 8 && p + 1 < load_len) {
                        rv |= static_cast<uint32_t>(s_bytes[p + 1]) << 8;
                        if constexpr (sizeof(level_t) > 2) {
                          if (level_bits > 16 && p + 2 < load_len) {
                            rv |= static_cast<uint32_t>(s_bytes[p + 2]) << 16;
                            if (level_bits > 24 && p + 3 < load_len) {
                              rv |= static_cast<uint32_t>(s_bytes[p + 3]) << 24;
                            }
                          }
                        }
                      }
                    }
                    rmeta[s] = rv & run_desc_offset_mask;
                  } else {
                    rmeta[s] = pay_off & run_desc_offset_mask;
                  }
                }
                fend[s] = static_cast<uint64_t>(p) + pay_bytes;
                nxt = (fend[s] < static_cast<uint64_t>(win_len)) ? static_cast<uint16_t>(fend[s])
                                                                 : static_cast<uint16_t>(win_len);
              }
              sm.pd.jmp[0][pos]  = nxt;
              sm.pd.mark[0][pos] = 0u;
              sm.pd.mark[1][pos] = 0u;
            }
            group.sync();

            // Race-free pointer doubling: each round reads only `mark[cb]` at thread-owned indices
            // and writes newly reached chain nodes into `mark[nb]` at pairwise-distinct offsets.
            uint8_t h0  = (tid == 0) ? 1u : 0u;
            uint8_t h1  = 0u;
            int mark_cb = 0;
            for (int k = 0; k < max_rounds; ++k) {
              int const cb      = k & 1;
              int const nb      = cb ^ 1;
              uint16_t const jh = sm.pd.jmp[cb][0];
              uint16_t const j0 = sm.pd.jmp[cb][2 * tid];
              uint16_t const j1 = sm.pd.jmp[cb][2 * tid + 1];
              if (k > 0) {
                h0 |= sm.pd.mark[cb][2 * tid];
                h1 |= sm.pd.mark[cb][2 * tid + 1];
                sm.pd.mark[cb][2 * tid]     = 0u;
                sm.pd.mark[cb][2 * tid + 1] = 0u;
              }
              if (h0 != 0u && j0 < win_len) { sm.pd.mark[nb][j0] = 1u; }
              if (h1 != 0u && j1 < win_len) { sm.pd.mark[nb][j1] = 1u; }
              mark_cb = nb;
              if (jh >= win_len) {
                group.sync();
                break;
              }
              sm.pd.jmp[nb][2 * tid] =
                (j0 < win_len) ? sm.pd.jmp[cb][j0] : static_cast<uint16_t>(win_len);
              sm.pd.jmp[nb][2 * tid + 1] =
                (j1 < win_len) ? sm.pd.jmp[cb][j1] : static_cast<uint16_t>(win_len);
              group.sync();
            }

            // Fold the final frontier into registers BEFORE switching union to sm.run.
            h0 |= sm.pd.mark[mark_cb][2 * tid];
            h1 |= sm.pd.mark[mark_cb][2 * tid + 1];
            int const my_c      = static_cast<int>(h0) + static_cast<int>(h1);
            uint64_t const my_v = (h0 ? static_cast<uint64_t>(rlen[0]) : 0ULL) +
                                  (h1 ? static_cast<uint64_t>(rlen[1]) : 0ULL);

            int c_scan      = my_c;
            uint64_t v_scan = my_v;
#pragma unroll
            for (int d = 1; d < cudf::detail::warp_size; d <<= 1) {
              int const cx      = warp.shfl_up(c_scan, d);
              uint64_t const vx = warp.shfl_up(v_scan, d);
              if (lane >= d) {
                c_scan += cx;
                v_scan += vx;
              }
            }
            if (lane == cudf::detail::warp_size - 1) {
              s_warp_cnt[warp_id] = static_cast<uint32_t>(c_scan);
              s_warp_val[warp_id] = v_scan;
            }
            // Initialize non-union scalar outputs BEFORE group.sync() so tail-thread writes below
            // never race with tid==0, and sm.pd reads finish before union switches to sm.run.
            if (tid == 0) {
              s_chunk_runs         = 0;
              s_chunk_total        = 0;
              s_first_run_off      = prefix_runs ? poff : 0;
              s_cur[nxt_buf]       = end;
              s_pend_len[nxt_buf]  = 0;
              s_pend_off[nxt_buf]  = 0;
              s_pend_meta[nxt_buf] = 0u;
              s_wbase_off          = wbase_off;
              s_load_len           = load_len;
            }
            group.sync();

            // Disjoint sm.run writes: tid==0 writes off[0] (and off[1], meta[0] if prefix_runs==1);
            // active heads write off[prefix_runs + cr + 1] and meta[prefix_runs + cr] (cr >= 0).
            if (tid == 0) {
              sm.run.off[0] = static_cast<off_t>(0);
              if (prefix_runs) {
                sm.run.off[1]  = static_cast<off_t>(prefix_vals);
                sm.run.meta[0] = pmeta;
              }
            }

            int cw          = 0;
            uint64_t vw_off = 0ULL;
            int twc         = 0;
#pragma unroll
            for (int w = 0; w < num_warps_t; ++w) {
              if (w < warp_id) {
                cw += static_cast<int>(s_warp_cnt[w]);
                vw_off += s_warp_val[w];
              }
              twc += static_cast<int>(s_warp_cnt[w]);
            }
            int cr      = cw + c_scan - my_c;
            uint64_t vr = vw_off + v_scan - my_v;

            uint64_t const parse_cap = enable_run_cache
                                         ? cuda::std::min<uint64_t>(65535ULL, max_rem_vals)
                                         : static_cast<uint64_t>(room);

#pragma unroll
            for (int s = 0; s < 2; ++s) {
              uint8_t const hs = (s == 0) ? h0 : h1;
              if (hs != 0u) {
                uint32_t const rl = rlen[s];
                if (rl > 0u) {
                  uint64_t const rs = static_cast<uint64_t>(prefix_vals) + vr;
                  uint64_t const re = rs + static_cast<uint64_t>(rl);
                  if (rs < parse_cap) {
                    int const idx          = prefix_runs + cr;
                    uint64_t const clamp_e = cuda::std::min<uint64_t>(re, parse_cap);
                    sm.run.off[idx + 1]    = static_cast<off_t>(clamp_e);
                    sm.run.meta[idx]       = rmeta[s];
                    if (re >= parse_cap) {
                      s_chunk_runs   = idx + 1;
                      s_chunk_total  = static_cast<int>(clamp_e);
                      s_cur[nxt_buf] = cuda::std::min(wstart + fend[s], end);
                      if (re > parse_cap) {
                        s_pend_len[nxt_buf]  = static_cast<int>(re - parse_cap);
                        s_pend_off[nxt_buf]  = static_cast<int>(parse_cap - rs);
                        s_pend_meta[nxt_buf] = rmeta[s];
                      }
                    } else if (cr + 1 == twc) {
                      s_chunk_runs   = idx + 1;
                      s_chunk_total  = static_cast<int>(clamp_e);
                      s_cur[nxt_buf] = cuda::std::min(wstart + fend[s], end);
                    }
                  }
                  cr++;
                  vr += static_cast<uint64_t>(rl);
                } else {
                  uint64_t const rs = static_cast<uint64_t>(prefix_vals) + vr;
                  if (rs < parse_cap) {
                    int const idx       = prefix_runs + cr;
                    sm.run.off[idx + 1] = static_cast<off_t>(rs);
                    sm.run.meta[idx]    = rmeta[s];
                    if (cr + 1 == twc) {
                      s_chunk_runs   = idx + 1;
                      s_chunk_total  = static_cast<int>(rs);
                      s_cur[nxt_buf] = cuda::std::min(wstart + fend[s], end);
                    }
                  }
                  cr++;
                }
              }
            }
            group.sync();
          } else {
            if (tid == 0) {
              s_cur[nxt_buf]       = wstart;
              s_pend_len[nxt_buf]  = 0;
              s_pend_off[nxt_buf]  = 0;
              s_pend_meta[nxt_buf] = 0u;
              if (prefix_runs) {
                sm.run.off[0]   = static_cast<off_t>(0);
                sm.run.off[1]   = static_cast<off_t>(prefix_vals);
                sm.run.meta[0]  = pmeta;
                s_chunk_runs    = 1;
                s_chunk_total   = prefix_vals;
                s_first_run_off = poff;
                s_load_len      = 0;
              } else {
                s_chunk_runs  = 0;
                s_chunk_total = 0;
                s_load_len    = 0;
              }
            }
            group.sync();
          }
        }
      }

      int const nruns       = s_chunk_runs;
      int const chunk_total = s_chunk_total;
      int const first_off   = s_first_run_off;
      uint32_t const wb_off = s_wbase_off;
      int const llen        = s_load_len;
      int const slice_beg   = from_cache ? cache_pos : 0;
      int const avail       = chunk_total - slice_beg;
      if (avail <= 0) { break; }
      int const take     = min(room, avail);
      int const base_out = out_pos_total;

      // Phase 2: Warp-contiguous + lane-coalesced assignment (1 binary search per warp,
      // uniform-run fast path with zero warp divergence, 100% coalesced global/SMEM writes,
      // and L0 s_bytes SMEM hit for in-window literal bit-unpacking).
      auto decode_one = [&](int idx, int r_lo, int r_beg, uint32_t r_meta) -> level_t {
        if (r_meta & run_desc_literal_flag) {
          int const in_run = (idx - r_beg) + ((r_lo == 0) ? first_off : 0);
          uint64_t const bit_pos =
            (static_cast<uint32_t>(in_run) < (1u << 26))
              ? static_cast<uint64_t>(static_cast<uint32_t>(in_run) *
                                      static_cast<uint32_t>(level_bits))
              : (static_cast<uint64_t>(in_run) * static_cast<uint64_t>(level_bits));
          uint64_t const byte_off =
            static_cast<uint64_t>(r_meta & run_desc_offset_mask) + (bit_pos >> 3);
          uint32_t const bit_off = static_cast<uint32_t>(bit_pos & 7ULL);
          if (llen > 0 && byte_off >= static_cast<uint64_t>(wb_off) &&
              (byte_off - static_cast<uint64_t>(wb_off)) + 8ULL <= static_cast<uint64_t>(llen)) {
            uint32_t const rel = static_cast<uint32_t>(byte_off - static_cast<uint64_t>(wb_off));
            if (bit_off + static_cast<uint32_t>(level_bits) <= 32u) {
              return static_cast<level_t>((fast_unaligned_u32(s_bytes + rel) >> bit_off) &
                                          level_mask);
            }
            uint64_t const raw = static_cast<uint64_t>(fast_unaligned_u32(s_bytes + rel)) |
                                 (static_cast<uint64_t>(s_bytes[rel + 4u]) << 32);
            return static_cast<level_t>((raw >> bit_off) & level_mask);
          } else {
            uint8_t const* const byte_ptr = s_start + byte_off;
            auto const baddr              = reinterpret_cast<uintptr_t>(byte_ptr);
            auto const lo_addr            = baddr & ~uintptr_t{3};
            auto const hi_needed          = ((baddr & 3u) == 0u) ? (baddr + 4u) : (lo_addr + 8u);
            bool const need5              = (bit_off + static_cast<uint32_t>(level_bits) > 32u);
            if (lo_addr >= start_addr && hi_needed <= end_addr &&
                (!need5 || (baddr + 5u) <= end_addr)) {
              uint32_t const lo32 = fast_unaligned_u32(byte_ptr);
              if (!need5) { return static_cast<level_t>((lo32 >> bit_off) & level_mask); }
              uint64_t const raw =
                static_cast<uint64_t>(lo32) | (static_cast<uint64_t>(byte_ptr[4]) << 32);
              return static_cast<level_t>((raw >> bit_off) & level_mask);
            } else {
              uint64_t v   = 0ULL;
              int const nb = cuda::ceil_div(static_cast<int>(bit_off) + level_bits, 8);
              for (int b = 0; b < nb && byte_ptr + b < end; ++b) {
                v |= static_cast<uint64_t>(byte_ptr[b]) << (b * 8);
              }
              return static_cast<level_t>((v >> bit_off) & level_mask);
            }
          }
        } else {
          if (level_bits < 32) {
            return static_cast<level_t>(r_meta & level_mask);
          } else {
            uint8_t const* const p = s_start + (r_meta & run_desc_offset_mask);
            uint32_t v             = 0u;
            if (reinterpret_cast<uintptr_t>(p) + sizeof(uint32_t) <= end_addr) {
              v = cudf::io::unaligned_load<uint32_t>(p);
            } else {
              for (int b = 0; b < 4 && p + b < end; ++b) {
                v |= static_cast<uint32_t>(p[b]) << (b * 8);
              }
            }
            return static_cast<level_t>(v);
          }
        }
      };

      constexpr int warp_bits = cudf::detail::warp_size;
      int const n_warps_out   = cuda::ceil_div(take, warp_bits);
      int const w_chunks      = cuda::ceil_div(n_warps_out, num_warps_t);
      int const w_beg         = slice_beg + warp_id * w_chunks * warp_bits;
      int const w_end    = min(slice_beg + take, slice_beg + (warp_id + 1) * w_chunks * warp_bits);
      int const out_base = base_out - slice_beg;
      if (w_beg < w_end) {
        int lo = 0, hi = nruns;
        while (lo + 1 < hi) {
          int const mid = (lo + hi) >> 1;
          if (static_cast<int>(sm.run.off[mid]) <= w_beg) {
            lo = mid;
          } else {
            hi = mid;
          }
        }
        int run_beg   = static_cast<int>(sm.run.off[lo]);
        int run_end   = static_cast<int>(sm.run.off[lo + 1]);
        uint32_t meta = sm.run.meta[lo];

        for (int base = w_beg; base < w_end; base += warp_bits) {
          while (base >= run_end) {
            ++lo;
            run_beg = run_end;
            run_end = static_cast<int>(sm.run.off[lo + 1]);
            meta    = sm.run.meta[lo];
          }
          int const idx = base + lane;
          if (base + warp_bits <= run_end) {
            if (idx < w_end) {
              level_t const val = decode_one(idx, lo, run_beg, meta);
              if constexpr (max_output_values > 0 && max_output_values <= 32768) {
                output[rolling_index<max_output_values>(out_base + idx)] = val;
              } else {
                output[out_base + idx] = val;
              }
            }
          } else {
            int l_lo      = lo;
            int l_rb      = run_beg;
            int l_re      = run_end;
            uint32_t l_mt = meta;
            if (idx < w_end) {
              while (idx >= l_re) {
                ++l_lo;
                l_rb = l_re;
                l_re = static_cast<int>(sm.run.off[l_lo + 1]);
                l_mt = sm.run.meta[l_lo];
              }
              level_t const val = decode_one(idx, l_lo, l_rb, l_mt);
              if constexpr (max_output_values > 0 && max_output_values <= 32768) {
                output[rolling_index<max_output_values>(out_base + idx)] = val;
              } else {
                output[out_base + idx] = val;
              }
            }
            if (base + warp_bits < w_end) {
              lo = warp.shfl(l_lo, warp_bits - 1);
              if (lo < nruns) {
                run_beg = static_cast<int>(sm.run.off[lo]);
                run_end = static_cast<int>(sm.run.off[lo + 1]);
                meta    = sm.run.meta[lo];
              }
            }
          }
        }
      }
      out_pos_total += take;
      if (!from_cache) {
        cur_buf    = nxt_buf;
        cur_synced = true;
      }
      if constexpr (enable_run_cache) {
        int const next_slice = slice_beg + take;
        if (next_slice < chunk_total) {
          cache_pos   = next_slice;
          cache_total = chunk_total;
          break;
        }
        cache_pos   = -1;
        cache_total = 0;
      }
      if (out_pos_total < out_end) { group.sync(); }
    }

    if (cur_synced) {
      cur                = s_cur[cur_buf];
      pending_run_len    = s_pend_len[cur_buf];
      pending_run_offset = s_pend_off[cur_buf];
      pending_run_meta   = s_pend_meta[cur_buf];
    }
    cur_values = out_pos_total;
    return out_pos_total - (out_end - output_count);
  }

  __device__ inline int decode_next(int t, int count)
  {
    // Fast path: level_bits == 0 means every level is implicitly 0, so no
    // headers or payloads need parsing. This is a very common case: columns
    // with no nulls (especially non-nested ones) have all-zero definition
    // levels. Handled here so both decode_next_ring and decode_next_chunked
    // stay focused on the general RLE path.
    //
    // The write uses `cur_values + written + t` rather than `written + t` so it
    // targets the correct ring slots regardless of how many times decode_next
    // has already been called. No current caller enters this fast path with
    // cur_values > 0 -- the writer floors dict_rle_bits >= 1 in chunk_dict.cu,
    // and the REPETITION/DEFINITION decoders in decode_preprocess.cu are
    // single-call -- so all reachable end-to-end tests still pass with the
    // simpler `written + t` form. This invariant is preserved defensively so
    // any future caller that iterates decode_next with level_bits == 0 stays
    // correct without a silent off-by-one in the ring buffer.
    int const output_count = min(count, total_values - cur_values);
    if (level_bits == 0) {
      int written = 0;
      while (written < output_count) {
        int const batch_size = min(num_rle_stream_decode_threads, output_count - written);
        if (t < batch_size) {
          output[rolling_index<max_output_values>(cur_values + written + t)] = 0;
        }
        written += batch_size;
      }
      cur_values += output_count;
      return output_count;
    }
    if constexpr (use_chunked_expand) {
      return decode_next_chunked(cg::this_thread_block(), count);
    } else {
      return decode_next_ring(cg::this_thread_block(), count);
    }
  }

  __device__ inline int skip_runs(int target_count)
  {
    if constexpr (use_chunked_expand) {
      if constexpr (max_output_values > 0 && max_output_values <= 32768) {
        if (cache_pos >= 0 && cache_pos < cache_total) {
          int const rem = cache_total - cache_pos;
          if ((output_pos + rem) > target_count) {
            cache_pos += (target_count - output_pos);
            output_pos = target_count;
            return target_count;
          }
          output_pos += rem;
          cache_pos   = -1;
          cache_total = 0;
        }
      }
      if (pending_run_len > 0) {
        if ((output_pos + pending_run_len) > target_count) {
          int const skip_in_run = target_count - output_pos;
          pending_run_len -= skip_in_run;
          pending_run_offset += skip_in_run;
          output_pos = target_count;
          return target_count;
        }
        output_pos += pending_run_len;
        pending_run_len    = 0;
        pending_run_offset = 0;
        pending_run_meta   = 0u;
      }
      int const value_width = cuda::ceil_div(level_bits, 8);
      while (cur < end) {
        uint32_t const level_run = get_vlq32(cur, end);
        int run_len;
        uint32_t run_desc;
        if (level_run & 1u) {
          int const groups     = level_run >> 1;
          run_len              = groups * 8;
          run_desc             = static_cast<uint32_t>(cur - s_start) | run_desc_literal_flag;
          auto const pay_bytes = static_cast<size_t>(groups) * static_cast<size_t>(level_bits);
          cur = (static_cast<size_t>(end - cur) > pay_bytes) ? (cur + pay_bytes) : end;
        } else {
          run_len = level_run >> 1;
          // Pre-decode RLE value for level_bits < 32 to match decode_next_chunked descriptor
          // format.
          if (level_bits < 32) {
            uint32_t rv = (cur < end) ? cur[0] : 0u;
            if constexpr (sizeof(level_t) > 1) {
              if (level_bits > 8 && (cur + 1) < end) {
                rv |= static_cast<uint32_t>(cur[1]) << 8;
                if constexpr (sizeof(level_t) > 2) {
                  if (level_bits > 16 && (cur + 2) < end) {
                    rv |= static_cast<uint32_t>(cur[2]) << 16;
                    if (level_bits > 24 && (cur + 3) < end) {
                      rv |= static_cast<uint32_t>(cur[3]) << 24;
                    }
                  }
                }
              }
            }
            run_desc = rv & run_desc_offset_mask;
          } else {
            run_desc = static_cast<uint32_t>(cur - s_start) & run_desc_offset_mask;
          }
          auto const val_bytes = static_cast<size_t>(value_width);
          cur = (static_cast<size_t>(end - cur) > val_bytes) ? (cur + val_bytes) : end;
        }
        if ((output_pos + run_len) > target_count) {
          int const skip_in_run = target_count - output_pos;
          pending_run_len       = run_len - skip_in_run;
          pending_run_offset    = skip_in_run;
          pending_run_meta      = run_desc;
          output_pos            = target_count;
          return target_count;
        }
        output_pos += run_len;
      }
      return output_pos;
    } else {
      while (cur < end) {
        rle_run run;
        int run_bytes = get_rle_run_info(run);

        if ((output_pos + run.size) > target_count) {
          first_run_skip = target_count - output_pos;
          return target_count;
        }

        output_pos += run.size;
        cur += run_bytes;
      }
      return output_pos;
    }
  }

  __device__ inline int skip_decode(int t, int count)
  {
    int const output_count = min(count, total_values - cur_values);
    cur_values             = (level_bits == 0) ? output_count : skip_runs(output_count);
    return cur_values;
  }

  __device__ inline int decode_next(int t) { return decode_next(t, max_output_values); }
};

template <typename level_t,
          int decode_threads,
          int max_output_values,
          int smem_stage_size_bytes = 8 * 1024>
using rle_stream_chunked =
  rle_stream<level_t, decode_threads, max_output_values, true, smem_stage_size_bytes>;

}  // namespace cudf::io::parquet::detail
