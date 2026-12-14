#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace runtime::prefill {

// 88-byte contiguous AoS block for 64 BF16 weights: single hardware memory stream per row.
struct Block3Bit {
  uint8_t sm[64];
  uint64_t b0, b1, b2;
};
static_assert(sizeof(Block3Bit) == 88);

// 64-byte header at offset 0 of every Bf16Packed3 blob.
// Matches src/kernels/prefill/pf_unpack_bf16_3bit.cl byte-for-byte.
struct alignas(64) Bf16Packed3Header {
  uint8_t lut[8];        // top 7 8-bit exponents; lut[7] = 0
  uint32_t N;
  uint32_t K;
  uint32_t exc_count;
  uint32_t reserved;
  uint64_t off_row_exc;  // 64
  uint64_t off_blocks;   // 64B aligned: N * (K / 64) Block3Bit entries
  uint64_t off_exc;      // 64B aligned
  uint64_t pad64;
  uint64_t total_bytes;  // 64B aligned, includes +64B tail after exc
};
static_assert(sizeof(Bf16Packed3Header) == 64);

// Persistent low-latency CPU worker pool for parallel compression, AVX-512 GEMM, and O_DIRECT I/O.
class CpuPool {
 public:
  explicit CpuPool(unsigned threads = 0, bool spin = true);
  ~CpuPool();
  CpuPool(const CpuPool&) = delete;
  CpuPool& operator=(const CpuPool&) = delete;

  unsigned threads() const { return nthreads_; }
  // Run fn(tid, nthreads) across all threads (including the calling thread as tid 0).
  void run(const std::function<void(unsigned, unsigned)>& fn);

 private:
  unsigned nthreads_ = 1;
  bool spin_ = true;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_;
  const std::function<void(unsigned, unsigned)>* task_ = nullptr;
  std::atomic<uint64_t> gen_{0};
  std::atomic<unsigned> done_{0};
  std::atomic<unsigned> sleeping_{0};
  std::atomic<bool> stop_{false};
};

// 80-byte contiguous AoS block for 64 BF16 weights in variable-width 3-PDEP prefix encoding (~67.0% of BF16).
struct Block2Bit {
  uint8_t sm[64];
  uint64_t b0, b1;
};
static_assert(sizeof(Block2Bit) == 80);

struct RowMetaPdep {
  uint32_t bit_off;  // byte offset into bits section for row r
  uint32_t exc_off;  // byte offset into exc section for row r
};
static_assert(sizeof(RowMetaPdep) == 8);

// 64-byte header at offset 0 of every Bf16PackedPdep blob.
// Matches pf_unpack_bf16_pdep / pf_gemv_bf16_pdep_m1 in pf_unpack_bf16_3bit.cl byte-for-byte.
struct alignas(64) Bf16PackedPdepHeader {
  uint8_t lut16[16];     // 16-entry exponent LUT indexed by 4-bit code in [0, 15]
  uint32_t N;
  uint32_t K;
  uint32_t exc_count;
  uint32_t magic;        // 0x50444550 ("PDEP")
  uint64_t off_blocks;   // 64B aligned: N * (K / 64) Block2Bit entries
  uint64_t off_bits;     // 64B aligned: packed variable bitplanes (b2, b3, b4) + 16B tail
  uint64_t off_exc;      // 64B aligned: exact 8-bit escape exponents + 64B tail
  uint64_t total_bytes;  // 64B aligned
};
static_assert(sizeof(Bf16PackedPdepHeader) == 64);

// Runtime check: true when the host CPU supports AVX-512 BF16 + VBMI2 + BMI2 (Zen 4+, Sapphire Rapids+).
bool cpu_has_avx512_bf16();

// Losslessly compress a row-major [N][K] BF16 matrix (K % 64 == 0) into a flat Bf16Packed3 blob.
size_t pack_bf16_3bit(CpuPool& pool, const uint16_t* src, uint32_t N, uint32_t K, std::vector<uint8_t>& out);

// Losslessly decompress a Bf16Packed3 blob back into row-major [N][K] BF16 (host reference/tests).
void unpack_bf16_3bit_cpu(const uint8_t* blob, uint16_t* dst);

// Losslessly compress a row-major [N][K] BF16 matrix (K % 64 == 0) into a tighter ~67% Bf16PackedPdep blob.
size_t pack_bf16_pdep(CpuPool& pool, const uint16_t* src, uint32_t N, uint32_t K, std::vector<uint8_t>& out);

// Losslessly decompress a Bf16PackedPdep blob back into row-major [N][K] BF16 (host reference/tests).
void unpack_bf16_pdep_cpu(const uint8_t* blob, uint16_t* dst);

// Fused lossless decompress + BF16xBF16->FP32 GEMM directly on a host-resident Bf16Packed3 blob.
void gemm_packed3_cpu(CpuPool& pool, const uint8_t* blob, const uint16_t* X, uint32_t M,
                      float* out, uint32_t ldc);

struct Packed3Slice {
  const uint8_t* blob;
  uint32_t col_off;
};

// Batched variant for multi-part fused linears (e.g. q/k/v/z, gate/up) sharing the same X:
// permutes X once and executes all slices inside a single thread-pool barrier.
void gemm_packed3_batch_cpu(CpuPool& pool, const Packed3Slice* slices, size_t count,
                            const uint16_t* X, uint32_t M, float* out, uint32_t ldc);

// Fused lossless decompress + BF16xBF16->FP32 GEMM directly on a host-resident Bf16PackedPdep blob.
void gemm_pdep_cpu(CpuPool& pool, const uint8_t* blob, const uint16_t* X, uint32_t M,
                   float* out, uint32_t ldc);

// Batched variant for multi-part Bf16PackedPdep slices sharing the same X.
void gemm_pdep_batch_cpu(CpuPool& pool, const Packed3Slice* slices, size_t count,
                         const uint16_t* X, uint32_t M, float* out, uint32_t ldc);

// Uncompressed BF16xBF16->FP32 GEMM directly on a host-resident [N][K] BF16 matrix (e.g. NVMe staging).
void gemm_raw_bf16_cpu(CpuPool& pool, const uint16_t* W, uint32_t N, uint32_t K,
                       const uint16_t* X, uint32_t M, float* out, uint32_t ldc);

}  // namespace runtime::prefill
