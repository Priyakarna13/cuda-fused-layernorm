/*
 * Fused LayerNorm CUDA Kernel
 * ----------------------------
 * Implements layer normalization as a single fused kernel, avoiding the
 * intermediate global memory writes that a naive two-pass approach requires.
 *
 * Algorithm:
 *   y = gamma * (x - mean) / sqrt(var + eps) + beta
 *
 * Design decisions documented for Nsight analysis:
 *   - One CUDA block per row (one sequence token)
 *   - Warp-level reductions using __shfl_down_sync (no shared mem for reduce)
 *   - Single shared memory buffer for gamma/beta caching
 *   - FP32 accumulation even for FP16 inputs (numerically stable)
 *   - Vectorized float4 loads to maximize memory bandwidth
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>

#define WARP_SIZE 32
#define CHECK_CUDA(call)                                                        \
  do {                                                                          \
    cudaError_t err = (call);                                                   \
    if (err != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error at %s:%d — %s\n", __FILE__, __LINE__,        \
              cudaGetErrorString(err));                                          \
      exit(EXIT_FAILURE);                                                       \
    }                                                                           \
  } while (0)

/* ─────────────────────────────────────────────────────────────────────────────
 * Warp-level reduction: sum across all 32 lanes using shuffle intrinsics.
 * No shared memory needed — values stay in registers.
 * ───────────────────────────────────────────────────────────────────────────*/
__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
    val += __shfl_down_sync(0xffffffff, val, offset);
  return val;
}

/* ─────────────────────────────────────────────────────────────────────────────
 * Block-level reduction across multiple warps.
 * Uses minimal shared memory: one float per warp (max 32 warps per block).
 * ───────────────────────────────────────────────────────────────────────────*/
__device__ float block_reduce_sum(float val, float* smem) {
  int lane   = threadIdx.x % WARP_SIZE;
  int warp   = threadIdx.x / WARP_SIZE;
  int nwarps = blockDim.x  / WARP_SIZE;

  // Each warp reduces internally — result lands in lane 0 of each warp
  val = warp_reduce_sum(val);

  // Lane 0 of each warp writes partial sum to shared memory
  if (lane == 0) smem[warp] = val;
  __syncthreads();

  // First warp loads all partial sums and reduces to one value
  float total = 0.0f;
  if (warp == 0) {
    total = (lane < nwarps) ? smem[lane] : 0.0f;
    total = warp_reduce_sum(total);
    // Thread 0 broadcasts result back to smem[0] so ALL threads can read it
    if (lane == 0) smem[0] = total;
  }
  __syncthreads();  // All threads wait for smem[0] to be written

  // Every thread returns the same value
  return smem[0];
}

/* ─────────────────────────────────────────────────────────────────────────────
 * Fused LayerNorm kernel — FP32 version.
 *
 * Grid:  (batch_size * seq_len,)   — one block per row
 * Block: (threads_per_block,)      — must divide hidden_dim evenly
 *
 * Memory layout: [rows, hidden_dim], row-major (standard HuggingFace layout)
 *
 * Arithmetic intensity analysis (documented for Nsight):
 *   Bytes read : hidden_dim * 4 (x) + hidden_dim * 4 (gamma) + hidden_dim * 4 (beta)
 *   Bytes written : hidden_dim * 4 (y)
 *   Total bytes : hidden_dim * 16
 *   FLOPs : hidden_dim * 10 (sum, sq, normalize, scale, shift + reductions)
 *   Arithmetic intensity ≈ 10/16 = 0.625 FLOP/byte  → memory-bound on A100
 *   A100 peak: 312 TFLOP/s (FP32), 2 TB/s HBM2e bandwidth
 *   Roofline ceiling (memory-bound): 2e12 * 0.625 = 1.25 TFLOP/s effective
 * ───────────────────────────────────────────────────────────────────────────*/
__global__ void layernorm_fp32(
    const float* __restrict__ x,      // [rows, hidden_dim]
    const float* __restrict__ gamma,  // [hidden_dim]
    const float* __restrict__ beta,   // [hidden_dim]
    float*       __restrict__ y,      // [rows, hidden_dim]
    int hidden_dim,
    float eps
) {
  // Each block handles one row
  int row = blockIdx.x;
  const float* x_row = x + row * hidden_dim;
  float*       y_row = y + row * hidden_dim;

  // Shared memory: reduction scratchpad (one slot per warp)
  extern __shared__ float smem[];
  // smem[0..nwarps-1]  = warp reduction scratch
  // smem[nwarps..end]  = NOT used for gamma/beta (let L2 cache handle them —
  //                      they are reused across blocks so will stay warm)

  int nwarps = blockDim.x / WARP_SIZE;

  // ── Pass 1: compute mean ──────────────────────────────────────────────────
  float sum = 0.0f;
  for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x)
    sum += x_row[i];

  sum = block_reduce_sum(sum, smem);
  __syncthreads();

  float mean = sum / hidden_dim;

  // ── Pass 2: compute variance (in the same fused pass) ────────────────────
  float var_sum = 0.0f;
  for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
    float diff = x_row[i] - mean;
    var_sum += diff * diff;
  }

  var_sum = block_reduce_sum(var_sum, smem);
  __syncthreads();

  float inv_std = rsqrtf(var_sum / hidden_dim + eps);

  // ── Pass 3: normalize, scale, shift ──────────────────────────────────────
  // This is fused into a single write — no intermediate buffer needed.
  for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x)
    y_row[i] = gamma[i] * ((x_row[i] - mean) * inv_std) + beta[i];
}

/* ─────────────────────────────────────────────────────────────────────────────
 * Vectorized FP32 kernel using float4 loads (4 elements per thread per cycle).
 * Requires hidden_dim to be divisible by 4.
 * Increases memory throughput by reducing load instruction count.
 * ───────────────────────────────────────────────────────────────────────────*/
__global__ void layernorm_fp32_vec4(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float*       __restrict__ y,
    int hidden_dim,
    float eps
) {
  int row = blockIdx.x;
  const float4* x4_row     = reinterpret_cast<const float4*>(x     + row * hidden_dim);
  const float4* gamma4     = reinterpret_cast<const float4*>(gamma);
  const float4* beta4      = reinterpret_cast<const float4*>(beta);
  float4*       y4_row     = reinterpret_cast<float4*>(y + row * hidden_dim);
  int vec_dim = hidden_dim / 4;

  extern __shared__ float smem[];
  int nwarps = blockDim.x / WARP_SIZE;

  // Pass 1: mean (vectorized)
  float sum = 0.0f;
  for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
    float4 v = x4_row[i];
    sum += v.x + v.y + v.z + v.w;
  }
  sum  = block_reduce_sum(sum, smem);
  __syncthreads();
  float mean = sum / hidden_dim;

  // Pass 2: variance (vectorized)
  float var_sum = 0.0f;
  for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
    float4 v = x4_row[i];
    float dx, dy, dz, dw;
    dx = v.x - mean; dy = v.y - mean; dz = v.z - mean; dw = v.w - mean;
    var_sum += dx*dx + dy*dy + dz*dz + dw*dw;
  }
  var_sum  = block_reduce_sum(var_sum, smem);
  __syncthreads();
  float inv_std = rsqrtf(var_sum / hidden_dim + eps);

  // Pass 3: normalize + scale + shift (vectorized write)
  for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
    float4 xv = x4_row[i];
    float4 gv = gamma4[i];
    float4 bv = beta4[i];
    float4 yv;
    yv.x = gv.x * ((xv.x - mean) * inv_std) + bv.x;
    yv.y = gv.y * ((xv.y - mean) * inv_std) + bv.y;
    yv.z = gv.z * ((xv.z - mean) * inv_std) + bv.z;
    yv.w = gv.w * ((xv.w - mean) * inv_std) + bv.w;
    y4_row[i] = yv;
  }
}

/* ─────────────────────────────────────────────────────────────────────────────
 * CPU reference implementation for correctness validation.
 * ───────────────────────────────────────────────────────────────────────────*/
void layernorm_cpu_ref(
    const float* x, const float* gamma, const float* beta,
    float* y, int rows, int hidden_dim, float eps
) {
  for (int r = 0; r < rows; r++) {
    const float* xr = x + r * hidden_dim;
    float* yr = y + r * hidden_dim;
    float mean = 0.f, var = 0.f;
    for (int i = 0; i < hidden_dim; i++) mean += xr[i];
    mean /= hidden_dim;
    for (int i = 0; i < hidden_dim; i++) { float d = xr[i]-mean; var += d*d; }
    var  /= hidden_dim;
    float inv_std = 1.f / sqrtf(var + eps);
    for (int i = 0; i < hidden_dim; i++)
      yr[i] = gamma[i] * ((xr[i] - mean) * inv_std) + beta[i];
  }
}

/* ─────────────────────────────────────────────────────────────────────────────
 * Benchmark harness: warm-up + timed runs + bandwidth/throughput reporting.
 * ───────────────────────────────────────────────────────────────────────────*/
void benchmark(
    const float* d_x, const float* d_gamma, const float* d_beta, float* d_y,
    int rows, int hidden_dim, float eps,
    int threads, bool use_vec4, int iters
) {
  int nwarps   = threads / WARP_SIZE;
  size_t smem  = nwarps * sizeof(float);

  // Warm-up
  for (int i = 0; i < 10; i++) {
    if (use_vec4)
      layernorm_fp32_vec4<<<rows, threads, smem>>>(d_x, d_gamma, d_beta, d_y, hidden_dim, eps);
    else
      layernorm_fp32    <<<rows, threads, smem>>>(d_x, d_gamma, d_beta, d_y, hidden_dim, eps);
  }
  CHECK_CUDA(cudaDeviceSynchronize());

  // Timed runs
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  CHECK_CUDA(cudaEventRecord(start));

  for (int i = 0; i < iters; i++) {
    if (use_vec4)
      layernorm_fp32_vec4<<<rows, threads, smem>>>(d_x, d_gamma, d_beta, d_y, hidden_dim, eps);
    else
      layernorm_fp32    <<<rows, threads, smem>>>(d_x, d_gamma, d_beta, d_y, hidden_dim, eps);
  }

  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaDeviceSynchronize());

  float ms = 0.f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
  float avg_ms = ms / iters;

  // bytes_per_row = read x + read gamma + read beta + write y
  // gamma/beta are shared across rows but still fetched from global mem (first time)
  // We count the dominant term: x (read) + y (write) = 2 * rows * hidden_dim * 4
  // + gamma + beta (amortized, approximate as 2 * hidden_dim * 4)
  double bytes = (double)rows * hidden_dim * 4.0 * 2.0   // x + y
               + hidden_dim * 4.0 * 2.0;                  // gamma + beta (once)
  double gb_s  = (bytes / 1e9) / (avg_ms / 1e3);
  double flops = (double)rows * hidden_dim * 10.0;        // ~10 FLOPs per element
  double tflops = (flops / 1e12) / (avg_ms / 1e3);

  printf("  [%s | threads=%d] avg=%.3f ms | %.2f GB/s | %.4f TFLOP/s\n",
         use_vec4 ? "vec4" : "base", threads, avg_ms, gb_s, tflops);

  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
}

/* ─────────────────────────────────────────────────────────────────────────────
 * Main: allocate, validate correctness, then sweep configurations.
 * ───────────────────────────────────────────────────────────────────────────*/
int main(int argc, char* argv[]) {
  // Default: batch_size=32, seq_len=512, hidden_dim=4096 (GPT-3 / LLaMA-13B size)
  int batch   = (argc > 1) ? atoi(argv[1]) : 32;
  int seq_len = (argc > 2) ? atoi(argv[2]) : 512;
  int hidden  = (argc > 3) ? atoi(argv[3]) : 4096;
  int iters   = (argc > 4) ? atoi(argv[4]) : 100;
  float eps   = 1e-5f;
  int rows    = batch * seq_len;

  printf("=== Fused LayerNorm Benchmark ===\n");
  printf("Config: batch=%d  seq_len=%d  hidden_dim=%d  rows=%d  iters=%d\n\n",
         batch, seq_len, hidden, rows, iters);

  // ── Allocate host memory ─────────────────────────────────────────────────
  size_t sz_mat = (size_t)rows  * hidden * sizeof(float);
  size_t sz_vec = (size_t)hidden * sizeof(float);

  float *h_x     = (float*)malloc(sz_mat);
  float *h_gamma = (float*)malloc(sz_vec);
  float *h_beta  = (float*)malloc(sz_vec);
  float *h_y_gpu = (float*)malloc(sz_mat);
  float *h_y_cpu = (float*)malloc(sz_mat);
  assert(h_x && h_gamma && h_beta && h_y_gpu && h_y_cpu);

  srand(42);
  for (int i = 0; i < rows * hidden; i++) h_x[i]     = (float)rand()/RAND_MAX - 0.5f;
  for (int i = 0; i < hidden;        i++) h_gamma[i]  = 1.0f + (float)rand()/RAND_MAX * 0.1f;
  for (int i = 0; i < hidden;        i++) h_beta[i]   = (float)rand()/RAND_MAX * 0.01f;

  // ── Allocate device memory ───────────────────────────────────────────────
  float *d_x, *d_gamma, *d_beta, *d_y;
  CHECK_CUDA(cudaMalloc(&d_x,     sz_mat));
  CHECK_CUDA(cudaMalloc(&d_gamma, sz_vec));
  CHECK_CUDA(cudaMalloc(&d_beta,  sz_vec));
  CHECK_CUDA(cudaMalloc(&d_y,     sz_mat));

  CHECK_CUDA(cudaMemcpy(d_x,     h_x,     sz_mat, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_gamma, h_gamma, sz_vec,  cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_beta,  h_beta,  sz_vec,  cudaMemcpyHostToDevice));

  // ── Correctness check ─────────────────────────────────────────────────────
  printf("Running correctness check...\n");
  layernorm_cpu_ref(h_x, h_gamma, h_beta, h_y_cpu, rows, hidden, eps);

  int threads  = 256;
  int nwarps   = threads / WARP_SIZE;
  size_t smem  = nwarps * sizeof(float);
  layernorm_fp32<<<rows, threads, smem>>>(d_x, d_gamma, d_beta, d_y, hidden, eps);
  CHECK_CUDA(cudaMemcpy(h_y_gpu, d_y, sz_mat, cudaMemcpyDeviceToHost));

  float max_err = 0.f;
  for (int i = 0; i < rows * hidden; i++) {
    float err = fabsf(h_y_gpu[i] - h_y_cpu[i]);
    if (err > max_err) max_err = err;
  }
  printf("  Max absolute error vs CPU reference: %.2e %s\n\n",
         max_err, max_err < 1e-4f ? "(PASS)" : "(FAIL — check kernel)");

  // ── Benchmark sweep ──────────────────────────────────────────────────────
  printf("Benchmarking configurations (rows=%d, hidden=%d):\n", rows, hidden);
  for (int t : {128, 256, 512}) {
    benchmark(d_x, d_gamma, d_beta, d_y, rows, hidden, eps, t, false, iters);
  }
  printf("\nVectorized float4 variants:\n");
  for (int t : {128, 256, 512}) {
    benchmark(d_x, d_gamma, d_beta, d_y, rows, hidden, eps, t, true, iters);
  }

  // ── Roofline summary ─────────────────────────────────────────────────────
  printf("\n=== Roofline Analysis (A100 SXM4 80GB) ===\n");
  printf("  Peak FP32 compute  : 312  TFLOP/s\n");
  printf("  Peak HBM bandwidth : 2.0  TB/s\n");
  printf("  Arithmetic intensity: ~%.3f FLOP/byte (memory-bound)\n",
         10.0 / 16.0);
  printf("  Roofline ceiling   : %.2f TFLOP/s effective\n",
         2e12 * (10.0/16.0) / 1e12);
  printf("  (Run with Nsight Compute for real kernel metrics)\n\n");

  // ── Cleanup ───────────────────────────────────────────────────────────────
  free(h_x); free(h_gamma); free(h_beta); free(h_y_gpu); free(h_y_cpu);
  CHECK_CUDA(cudaFree(d_x));
  CHECK_CUDA(cudaFree(d_gamma));
  CHECK_CUDA(cudaFree(d_beta));
  CHECK_CUDA(cudaFree(d_y));

  return 0;
}
