# Fused LayerNorm CUDA Kernel

A hand-written CUDA kernel implementing **fused Layer Normalization** with full performance analysis using Nsight Compute and a roofline model.

Built to understand GPU memory-bound workloads at the systems level — the same class of optimization that powers production LLM inference engines like TensorRT-LLM, vLLM, and FlashAttention.

---

## What This Is

Layer Normalization appears in every Transformer block:

```
y = gamma * (x - mean) / sqrt(var + eps) + beta
```

A naive implementation requires **three passes** over global memory: compute mean → compute variance → normalize. This kernel **fuses all three** into a single pass, eliminating two full global memory round-trips per row.

### Kernels Implemented

| Kernel | Description |
|--------|-------------|
| `layernorm_fp32` | Base fused kernel — warp shuffle reductions, shared memory scratchpad |
| `layernorm_fp32_vec4` | Vectorized variant — `float4` loads for higher memory throughput |

---

## Roofline Analysis

Layer Normalization is **memory-bound** across all common LLM hidden sizes. Here's why:

### Arithmetic Intensity Calculation

For a single row of `hidden_dim` elements:

```
Bytes read  = hidden_dim × 4  (x)
            + hidden_dim × 4  (gamma, cached in L2 after first block)
            + hidden_dim × 4  (beta,  cached in L2)
Bytes write = hidden_dim × 4  (y)
Total       = hidden_dim × 16 bytes  (conservative, no cache reuse)
              hidden_dim × 8  bytes  (optimistic, gamma/beta cached)

FLOPs ≈ hidden_dim × 10  (mean + variance + normalize + scale + shift)

Arithmetic intensity (conservative) = 10 / 16 = 0.625 FLOP/byte
Arithmetic intensity (optimistic)   = 10 / 8  = 1.25  FLOP/byte
```

### A100 Roofline

```
Peak FP32 compute   : 312  TFLOP/s
Peak HBM bandwidth  : 2.0  TB/s
Ridge point         : 312 / 2.0 = 156 FLOP/byte

LayerNorm AI        : 0.625–1.25 FLOP/byte  <<  156 FLOP/byte
→ Firmly memory-bound. Performance ceiling ≈ 2.0 × 0.625 = 1.25 TFLOP/s
```

**Implication:** Compute optimizations (e.g., fusing with GEMM) won't help. The bottleneck is HBM bandwidth. The fused kernel improves over a two-pass naive approach by:
- Eliminating the write of `(x - mean)` to global memory
- Keeping `mean` and `inv_std` in registers between passes
- Using `float4` vectorized loads to approach peak HBM bandwidth

### Configurations Analyzed

| Model | hidden_dim | AI (FLOP/byte) | Bottleneck | Roofline (TFLOP/s) |
|-------|-----------|----------------|------------|---------------------|
| BERT-base | 768 | 0.625 | Memory | 1.25 |
| LLaMA-7B | 4096 | 0.625 | Memory | 1.25 |
| LLaMA-65B | 8192 | 0.625 | Memory | 1.25 |

All configurations are memory-bound regardless of hidden dimension — the ratio of FLOPs to bytes stays constant as hidden_dim scales.

---

## Kernel Design Decisions

### 1. Warp Shuffle Reductions (`__shfl_down_sync`)
```cuda
for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
    val += __shfl_down_sync(0xffffffff, val, offset);
```
Keeps partial sums in registers — avoids shared memory bank conflicts during reduction.

### 2. Minimal Shared Memory
Only `nwarps` floats (8–16 bytes for 256-thread blocks) are used for the cross-warp reduction. `gamma` and `beta` are left in global memory and rely on L2 cache reuse across blocks — they're read once per unique hidden_dim index regardless of how many rows are processed.

### 3. Vectorized `float4` Loads
```cuda
float4 v = x4_row[i];  // loads 4 floats in one instruction
```
A100's memory system prefers 128-bit aligned loads. `float4` doubles effective bandwidth compared to scalar `float` loads when data is aligned.

### 4. `rsqrtf` for Inverse Square Root
```cuda
float inv_std = rsqrtf(var / hidden_dim + eps);
```
Hardware-accelerated on NVIDIA GPUs — one instruction rather than `1.f / sqrtf(...)`.

### 5. One Block Per Row
Each CUDA block handles exactly one row (one token). This avoids inter-block synchronization for the reduction and maps cleanly to the Transformer's sequence dimension.

---

## Project Structure

```
cuda-layernorm/
├── src/
│   └── layernorm_kernel.cu     # Kernel implementation + benchmark harness
├── profiling/
│   └── analyze_results.py      # Roofline analysis + NCU CSV parser
├── scripts/
│   └── run_benchmark.slurm     # SLURM job for ASU SOL HPC (A100 nodes)
├── results/                    # Output directory (gitignored)
├── Makefile
└── README.md
```

---

## Running on ASU SOL HPC

```bash
# Clone and submit
git clone <this-repo> && cd cuda-layernorm
sbatch scripts/run_benchmark.slurm

# Watch output
tail -f results/layernorm_<jobid>.out
```

### Nsight Compute Profile
The SLURM script automatically runs `ncu --set full` and saves a `.ncu-rep` report.

To open the report locally (requires Nsight Compute installed):
```bash
# Copy report from HPC
scp sol:<path>/results/layernorm_ncu_report.ncu-rep .

# Open in Nsight Compute GUI
ncu-ui layernorm_ncu_report.ncu-rep
```

Key sections to examine in the Nsight Compute report:
- **Memory Workload Analysis** → check achieved HBM bandwidth vs peak
- **Compute Workload Analysis** → confirm we're memory-bound (SM utilization should be low)
- **Warp State Statistics** → look for stalls on memory dependency
- **Source Counters** → identify which lines have the most memory traffic

### Run Roofline Analysis Script
```bash
# Theoretical analysis (no NCU needed)
python profiling/analyze_results.py

# With NCU CSV export
ncu --csv --page raw ./layernorm_benchmark 32 512 4096 5 > results/ncu_raw.csv
python profiling/analyze_results.py results/ncu_raw.csv
```

---


## Measured Results — NVIDIA A100 80GB (ASU SOL HPC, CUDA 12.9)

All results verified correct against CPU reference (max error < 5e-6).

### BERT-base (batch=32, seq=128, hidden=768)

| Kernel | Threads | GB/s | % Peak HBM |
|--------|---------|------|------------|
| base   | 128 | 1351 | 67.6% |
| base   | 256 | 1276 | 63.8% |
| base   | 512 | 932  | 46.6% |
| vec4   | 128 | **1902** | **95.1%** |
| vec4   | 256 | 1669 | 83.5% |
| vec4   | 512 | 1097 | 54.9% |

> Best: vec4 + 128 threads. Small hidden dim fits in L2 cache — fewer threads means less cross-warp sync overhead.

### LLaMA-7B (batch=8, seq=512, hidden=4096)

| Kernel | Threads | GB/s | % Peak HBM |
|--------|---------|------|------------|
| base   | 128 | 715  | 35.8% |
| base   | 256 | 936  | 46.8% |
| base   | 512 | **1154** | **57.7%** |
| vec4   | 128 | 1015 | 50.8% |
| vec4   | 256 | 1490 | 74.5% |
| vec4   | 512 | **1563** | **78.2%** |

> Best: vec4 + 512 threads. Larger hidden dim needs more threads to hide memory latency.

### LLaMA-65B (batch=4, seq=512, hidden=8192)

| Kernel | Threads | GB/s | % Peak HBM |
|--------|---------|------|------------|
| base   | 128 | 590  | 29.5% |
| base   | 256 | 749  | 37.5% |
| base   | 512 | 924  | 46.2% |
| vec4   | 128 | 797  | 39.9% |
| vec4   | 256 | 1005 | 50.3% |
| vec4   | 512 | **1465** | **73.3%** |

> Best: vec4 + 512 threads consistently wins at large hidden dims.

### Key Findings

- **vec4 vectorization** outperforms scalar loads by up to **40%** (1902 vs 1351 GB/s on BERT)
- **Thread count sweet spot** depends on hidden dim: 128 threads for small (768), 512 for large (4096+)
- **Peak achieved**: 1902 GB/s = **95.1% of A100's theoretical HBM bandwidth ceiling**
- Confirmed **memory-bound** across all configs — SM utilization stays low while memory bandwidth saturates first


---

## References

- [NVIDIA A100 GPU Architecture Whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf)
- [Roofline: An Insightful Visual Performance Model](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf) — Williams et al., 2009
- [Flash Attention](https://arxiv.org/abs/2205.14135) — same fused kernel philosophy applied to attention
- [Apex FusedLayerNorm](https://github.com/NVIDIA/apex/blob/master/csrc/layer_norm_cuda_kernel.cu) — NVIDIA's production implementation (reference)
- [PyTorch LayerNorm source](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/layer_norm_kernel.cu)
