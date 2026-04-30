NVCC      := nvcc
# A100 is sm_80. If running on V100 use sm_70, H100 use sm_90
ARCH      := -gencode arch=compute_80,code=sm_80
CFLAGS    := -O3 -std=c++17 -lineinfo $(ARCH)
# --lineinfo keeps source line info for Nsight Compute correlation
NVCCFLAGS := $(CFLAGS) -Xcompiler -Wall -diag-suppress 177

TARGET    := layernorm_benchmark
SRC       := src/layernorm_kernel.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $<

# Profile with Nsight Compute (generates .ncu-rep report)
profile:
	ncu \
	  --set full \
	  --target-processes all \
	  --export results/layernorm_ncu_report \
	  ./$(TARGET) 32 512 4096 10

# Quick kernel summary (faster than full profile)
profile-summary:
	ncu \
	  --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum,\
gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,\
sm__sass_thread_inst_executed_op_fadd_pred_on.sum,\
sm__sass_thread_inst_executed_op_fmul_pred_on.sum,\
sm__sass_thread_inst_executed_op_ffma_pred_on.sum \
	  --export results/layernorm_ncu_summary \
	  ./$(TARGET) 32 512 4096 5

# Nsight Systems (timeline view — good for seeing kernel launch overhead)
profile-sys:
	nsys profile \
	  --trace cuda,nvtx \
	  --output results/layernorm_nsys \
	  ./$(TARGET) 32 512 4096 20

clean:
	rm -f $(TARGET) results/*.ncu-rep results/*.nsys-rep results/*.sqlite

.PHONY: all profile profile-summary profile-sys clean
