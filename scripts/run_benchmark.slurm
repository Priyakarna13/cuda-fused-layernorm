#!/bin/bash
#SBATCH --job-name=layernorm_cuda
#SBATCH --output=results/layernorm_%j.out
#SBATCH --error=results/layernorm_%j.err
#SBATCH --partition=gpu           
#SBATCH --gres=gpu:a100:1        
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1

#Environment 
module load cuda/12.9
module load gcc/12.5.0

echo ""
echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $SLURMD_NODENAME"
echo "GPU        : $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "CUDA       : $(nvcc --version | grep release)"
echo "Date       : $(date)"
echo ""
echo ""

cd $SLURM_SUBMIT_DIR

mkdir -p results

# Build
echo "[1/4] Building kernel..."
make clean && make
echo ""

# Baseline benchmark
echo "[2/4] Running benchmark sweep"
echo ""
echo " Small (BERT-base): batch=32, seq=128, hidden=768 "
./layernorm_benchmark 32 128 768 200

echo ""
echo " Medium (LLaMA-7B): batch=8, seq=512, hidden=4096 "
./layernorm_benchmark 8 512 4096 200

echo ""
echo " Large (LLaMA-65B): batch=4, seq=512, hidden=8192 "
./layernorm_benchmark 4 512 8192 200

# Nsight Compute profile 
echo ""
echo "[3/4] Running Nsight Compute (full metrics).."
ncu \
  --set full \
  --target-processes all \
  --export results/layernorm_ncu_report \
  --force-overwrite \
  ./layernorm_benchmark 32 512 4096 10

echo "Nsight Compute report saved to results/layernorm_ncu_report.ncu-rep"

#  Nsight Systems timeline 
echo ""
echo "[4/4] Running Nsight Systems (timeline)..."
nsys profile \
  --trace cuda,nvtx \
  --output results/layernorm_nsys \
  --force-overwrite \
  ./layernorm_benchmark 32 512 4096 50

echo ""
echo ""
echo "Done. Results in ./results/"

