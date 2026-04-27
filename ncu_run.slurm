#!/bin/bash
#SBATCH -J ncu_matmul
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:30:00
#SBATCH -A ASC23036
#SBATCH -o ncu_run.out
#SBATCH -e ncu_run.err

set -e
module load cuda
mkdir -p ncu_out

# Profile the naive kernel.
nvcc -O3 -arch=sm_80 matmul_sample.cu -o matmul
ncu --section SpeedOfLight ./matmul 4096 naive > ncu_out/naive.txt 2>&1

# Profile the tiled kernel at each tile size.
# We rewrite the TILE_WIDTH define and recompile between runs.
for tile in 8 16 32; do
    sed -i "s/^#define TILE_WIDTH .*/#define TILE_WIDTH $tile/" matmul_sample.cu
    nvcc -O3 -arch=sm_80 matmul_sample.cu -o matmul
    ncu --section SpeedOfLight ./matmul 4096 tiled > ncu_out/tiled_${tile}.txt 2>&1
done

# Restore the source file to TILE_WIDTH = 16 for cleanliness.
sed -i "s/^#define TILE_WIDTH .*/#define TILE_WIDTH 16/" matmul_sample.cu

echo "Done. Reports in ncu_out/"
