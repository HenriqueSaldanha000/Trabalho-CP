#!/bin/sh
BASE=data/USCensus1990.data.txt
K=13
MAX_ITER=300

gcc -O2 -o kmeans_seq kmeans_seq.c
gcc -O2 -fopenmp -o kmeans_omp kmeans_omp.c
nvcc -O2 -fmad=false -arch=native -o kmeans_cuda kmeans_cuda.cu

tempo() { "$@" $BASE $K $MAX_ITER | grep 'K-means' | cut -d' ' -f4-; }

echo "Sequencial: $(tempo ./kmeans_seq)"
for t in 1 2 4 8 16 32; do
    echo "OpenMP $t threads: $(OMP_NUM_THREADS=$t tempo ./kmeans_omp)"
done
echo "CUDA: $(tempo ./kmeans_cuda)"
