all: kmeans_seq kmeans_omp kmeans_cuda

kmeans_seq: kmeans_seq.c
	gcc -O2 -o $@ $<

kmeans_omp: kmeans_omp.c
	gcc -O2 -fopenmp -o $@ $<

kmeans_cuda: kmeans_cuda.cu
	nvcc -O2 -fmad=false -arch=native -o $@ $<

clean:
	rm -f kmeans_seq kmeans_omp kmeans_cuda
