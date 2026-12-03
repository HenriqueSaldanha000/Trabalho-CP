/*
 * K-means - Versão CUDA
 *
 * Dupla:
 *   - Henrique Saldanha Mendes Veloso
 *   - João Vitor Ferreira Pena
 *
 * Tempo de execução (K = 13, MAX_ITER = 300):
 *   Sequencial: 22.617 s
 *
 *   OpenMP :
 *   1 thread: 22.208 s
 *   2 threads: 11.433 s
 *   4 threads: 6.448 s
 *   8 threads: 4.880 s
 *   16 threads: 3.637 s
 *   32 threads: 3.214 s
 *
 *   CUDA: 0.747 s
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <time.h>

#define D 68
#define THREADS 256
#define BLOCOS 1024

static double agora(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static float *ler_base(const char *arquivo, int n_max, int *n_lidos)
{
    FILE *f = fopen(arquivo, "r");
    if (!f)
    {
        perror(arquivo);
        exit(1);
    }

    char linha[2048];
    if (!fgets(linha, sizeof linha, f))
    {
        fprintf(stderr, "Arquivo vazio\n");
        exit(1);
    }

    int cap = 1 << 20;
    int n = 0;
    float *pontos = (float *)malloc((size_t)cap * D * sizeof(float));

    while ((n_max <= 0 || n < n_max) && fgets(linha, sizeof linha, f))
    {
        if (n == cap)
        {
            cap *= 2;
            pontos = (float *)realloc(pontos, (size_t)cap * D * sizeof(float));
        }
        char *s = linha;
        strtol(s, &s, 10);
        for (int d = 0; d < D; d++)
        {
            s++;
            pontos[(size_t)n * D + d] = (float)strtol(s, &s, 10);
        }
        n++;
    }

    fclose(f);
    if (!pontos)
    {
        fprintf(stderr, "Sem memória\n");
        exit(1);
    }
    *n_lidos = n;
    return pontos;
}

__global__ void atribuir(const float *pontos, int n, int k, const float *centroides,
                         int *rotulo, double *soma, int *cont, int *mudancas)
{
    extern __shared__ double s_soma[];
    int *s_cont = (int *)(s_soma + k * D);

    for (int j = threadIdx.x; j < k * D; j += blockDim.x)
        s_soma[j] = 0.0;
    for (int c = threadIdx.x; c < k; c += blockDim.x)
        s_cont[c] = 0;
    __syncthreads();

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    {
        const float *p = &pontos[(size_t)i * D];
        int melhor = 0;
        float melhor_dist = FLT_MAX;

        for (int c = 0; c < k; c++)
        {
            const float *cc = &centroides[c * D];
            float dist = 0.0f;
            for (int d = 0; d < D; d++)
            {
                float diff = p[d] - cc[d];
                dist += diff * diff;
            }
            if (dist < melhor_dist)
            {
                melhor_dist = dist;
                melhor = c;
            }
        }

        if (rotulo[i] != melhor)
        {
            rotulo[i] = melhor;
            atomicAdd(mudancas, 1);
        }

        atomicAdd(&s_cont[melhor], 1);
        for (int d = 0; d < D; d++)
            atomicAdd(&s_soma[melhor * D + d], (double)p[d]);
    }
    __syncthreads();

    for (int j = threadIdx.x; j < k * D; j += blockDim.x)
        atomicAdd(&soma[j], s_soma[j]);
    for (int c = threadIdx.x; c < k; c += blockDim.x)
        atomicAdd(&cont[c], s_cont[c]);
}

static int kmeans(const float *pontos, int n, int k, int max_iter,
                  float *centroides, int *rotulo)
{
    double *soma = (double *)malloc((size_t)k * D * sizeof(double));
    int *cont = (int *)malloc((size_t)k * sizeof(int));

    for (int c = 0; c < k; c++)
        memcpy(&centroides[c * D], &pontos[(size_t)c * (n / k) * D], D * sizeof(float));

    float *d_pontos, *d_centroides;
    double *d_soma;
    int *d_cont, *d_rotulo, *d_mudancas;
    cudaMalloc(&d_pontos, (size_t)n * D * sizeof(float));
    cudaMalloc(&d_centroides, (size_t)k * D * sizeof(float));
    cudaMalloc(&d_soma, (size_t)k * D * sizeof(double));
    cudaMalloc(&d_cont, (size_t)k * sizeof(int));
    cudaMalloc(&d_rotulo, (size_t)n * sizeof(int));
    cudaMalloc(&d_mudancas, sizeof(int));

    cudaMemcpy(d_pontos, pontos, (size_t)n * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_rotulo, 0xFF, (size_t)n * sizeof(int));

    size_t compartilhada = (size_t)k * D * sizeof(double) + k * sizeof(int);
    int blocos = (n + THREADS - 1) / THREADS;
    if (blocos > BLOCOS)
        blocos = BLOCOS;

    int iter;
    for (iter = 0; iter < max_iter; iter++)
    {
        int mudancas;

        cudaMemcpy(d_centroides, centroides, (size_t)k * D * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(d_soma, 0, (size_t)k * D * sizeof(double));
        cudaMemset(d_cont, 0, (size_t)k * sizeof(int));
        cudaMemset(d_mudancas, 0, sizeof(int));

        atribuir<<<blocos, THREADS, compartilhada>>>(d_pontos, n, k, d_centroides,
                                                     d_rotulo, d_soma, d_cont, d_mudancas);

        cudaMemcpy(soma, d_soma, (size_t)k * D * sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(cont, d_cont, (size_t)k * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&mudancas, d_mudancas, sizeof(int), cudaMemcpyDeviceToHost);

        for (int c = 0; c < k; c++)
        {
            if (cont[c] == 0)
                continue;
            for (int d = 0; d < D; d++)
                centroides[c * D + d] = (float)(soma[c * D + d] / cont[c]);
        }

        if (mudancas == 0)
        {
            iter++;
            break;
        }
    }

    cudaMemcpy(rotulo, d_rotulo, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_pontos);
    cudaFree(d_centroides);
    cudaFree(d_soma);
    cudaFree(d_cont);
    cudaFree(d_rotulo);
    cudaFree(d_mudancas);
    free(soma);
    free(cont);
    return iter;
}

int main(int argc, char **argv)
{
    if (argc < 4)
    {
        fprintf(stderr, "Uso: %s <arquivo> <K> <MAX_ITER> [N_MAX]\n", argv[0]);
        return 1;
    }

    const char *arquivo = argv[1];
    int k = atoi(argv[2]);
    int max_iter = atoi(argv[3]);
    int n_max = argc > 4 ? atoi(argv[4]) : 0;

    double t0 = agora();
    int n;
    float *pontos = ler_base(arquivo, n_max, &n);
    double t_leitura = agora() - t0;

    if (k <= 0 || k > n)
    {
        fprintf(stderr, "K inválido\n");
        return 1;
    }

    cudaFree(0);

    float *centroides = (float *)malloc((size_t)k * D * sizeof(float));
    int *rotulo = (int *)malloc((size_t)n * sizeof(int));

    t0 = agora();
    int iters = kmeans(pontos, n, k, max_iter, centroides, rotulo);
    double t_kmeans = agora() - t0;

    int *tam = (int *)calloc(k, sizeof(int));
    for (int i = 0; i < n; i++)
        tam[rotulo[i]]++;

    double checksum = 0.0;
    for (int j = 0; j < k * D; j++)
        checksum += centroides[j];

    printf("N = %d  D = %d  K = %d  MAX_ITER = %d\n", n, D, k, max_iter);
    printf("Iterações executadas: %d\n", iters);
    printf("Tamanho dos clusters:");
    for (int c = 0; c < k; c++)
        printf(" %d", tam[c]);
    printf("\nChecksum dos centróides: %.6f\n", checksum);
    printf("Tempo de leitura: %.3f s\n", t_leitura);
    printf("Tempo do K-means: %.3f s\n", t_kmeans);

    free(tam);
    free(rotulo);
    free(centroides);
    free(pontos);
    return 0;
}
