/*
 * K-means - Versão OpenMP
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
#include <omp.h>

#define D 68

static double agora(void)
{
    return omp_get_wtime();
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
    float *pontos = malloc((size_t)cap * D * sizeof(float));

    while ((n_max <= 0 || n < n_max) && fgets(linha, sizeof linha, f))
    {
        if (n == cap)
        {
            cap *= 2;
            pontos = realloc(pontos, (size_t)cap * D * sizeof(float));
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

static int kmeans(const float *pontos, int n, int k, int max_iter,
                  float *centroides, int *rotulo)
{
    double *soma = malloc((size_t)k * D * sizeof(double));
    int *cont = malloc((size_t)k * sizeof(int));

    for (int c = 0; c < k; c++)
        memcpy(&centroides[c * D], &pontos[(size_t)c * (n / k) * D], D * sizeof(float));
    for (int i = 0; i < n; i++)
        rotulo[i] = -1;

    int iter;
    for (iter = 0; iter < max_iter; iter++)
    {
        int mudancas = 0;

        /*
            Paraleliza o processo de descobrir de qual centroide cada ponto esta mais proximo. 
            É tranquilo de paralelizar porque cada ponto é totalmente independente um do outro, 
            então cada thread processa um conjunto de pontos sem se atrapalharem.
            O único problema que poderia dar é que a contagem de mudanças é uma condição de corrida, 
            por isso usamos o reduction para que cada thread tenha sua própria contagem de mudanças e no final elas sejam somadas.
        */
        #pragma omp parallel for reduction(+:mudancas)
        for (int i = 0; i < n; i++)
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
                mudancas++;
            }
        }

        memset(soma, 0, (size_t)k * D * sizeof(double));
        memset(cont, 0, (size_t)k * sizeof(int));

        /*
            Paraleliza o processo de contar quantos pontos estão em cada centroide
            e soma as coordenadas de cada ponto de cada grupo pra fazer a média depois
            e atualizar a posição de cada centroide.
            É tranquilo de paralelizar porque cada ponto é totalmente independente um do outro,
            então cada thread soma um conjunto de pontos.
            Tem condição de corrida na soma total de cada centroide e na contagem de pontos por centroide
            então tem o reduction para que cada thread tenha sua própria soma e depois somem os resultados.
        */
        #pragma omp parallel for reduction(+:soma[:k * D], cont[:k])
        for (int i = 0; i < n; i++)
        {
            const float *p = &pontos[(size_t)i * D];
            int c = rotulo[i];
            cont[c]++;
            for (int d = 0; d < D; d++)
                soma[c * D + d] += p[d];
        }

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

    float *centroides = malloc((size_t)k * D * sizeof(float));
    int *rotulo = malloc((size_t)n * sizeof(int));

    t0 = agora();
    int iters = kmeans(pontos, n, k, max_iter, centroides, rotulo);
    double t_kmeans = agora() - t0;

    int *tam = calloc(k, sizeof(int));
    for (int i = 0; i < n; i++)
        tam[rotulo[i]]++;

    double checksum = 0.0;
    for (int j = 0; j < k * D; j++)
        checksum += centroides[j];

    printf("Threads: %d\n", omp_get_max_threads());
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
