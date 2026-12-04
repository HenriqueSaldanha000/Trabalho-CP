TRABALHO DE COMPUTAÇÃO PARALELA - K-MEANS (SEQUENCIAL, OPENMP E CUDA)

Dupla:
  - Henrique Saldanha Mendes Veloso
  - João Vitor Ferreira Pena


1. A APLICAÇÃO

O K-means é um algoritmo de clustering. Ele recebe N pontos e
separa esses pontos em K grupos, de forma que cada ponto fique no grupo do
centroide mais próximo dele.

Funcionamento:
  1. Os K centroides começam como cópias dos pontos 0, N/K, 2N/K, ...
     (escolha fixa, para que as três versões partam do mesmo lugar).
  2. Atribuição: para cada ponto, calcula a distância (euclidiana ao quadrado)
     até cada centroide e coloca o ponto no grupo do mais próximo.
  3. Atualização: cada centroide passa a ser a média dos pontos do seu grupo.
     Se um grupo ficar vazio, o centroide continua onde estava.
  4. Repete os passos 2 e 3 até nenhum ponto trocar de grupo ou até chegar
     em MAX_ITER iterações.

Pontos e centroides são float. As somas do passo 3 são em double. Como os
dados são inteiros, essas somas são exatas em qualquer ordem, então as três
versões dão exatamente o mesmo resultado, mudando apenas em tempo.


2. BASE DE DADOS

US Census Data (1990), do UCI Machine Learning Repository (dataset 116):
https://archive.ics.uci.edu/dataset/116/us+census+data+1990

São 2.458.285 pessoas do censo americano de 1990, com 68 atributos inteiros
cada (a 1ª coluna, caseid, é só um identificador e é descartada).
O arquivo tem 345 MB e não está no repositório. Para baixar:

  mkdir -p data
  curl -L -o data/census1990.zip "https://archive.ics.uci.edu/static/public/116/us+census+data+1990.zip"
  unzip -o data/census1990.zip USCensus1990.data.txt -d data
  rm data/census1990.zip


3. COMPILAÇÃO

  gcc -O2 -o kmeans_seq kmeans_seq.c
  gcc -O2 -fopenmp -o kmeans_omp kmeans_omp.c
  nvcc -O2 -fmad=false -arch=native -o kmeans_cuda kmeans_cuda.cu

4. EXECUÇÃO

  ./kmeans_seq  <arquivo> <K> <MAX_ITER> [N_MAX]
  ./kmeans_omp  <arquivo> <K> <MAX_ITER> [N_MAX]
  ./kmeans_cuda <arquivo> <K> <MAX_ITER> [N_MAX]

N_MAX é opcional e limita quantos pontos são lidos (para testes rápidos).
No OpenMP, o número de threads é definido pela variável OMP_NUM_THREADS.

Exemplos:
  ./kmeans_seq data/USCensus1990.data.txt 13 300
  OMP_NUM_THREADS=8 ./kmeans_omp data/USCensus1990.data.txt 13 300
  ./kmeans_cuda data/USCensus1990.data.txt 13 300

O script run_all.sh compila tudo e mede todos os tempos de uma vez.

Saída esperada (igual nas três versões, menos os tempos):
  N = 2458285  D = 68  K = 13  MAX_ITER = 300
  Iterações executadas: 42
  Tamanho dos clusters: 394535 234476 88950 81883 148725 210542 361399 144584 178939 79154 143156 176802 215140
  Checksum dos centróides: 1696.575607

Para conferir se uma versão paralela está certa, basta comparar as
iterações, os tamanhos dos clusters e o checksum com os da sequencial.


5. PARALELIZAÇÃO

OpenMP (kmeans_omp.c):
  - O laço da atribuição é dividido entre as threads com "parallel for",
    porque cada ponto é independente. O contador de mudanças usa reduction.
  - O laço que soma os pontos de cada grupo também é paralelo, com reduction
    nos vetores de soma e de contagem (cada thread tem a sua cópia e no final
    elas são somadas).

CUDA (kmeans_cuda.cu):
  - Os pontos são copiados para a GPU uma vez só, antes das iterações.
  - Um único kernel faz a atribuição e a soma: cada thread cuida de um ponto.
  - Cada bloco acumula as somas na memória compartilhada e no final junta com
    a soma global usando atomicAdd (parecido com o reduction do OpenMP).
  - A cada iteração só os centroides vão para a GPU e só as somas e
    contagens voltam. A divisão final (média) é feita na CPU.


6. TEMPOS

Máquina de teste: notebook Avell ION A70, Intel Core Ultra 7 155H
(16 núcleos, 22 threads), 32 GB de RAM, GPU NVIDIA RTX 5060 Laptop 8 GB.

K = 13, MAX_ITER = 300 (42 iterações). Só o tempo do K-means é medido;
a leitura do arquivo fica de fora.

  Versão                 Tempo (s)   Speedup
  Sequencial               22.617      1.00
  OpenMP  1 thread         22.208      1.02
  OpenMP  2 threads        11.433      1.98
  OpenMP  4 threads         6.448      3.51
  OpenMP  8 threads         4.880      4.63
  OpenMP 16 threads         3.637      6.22
  OpenMP 32 threads         3.214      7.04
  CUDA                      0.747     30.28

O ganho cai a partir de 8 threads porque o processador tem núcleos de tipos
diferentes (6 P-cores rápidos, 8 E-cores e 2 LP E-cores mais lentos) e só
22 threads de hardware, então 32 threads não têm núcleo para todas.
