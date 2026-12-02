# Enunciado – Trabalho de Computação Paralela (K-means)

O grupo (trio, dupla ou individual) deve implementar & paralelizar uma versão sequencial e uma versão paralela do algoritmo **K-means** escrito em **C**. Deve-se paralelizar com **OpenMP**, e a mesma aplicação em **CUDA**. O entendimento do algoritmo faz parte do trabalho e será avaliado durante a entrevista.

O grupo deve implementar 2 versões paralelas do código, além da versão sequencial:

1. OpenMP para multicore (CPU);
2. CUDA para GPU.

O grupo deve medir o tempo de execução para cada uma das versões, além da versão sequencial, e documentar em um arquivo `readme.txt`. As versões devem apresentar **speedup escalável** em relação à versão sequencial.

## Requisitos

1. O grupo deve utilizar uma **base de dados de entrada real** que demande **no mínimo 10 segundos** de tempo de execução no servidor de teste (computador pessoal ou PARCODE) na **versão sequencial**.
2. O grupo deve deixar **comentado no código as mudanças realizadas** para a paralelização.
3. O grupo deve deixar **comentado no início do código os tempos de execução** da versão sequencial e paralela para **1, 2, 4, 8, 16 e 32 threads** em CPU (OpenMP).
4. O grupo deve criar um **`readme.txt`** contendo instruções de como o código deve ser compilado e executado, além de uma explicação sobre a aplicação.
5. O grupo **não precisa** necessariamente testar diferentes tamanhos de kernels em CUDA.

## Checklist de entregáveis

- [ ] `kmeans_seq.c` – versão sequencial
- [ ] `kmeans_omp.c` – versão OpenMP (com comentários das mudanças + tabela de tempos no topo)
- [ ] `kmeans_cuda.cu` – versão CUDA (com comentários das mudanças)
- [ ] Base de dados real (sequencial ≥ 10 s)
- [ ] Tempos: sequencial, OpenMP (1, 2, 4, 8, 16, 32 threads), CUDA
- [ ] `readme.txt` – compilação, execução, explicação da aplicação e tempos
- [ ] Estudar o algoritmo para a entrevista
