# Trabalho de Computação Paralela – K-means (Sequencial, OpenMP, CUDA)

Trabalho em dupla: implementar o K-means em C em três versões (sequencial, OpenMP e CUDA) e medir os tempos. O enunciado completo está em `enunciado.md`.

## 1. Preparar a base de dados

A base **não está no repositório**: tem 345 MB, acima do limite de 100 MB do GitHub, e está no `.gitignore`. Ela precisa ser baixada em cada máquina.

**Base:** US Census Data (1990), do UCI Machine Learning Repository (dataset 116).
https://archive.ics.uci.edu/dataset/116/us+census+data+1990

Na raiz do projeto, rode:

```bash
mkdir -p data/docs
curl -L -o data/census1990.zip "https://archive.ics.uci.edu/static/public/116/us+census+data+1990.zip"
unzip -o data/census1990.zip USCensus1990.data.txt -d data
unzip -o -j data/census1990.zip ReadMe.txt USCensus1990.attributes.txt USCensus1990.readme.txt USCensus1990-desc.html USCensus1990.task.txt -d data/docs
rm data/census1990.zip
```

O zip tem cerca de 160 MB. Ele também contém `USCensus1990raw.data.txt` (860 MB), que **não** é usado e não precisa ser extraído.

Para conferir o download:

```bash
wc -l data/USCensus1990.data.txt          # esperado: 2458286 (1 cabeçalho + 2.458.285 pontos)
sha256sum data/USCensus1990.data.txt      # no macOS: shasum -a 256 data/USCensus1990.data.txt
# esperado: 38e99f50855ddc03167b715b36519ef40b77295ae4e85dfef0c6429ac79ed799
```

**Formato:** CSV separado por vírgula, com 1 linha de cabeçalho e 69 colunas de inteiros, sem valores faltando. A 1ª coluna (`caseid`) é só um identificador e é descartada na leitura. Sobram **68 dimensões**.

Estrutura esperada:

```
.
├── CLAUDE.md
├── enunciado.md
├── kmeans_seq.c
└── data/
    ├── USCensus1990.data.txt   (baixado, fora do git)
    └── docs/                   (documentação original da base)
```

## 2. Preparar o ambiente

| Versão | O que precisa |
|---|---|
| Sequencial | `gcc` (qualquer sistema) |
| OpenMP | `gcc` com suporte a OpenMP. No Linux já vem. No macOS, o `gcc` padrão é o clang da Apple, que **não** tem OpenMP: instale com `brew install libomp` ou use o `gcc` do Homebrew (`brew install gcc`, que vira `gcc-14` ou similar). |
| CUDA | Máquina com **GPU NVIDIA** e CUDA Toolkit (`nvcc`). Não roda em Mac. |

Os tempos oficiais (a versão sequencial com no mínimo 10 s e o OpenMP com 1, 2, 4, 8, 16 e 32 threads) devem ser medidos **todos na mesma máquina de teste** (PARCODE ou o computador escolhido), não no Mac de desenvolvimento.

Para conferir o ambiente:

```bash
gcc --version
echo 'int main(){return 0;}' | gcc -fopenmp -x c - -o /dev/null && echo "OpenMP OK"
nvcc --version && nvidia-smi        # só na máquina com GPU
```

## 3. Compilar e executar

```bash
gcc -O2 -o kmeans_seq kmeans_seq.c
./kmeans_seq data/USCensus1990.data.txt <K> <MAX_ITER> [N_MAX]
./kmeans_seq data/USCensus1990.data.txt 10 300
```

`N_MAX` é opcional e limita quantos pontos são lidos, para testes rápidos (ex.: `1000`).

**Resultado de referência** (K = 10, MAX_ITER = 300). Os números devem ser **idênticos** em qualquer máquina e em qualquer versão (seq, OpenMP, CUDA); só o tempo muda:

```
N = 2458285  D = 68  K = 10  MAX_ITER = 300
Iterações executadas: 26
Tamanho dos clusters: 394541 148725 472875 118962 82149 215330 176802 172559 209760 466582
Checksum dos centróides: 1260.666277
```

No Mac de desenvolvimento (Apple Silicon), essa execução levou cerca de 7,3 s de K-means e 0,9 s de leitura.

## 4. Decisões já tomadas (respeitar)

- **Simplicidade acima de tudo:** o código deve ser o mínimo necessário para uma entrega completa. Não adicionar recursos extras (SSE, geradores aleatórios, opções novas etc.) sem perguntar.
- **Inicialização:** os K centróides são cópias dos pontos `0, N/K, 2N/K, ...`. É determinística, para que todas as versões partam do mesmo lugar. Não trocar por sorteio.
- **Tipos:** pontos e centróides em `float`; somas do passo de atualização em `double`. Como os dados são inteiros, as somas em `double` são exatas em qualquer ordem. Por isso as versões paralelas devem bater **exatamente** com a sequencial.
- **Parada:** quando nenhum ponto troca de cluster, ou ao atingir `MAX_ITER`.
- **Cluster vazio:** mantém o centróide antigo.
- **Medição:** só o tempo do K-means conta. A leitura do arquivo é medida à parte.
- **Verificação:** para saber se uma versão paralela está correta, compare as iterações, os tamanhos dos clusters e o checksum com os da sequencial.
- **Comentários:** `kmeans_seq.c` não tem comentários, só o cabeçalho com os nomes da dupla e os tempos. Nas versões paralelas, os comentários devem explicar **as mudanças feitas para paralelizar** (exigência do enunciado), e o cabeçalho deve ter a tabela de tempos: sequencial e OpenMP com 1, 2, 4, 8, 16 e 32 threads.
- **K a definir:** deve ser escolhido na máquina de teste para que a versão sequencial passe de 10 s. No Mac, K = 10 deu cerca de 7 s e K = 20 cerca de 34 s.

## 5. Status

- [x] Base escolhida e baixada
- [x] Versão sequencial (`kmeans_seq.c`) funcionando e conferida
- [ ] Versão OpenMP (`kmeans_omp.c`)
- [ ] Versão CUDA (`kmeans_cuda.cu`)
- [ ] Definir K e MAX_ITER na máquina de teste (sequencial ≥ 10 s)
- [ ] Medir tempos e preencher os cabeçalhos
- [ ] `readme.txt` (compilação, execução, explicação da aplicação, tempos)
