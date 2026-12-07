# Atividade 2: Detecção de outliers em vídeo (UCSD Ped1 e Ped2)

Enunciado:

![1796238034448](figuras/1796238034448.png)

Tema: **detecção de outliers**. Os objetos são frames de vídeo de vigilância, e um outlier é um
frame com um evento fora do padrão da cena (bicicleta, skate, carrinho, veículo pequeno ou pessoa
fora da calçada). O projeto compara técnicas clássicas sobre descritores locais (HOG/HOF + LOF e
Isolation Forest) e uma abordagem profunda baseada em reconstrução (Autoencoder Convolucional — CAE)
nos subconjuntos **UCSD Ped1** e **UCSD Ped2**.

O plano metodológico completo está documentado em [PLANO_EXECUCAO.txt](PLANO_EXECUCAO.txt).

## Estrutura

```text
etl/
└── download_ucsd.py                          baixa e extrai o dataset (~740 MB) em data/raw/
src/
├── ucsd.py                                   leitura de frames, rótulos e máscaras (Ped1 e Ped2) com cache .npz
├── checar_base.py                            valida contagens, rótulos e máscaras de Ped1 e Ped2 ("BASE OK")
├── 01_analise_exploratoria_dados.ipynb       análise exploratória completa (EDA) de Ped1 e Ped2
└── 02_pipeline_treinamento_avaliacao.ipynb   pipeline completo (HOG/HOF, LOF, IF, CAE, avaliação e figuras)
figuras/
├── 01_dados/                                 figuras geradas pela análise exploratória
└── 02_resultados/                            figuras dos resultados (ROC, bootstrap, limiar, séries e mapas)
resultados/                                   CSVs de métricas, bootstrap, sensibilidade, tempos e escores_salvos.npz
tex/
├── main.tex                                  código-fonte LaTeX do relatório
├── referencias.bib                           referências bibliográficas (BibTeX)
├── compile.sh                                script auxiliar de compilação do PDF
└── relatorio_atividade2.pdf                  relatório final compilado
data/                                         dados brutos (raw/) e cache .npz (processed/) [fora do git]
modelos/                                      checkpoints do CAE por subconjunto e semente (.pt) [fora do git]
refs/                                         artigos de referência do trabalho [fora do git]
requirements.txt                              dependências Python base do projeto
PLANO_EXECUCAO.txt                            plano metodológico e detalhamento das etapas
```

## Como executar o projeto

Execute os comandos abaixo a partir da raiz do projeto (`mineracao_dados/atividade_2`).

### 1. Configurar o ambiente e instalar dependências

Crie e ative um ambiente virtual Python e instale as dependências base (suficientes para coleta,
validação da base e análise exploratória):

```bash
python3 -m venv .venv
source .venv/bin/activate   # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Para executar também o pipeline completo de treinamento e avaliação localmente (passo 5), instale
as dependências adicionais de visão computacional, aprendizado de máquina e PyTorch:

```bash
pip install scipy scikit-learn opencv-python-headless
# PyTorch com CUDA 12.4 (para execução apenas em CPU, use: pip install torch)
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### 2. Baixar e extrair o dataset (UCSD Ped1 e Ped2)

```bash
python etl/download_ucsd.py
```

O script baixa `UCSD_Anomaly_Dataset.tar.gz` (~740 MB) da fonte oficial e extrai os arquivos em
`data/raw/UCSD_Anomaly_Dataset.v1p2/`. Caso o diretório já exista, o download é ignorado.

### 3. Validar a base e gerar o cache

```bash
python src/checar_base.py
```

Carrega `Ped1` e `Ped2`, gera o cache em `data/processed/{ped1,ped2}_frames.npz`, confere as
contagens de vídeos/frames e verifica a correspondência entre os intervalos oficiais
(`UCSDped{1,2}.m`) e as máscaras `*_gt`, imprimindo `BASE OK` ao final.

### 4. Executar a análise exploratória dos dados (EDA)

```bash
(cd src && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 01_analise_exploratoria_dados.ipynb)
```

> O notebook também pode ser executado interativamente no Jupyter/VS Code (com o diretório de
> trabalho em `src/` para importar `ucsd.py`). As figuras são salvas em `figuras/01_dados/`.

### 5. Executar o pipeline de treinamento, avaliação e geração de figuras

O notebook [src/02_pipeline_treinamento_avaliacao.ipynb](src/02_pipeline_treinamento_avaliacao.ipynb)
executa todo o experimento: extração de descritores HOG/HOF, ajuste e inferência de LOF e Isolation
Forest, treinamento do CAE em 3 sementes (`42`, `43`, `44`), cálculo de métricas, bootstrap por
vídeo, análise pós-hoc de sensibilidade do LOF (`k ∈ {10, 20, 50, 100}`), geração de figuras e
exportação dos artefatos. Ele detecta automaticamente se está em ambiente **local** ou no **Kaggle**.

#### Opção A — Execução local

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 src/02_pipeline_treinamento_avaliacao.ipynb
```

As saídas são salvas diretamente em `modelos/`, `resultados/` e `figuras/02_resultados/`.

> Para um teste rápido do fluxo (menos épocas, menos sementes e menos reamostragens), altere
> `MODO_RAPIDO = True` na célula de configuração do notebook. Para reproduzir os resultados do
> relatório, mantenha `MODO_RAPIDO = False` (recomenda-se GPU CUDA).

#### Opção B — Execução no Kaggle (ambiente utilizado no relatório)

1. Envie `src/02_pipeline_treinamento_avaliacao.ipynb` para um notebook no Kaggle.
2. Em **Settings**, selecione **Accelerator → GPU T4 x2** (o pipeline paraleliza automaticamente
   `Ped1` em `cuda:0` e `Ped2` em `cuda:1`).
3. Anexe o dataset UCSD em **Add Input** ou ative a opção **Internet** para que o notebook faça o
   download automático.
4. Mantenha `MODO_RAPIDO = False` e execute todas as células.
5. Ao final, baixe `/kaggle/working/saidas_atividade2.zip` e extraia na raiz do projeto:

```bash
unzip -o saidas_atividade2.zip
```

### 6. Compilar o relatório em LaTeX

Requer uma distribuição LaTeX com `pdflatex` e `bibtex` (ex.: TeX Live) e as figuras geradas em
`figuras/01_dados/` e `figuras/02_resultados/`.

```bash
(cd tex && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex && mv main.pdf relatorio_atividade2.pdf)
```

Como alternativa (no macOS), é possível usar o script auxiliar `tex/compile.sh`, que compila o
documento, move o PDF para `tex/relatorio_atividade2.pdf`, remove os arquivos temporários e abre o
arquivo resultante:

```bash
(cd tex && bash compile.sh)
```
