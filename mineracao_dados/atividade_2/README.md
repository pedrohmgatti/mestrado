# Atividade 2: Detecção de outliers em vídeo (UCSD Ped2)

Enunciado:

![1796238034448](figuras/1796238034448.png)

Tema: **detecção de outliers**. Os objetos são frames de vídeo de vigilância, e um outlier é um
frame com um evento fora do padrão da cena (bicicleta, skate, carrinho, pessoa fora da calçada).

O plano completo, com as decisões a validar e o passo a passo, está em
[PLANO_EXECUCAO.txt](PLANO_EXECUCAO.txt).

## Estado

| Etapa                                          | Situação                     |
| ---------------------------------------------- | ------------------------------ |
| 1. Coleta da base e leitura dos rótulos       | pronta, aguardando validação |
| 2 a 7. EDA, técnicas, avaliação, relatório | planejadas (ver plano)         |

## Estrutura atual

```
etl/download_ucsd.py    baixa e extrai o dataset (~740 MB) em data/raw/
src/ucsd.py             leitura dos frames e rótulos por frame
src/checar_base.py      confere contagens e rótulos (deve imprimir "BASE OK")
src/01_visualizacao_dados.ipynb   visualização dos frames, rótulos e máscaras (já executado)
figuras/01_dados/       figuras salvas pelo notebook
PLANO_EXECUCAO.txt      plano e passo a passo da dupla
```

## Como reproduzir a etapa 1

```bash
pip install -r requirements.txt
python etl/download_ucsd.py
python src/checar_base.py
# visualização (precisa também de matplotlib, pandas e ipykernel)
cd src && jupyter nbconvert --to notebook --execute --inplace 01_visualizacao_dados.ipynb
```

`data/` fica fora do git.
