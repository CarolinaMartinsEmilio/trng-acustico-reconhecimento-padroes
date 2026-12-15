# TRNG acústico × nível sonoro — reconhecimento de padrões

> **EN (summary).** Code for the paper *Pattern Recognition of Entropy Behavior in an Acoustic True Random Number
> Generator Under Varying Sound Levels*. An ESP32 + MAX9814 microphone TRNG (raw ADC LSBs, no extractor) is recorded
> together with a sound level meter (8 readings/s). Each reading defines a "window" of ~2.5–3 k bits; window-level
> statistics (p1, lag-1 autocorrelation, empirical Shannon entropy) are related to the sound level with
> regression models under cross-session validation. This repository holds the acquisition script, the full analysis
> pipeline. 

## O que este repositório contém

| Pasta | Conteúdo |
|---|---|
| `firmware/trng_acustico/trng_acustico.ino` | Firmware do ESP32 |
| `src/collect/coletor_patamares.py` | Camada serial/HID compartilhada (aquisição, `metricas()`, janelas) e coletor por patamares de dB (outro experimento; não gerou as sessões do artigo) |
| `src/collect/coletor_continuo.py` | Coleta contínua e passiva: bits do ESP32 (serial) + decibelímetro (USB/HID), janelas e tabela de cobertura (minutos de coleta) por faixa de dB |
| `src/analysis/analise_completa.py` | Pipeline completo: estatística descritiva por faixa (A1–A2) e aprendizado supervisionado (B1–B8) |
| `tests/make_synthetic_data.py` | Gera dados **sintéticos** só para testar se o pipeline roda sem os dados reais |

> **Formato serial:** o firmware envia **bytes binários** (`Serial.write`), então o coletor usa `--formato binario` (o padrão). O modo `ascii` só serve para firmwares que enviam os caracteres '0'/'1'.


## Pipeline em uma tabela

Janela = bits entre duas leituras consecutivas do decibelímetro; todos os bits recebem o dB da leitura que **abre**
a janela (`window_start_timestamp == db_timestamp` no código).

| Passo | Pergunta | Técnica | Saídas | Seção do artigo |
|---|---|---|---|---|
| A1 | Como entropia e p1 variam com o dB? | mediana/IQR/quantis por faixa de 2 dB (≥30 janelas) | `faixas_stats_*.csv`, `fig_a1_*` | 5.1, 5.2, Apêndice A |
| A2 | Onde p1 cruza 0,5? | interpolação linear entre medianas de faixas vizinhas | `faixas_p1_crossing.csv` | 5.2 |
| B1 | `lag1` acrescenta informação além de p1? | regressão linear, p1 vs p1+lag1 | `reg_01_ablation.csv` | 5.3 |
| B2 | Qual modelo prevê melhor o dB? | 16 configurações (Linear/Ridge/Lasso/Poly/DT/RF/SVR/kNN) | `reg_02_modelos_db*.csv`, `fig_b2_*` | 5.4 |
| B3 | Dá para estimar a entropia a partir do dB? | 8 modelos, treino c1 → teste c2 | `reg_03_entropia_de_db.csv` | 5.5 |
| B4 | Mais dados melhoram? | curvas de aprendizado (Linear, Poly3, RF; 3 sementes) | `reg_04_learning_curves.csv` | 5.6 |
| B5 | Onde o melhor modelo erra? | resíduos por faixa de 5 dB | `reg_05_residuals_by_band.csv` | 5.8 |
| B6 | O erro muda no tempo? | resíduos por terços da sessão | `reg_06_residuals_by_third.csv` | 5.9 |
| B7 | Qual feature importa? | importância do RF + \|coef\| padronizado | `reg_07_feature_importance.csv` | 5.7 |
| B8 | Em dB ≥ 80 o problema fica fácil? | regressão só com p1, filtrando dB ≥ 80 | `reg_08_regime3_entropy.csv` | 5.10 |

## Como rodar a análise

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# análise (cada pasta contém janelas_decibelimetro.csv)
python src/analysis/analise_completa.py --coletas data/continua1 data/continua2 --saida results/run

# teste rápido sem os dados reais (sintético)
python tests/make_synthetic_data.py --out /tmp/syn --n 20000
python src/analysis/analise_completa.py --coletas /tmp/syn/continua1 /tmp/syn/continua2 \
       --saida /tmp/syn/out --subsample 5000
```

## Formato esperado dos dados

`janelas_decibelimetro.csv`, separador `;`, UTF-8, com (nomes alternativos aceitos estão em `COLS` no script):
`db_value`, `p_one` (ou `n_ones`/`n_bits`), `lag1_corr`, `shannon_entropy` (se ausente, é calculada de `p_one`),
`window_start_timestamp`. Todas as janelas dentro de `--min-db`/`--max-db` são usadas (não há filtro de janelas "estáveis").


## Citação

MIT (ajuste se necessário). Cite o artigo correspondente quando publicado.
