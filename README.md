# 📈 Calculadora de Previsão de Receita para E-commerce

Uma calculadora própria que estima **quanto um e-commerce vai fechar de receita no mês**, atualizada dia a dia.

A previsão segue a lógica de *nowcasting*:

```
fechamento previsto = receita realizada até ontem + Σ previsão de cada dia que falta no mês
```

Ou seja, quanto mais o mês avança, mais a previsão se apoia no que já aconteceu e menos no modelo.

> 🚧 **Projeto em construção.** A estrutura e o ambiente estão prontos; as etapas do pipeline estão sendo implementadas (veja o [roadmap](#-roadmap)).

> 🔒 **Este repositório contém apenas dados sintéticos**, gerados aleatoriamente. Nenhum dado real de loja, cliente ou pedido é versionado aqui.

---

## 🎯 Objetivo

Responder, a qualquer dia do mês, a pergunta de negócio:

> *"Se continuar nesse ritmo, quanto a loja fatura até o fim do mês, e com qual margem de erro?"*

E, além do número, entender **de onde vem a previsão**: quanto é sinal do próprio histórico de vendas (tendência, dia da semana, sazonalidade anual) e quanto vem de variáveis externas, como investimento em mídia e datas comerciais.

---

## 🧪 Metodologia

A base metodológica é o artigo:

> Shaheryar, M. Z.; Alharairi, M.; Amin, S. H.; Zolfaghari, S. *A Machine Learning Framework: E-Commerce Retail Sales Forecasting with External Weather Features.* **Logistics** 2026, 10, 214. [doi.org/10.3390/logistics10090214](https://doi.org/10.3390/logistics10090214)

O artigo compara modelos de árvore e deep learning para prever receita diária e usa **ablação** para medir quanto cada grupo de variáveis contribui. Este projeto reproduz essa abordagem e aplica as melhorias que os próprios autores apontam como trabalho futuro:

| No artigo | Neste projeto |
|---|---|
| Normalização ajustada antes da divisão treino/teste | Toda transformação é ajustada **só no treino** |
| Valores faltantes preenchidos também "para trás" (`bfill`) | Só informação do passado (`ffill`) |
| Lags calculados por linha | Lags por **calendário** (série diária contínua antes do `shift`) |
| Validação cruzada comum nos modelos de árvore | **Walk-forward** em todos os modelos |
| Orçamento de tuning diferente por modelo | Mesmo orçamento para todos |
| Sem baseline ingênuo | Baselines (naive, sazonal, média móvel) como piso |
| Variáveis do próprio dia previsto entre as features | Só entra o que se conhece **no momento da previsão** |

### Modelos comparados

| Família | Modelos | Papel |
|---|---|---|
| Baseline | Naive, Seasonal Naive, média móvel 7d | Piso: o que um modelo precisa superar |
| Estatístico | SARIMA / ETS | Referência clássica de séries temporais |
| Árvores | Random Forest, XGBoost, CatBoost, LightGBM | Não-linearidade e variáveis externas |
| Deep learning | Stacked LSTM | Dependências sequenciais longas |

### Avaliação

- **Métricas diárias:** MAE, RMSE, sMAPE, R²
- **Métrica de negócio:** erro do **total do mês**, medido em vários pontos do mês (dia 5, 10, 15, 20…)
- **Ablação:** desempenho com e sem lags, calendário e variáveis externas
- **Interpretação:** SHAP (associação, não causalidade)

---

## 🔁 Pipeline

```
 fonte de dados ──► data/raw ──► data/interim ──► data/processed ──► modelos ──► avaliação ──► previsão do mês
   (ingestão)       cru e         limpo e          features           treino      walk-forward    nowcasting
                    imutável      tipado           sem leakage        + tuning    + ablação
```

---

## 🗂️ Estrutura

```
.
├── src/forecast/        # código do pipeline (ingestão, limpeza, features, modelos, avaliação)
├── synthetic/           # gerador e dados sintéticos — o ÚNICO dado versionado
├── notebooks/           # exploração e visualizações
├── data/                # raw / interim / processed — local, ignorado pelo git
├── reports/             # saídas de avaliação — local, ignorado pelo git
├── tools/
│   ├── hooks/pre-commit         # bloqueia commit de dado real
│   └── strip_study_comments.py  # remove anotações de estudo antes do commit
├── requirements.txt
└── .env.example         # variáveis de ambiente (sem valores)
```

### 🔒 Proteção de dados

Dado real nunca entra no repositório, por design e não só por disciplina:

1. **`.gitignore`** ignora `data/`, `reports/`, `.env`, conectores para fontes reais e modelos treinados.
2. **`tools/hooks/pre-commit`** bloqueia o commit mesmo se um arquivo for adicionado à força: dados tabulares fora de `synthetic/`, arquivos de ambiente, modelos treinados (`.pkl`, `.cbm`…, que podem memorizar o treino) e qualquer termo de uma lista local de padrões proibidos.

Para ativar o hook:

```bash
cp tools/hooks/pre-commit .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
```

---

## ⚙️ Como rodar

Requer Python **3.12** (algumas bibliotecas de ML ainda não suportam versões mais novas). No macOS, XGBoost e LightGBM precisam do OpenMP (`brew install libomp`).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env
```

---

## 🗺️ Roadmap

- [x] **Etapa 0** — Estrutura, ambiente e proteção de dados
- [ ] **Etapa 1** — Ingestão: fonte → `data/raw` (Parquet, idempotente)
- [ ] **Etapa 2** — Limpeza: tipos, fuso, dias sem venda, outliers
- [ ] **Etapa 3** — Features: lags, médias móveis, calendário, datas comerciais
- [ ] **Etapa 4** — Validação walk-forward
- [ ] **Etapa 5** — Modelos: baselines, SARIMA, árvores, Stacked LSTM
- [ ] **Etapa 6** — Avaliação: métricas diárias e erro do fechamento do mês
- [ ] **Etapa 7** — Ablação e interpretação (SHAP)
- [ ] **Etapa 8** — Gerador de dados sintéticos e pipeline de ponta a ponta sobre ele

---

## 🛠️ Stack

Python 3.12 · pandas · scikit-learn · statsmodels · XGBoost · LightGBM · CatBoost · SHAP · TensorFlow/Keras
