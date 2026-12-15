# 📈 Calculadora de Previsão de Receita para E-commerce

Uma calculadora própria que estima **quanto um e-commerce vai fechar de receita no mês**, atualizada dia a dia.

A previsão segue a lógica de *nowcasting*:

```
fechamento previsto = receita realizada até ontem + Σ previsão de cada dia que falta no mês
```

Ou seja, quanto mais o mês avança, mais a previsão se apoia no que já aconteceu e menos no modelo.

> 🚧 **Projeto em construção.** Estrutura, ingestão, limpeza e features prontas; modelos em andamento (veja o [roadmap](#-roadmap)).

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

### Etapa 2: limpeza (`src/forecast/limpeza.py`)

A limpeza deixa o dado **verdadeiro**, sem criar informação nova. O ponto central é que o mesmo valor faltante pode significar coisas diferentes:

| Situação | Significado | Tratamento |
|---|---|---|
| Antes do primeiro pedido registrado | a loja ainda não operava | corta o início da série |
| Dia sem pedido depois do início | venda zero de verdade | `0` |
| Mídia antes do primeiro gasto registrado | a fonte não cobria o período | fica `NaN` + flag `midia_coberta` |
| Mídia depois disso | não houve investimento naquele dia | `0` |

Outras decisões:

- **Calendário contínuo:** a agregação diária não gera linha para dia sem movimento; a série é reindexada dia a dia antes de qualquer tratamento (pré-requisito para lags por calendário).
- **Ordem importa:** o início da série é encontrado *antes* do `fillna`, porque depois dele "não existia" e "vendeu zero" ficam indistinguíveis.
- **Outliers são marcados, não removidos:** um pico pode ser um evento real (campanha, lançamento). A regra é causal: compara o dia com a mediana dos 28 dias **anteriores**, sem olhar o futuro.
- **Contratos de entrada e saída:** `validar_raw` e `validar_interim` param o pipeline com mensagem clara se a fonte mudar de formato (colunas, tipos, duplicados, negativos, buracos no calendário).
- **Função pura e linhagem:** `limpar(df)` não lê nem grava arquivo; o resultado em `data/interim` leva a data do snapshot cru de origem no nome.

Para rodar: `.venv/bin/python src/forecast/limpeza.py`. No fim ele imprime um resumo por loja (período, dias com venda zero, dias marcados como evento e dias sem cobertura de mídia).

**Primeiro achado:** na loja mais nova, a maioria dos dias marcados como evento caiu nas primeiras semanas de operação. Com a loja vendendo quase nada, a mediana dos 28 dias anteriores fica perto de zero e qualquer venda passa do limite. Ou seja, a regra de outlier está detectando a **fase de lançamento**, que tem um comportamento diferente do regime normal. Isso vira uma hipótese a testar na modelagem: treinar com e sem esse primeiro período.

### Etapa 3: features (`src/forecast/features.py`)

O nowcasting prevê **todos os dias que faltam no mês**, não só o dia seguinte. Por isso a base não tem uma linha por dia, e sim uma linha por par **(dia de corte, dia alvo)**:

```
cliente | data_corte | data_alvo | horizonte | níveis até o corte | calendário do alvo | alvo
```

Um corte em 05/12 gera 26 linhas (alvos de 06/12 a 31/12, horizontes 1 a 26). Assim a mesma feature é válida em qualquer ponto do mês: "receita de ontem" no dia 5 é a receita do dia 4, nunca a do dia 24.

| Grupo | Features | De quando |
|---|---|---|
| Nível | `receita_ontem`, `media_7d`, `media_28d`, `midia_7d` | até o dia de corte |
| Horizonte | `horizonte` (1 a 31) | distância entre corte e alvo |
| Calendário | `dia_semana`, `dia_mes`, `mes`, `dias_ate_fim_mes`, `semana_black`, `dias_ate_natal`, `feriado` | do dia alvo (conhecido com antecedência) |
| Sazonalidade anual | `receita_ano_passado` (média 7d, 364 dias antes do alvo) | sempre conhecida |

Decisões:

- **Sem variável do próprio dia previsto:** a mídia do dia alvo não entra, porque no momento da previsão ainda não se sabe quanto vai ser gasto.
- **Contrato anti-leakage:** `validar_base` para o pipeline se algum alvo estiver no dia do corte ou antes, se o horizonte não bater com as datas ou se faltar alvo num dia que já aconteceu.
- **Baseline de graça:** repetir a `media_7d` para todos os dias que faltam é a regra mais comum de projeção de mês. Ela já é uma coluna da base, então todo modelo é comparado contra ela.
- **Modelo direto, não recursivo:** prever amanhã e realimentar a previsão como lag acumula erro; o horizonte como feature deixa o modelo aprender sozinho quanto o nível recente vale para dias mais distantes.

Para rodar: `.venv/bin/python src/forecast/features.py`.

### Etapa 4: validação walk-forward (`src/forecast/validacao.py`)

Sortear linhas para o teste deixaria dias futuros no treino e o erro sairia otimista. A validação simula o uso real: treina só com o que se sabia até o fim de um mês, testa no mês seguinte e anda um mês. Cada repetição é um fold.

```
fold de mar/2026:
  treino = linhas com data_alvo <= 28/02/2026   (as duas lojas)
  teste  = linhas com data_alvo em março        (só a loja alvo)
```

Decisões:

- **Filtro do treino pela `data_alvo`, não pela `data_corte`:** o corte de 28/02 prevê março inteiro. Filtrando pela data de corte, a receita de março entraria no treino do fold de março.
- **Um modelo por mês:** o treino congela no último dia do mês anterior. Os cortes dentro do mês de teste usam os dados reais até o corte, como seria na vida real.
- **13 folds, de nov/2025 a nov/2026:** antes disso a loja alvo tem pouco histórico. Testar todos os meses dá um erro médio confiável, e nov/dez de 2025 ficam como ensaio do dezembro a prever.
- **Contrato:** `validar_folds` para o pipeline se algum fold tiver treino ou teste vazio, se o treino tiver alvo depois do fim do treino ou se uma linha aparecer nos dois lados.

Para rodar: `.venv/bin/python src/forecast/validacao.py`.

### Etapa 5: modelos (`src/forecast/modelos.py`)

Para cada fold da Etapa 4, o modelo treina só com o passado, prevê todos os dias do mês de teste e soma tudo no fechamento:

```
fechamento previsto = receita real até o corte + soma das previsões dos dias que faltam
```

| Modelo | Como prevê |
|---|---|
| `baseline_7d` | repete a média dos últimos 7 dias para todos os dias que faltam |
| `xgboost` | prevê a razão `alvo / media_7d` e multiplica de volta pela `media_7d` |

**Por que XGBoost na v1:** funciona bem em dado de tabela, aceita valor vazio sem preenchimento (as features do ano anterior ficam vazias em boa parte da base), treina rápido e é um dos modelos do artigo de referência. A v1 usa só ele, para entender bem um modelo antes de comparar vários.

**Como funciona:** gradient boosting, ou seja, muitas árvores de decisão pequenas feitas em sequência. Cada árvore tenta corrigir o erro que as anteriores ainda deixam, e a previsão final é a soma de todas.

Decisões:

- **Alvo relativo:** árvore não extrapola, nunca prevê acima do maior valor que viu no treino, e as lojas têm escalas bem diferentes. Prevendo a razão, as duas ficam na mesma escala. Como a baseline é a própria `media_7d`, razão 1 é a baseline: o modelo aprende só a correção (dia da semana, fim de mês, Black Friday).
- **Por que `media_7d` e não `media_28d` no denominador:** a primeira versão dividia pela `media_28d` e perdia da baseline em todos os cortes. No fim de novembro e em dezembro essa média ainda carrega a Black Friday, o nível fica inflado e a previsão vai muito para cima.
- **Sem tuning:** parâmetros fixos, iguais em todos os folds.
- **Métrica de negócio:** erro % do fechamento do mês com o corte no último dia do mês anterior e nos dias 5, 10, 15, 20 e 25. Também imprime o MAE diário por fold.

**Resultado da v1 (13 folds):** o XGBoost **não bate a baseline**. Ele só chega perto quando o corte é o último dia do mês anterior, com o mês inteiro ainda por prever. Do dia 5 em diante, a média dos últimos 7 dias erra menos o fechamento. O resultado também oscila com a semente aleatória do modelo (no dia 0, de 28% a 34% de erro médio com 5 sementes), o que mostra que 13 meses e 2 lojas ainda são pouco para separar modelos parecidos. Uma ressalva: o denominador foi escolhido depois de ver o erro nesses mesmos folds, então o resultado do modelo está levemente otimista.

Próximos passos: escolher denominador e parâmetros num período de validação separado, treinar com mais lojas e testar combinar o modelo no começo do mês com a baseline no fim.

Para rodar: `.venv/bin/python src/forecast/modelos.py`. Os resultados por fold vão para `reports/` (local).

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
- [x] **Etapa 1** — Ingestão: fonte → `data/raw` (Parquet, agregado por dia, idempotente; o conector da fonte real é local e não é versionado)
- [x] **Etapa 2** — Limpeza: calendário contínuo, zero × desconhecido, outliers marcados, contratos de dados
- [x] **Etapa 3** — Features: pares (corte, alvo), níveis até o corte, calendário do alvo, baseline média 7d
- [x] **Etapa 4** — Validação walk-forward: um fold por mês, treino congelado no fim do mês anterior
- [x] **Etapa 5 (v1)** — Modelos: baseline média 7d × XGBoost com alvo relativo, erro do fechamento por dia de corte
- [ ] **Etapa 5 (v2)** — Mais modelos: SARIMA, Random Forest, LightGBM, CatBoost, Stacked LSTM
- [ ] **Etapa 6** — Avaliação: métricas diárias e erro do fechamento do mês
- [ ] **Etapa 7** — Ablação e interpretação (SHAP)
- [ ] **Etapa 8** — Gerador de dados sintéticos e pipeline de ponta a ponta sobre ele

---

## 🛠️ Stack

Python 3.12 · pandas · scikit-learn · statsmodels · XGBoost · LightGBM · CatBoost · SHAP · TensorFlow/Keras
