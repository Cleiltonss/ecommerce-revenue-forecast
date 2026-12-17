# Calculadora de Previsão de Receita para E-commerce

Estima **quanto um e-commerce vai fechar de receita no mês**, atualizada dia a dia (*nowcasting*):

```
fechamento previsto = receita realizada até ontem + soma da previsão de cada dia que falta no mês
```

Quanto mais o mês avança, mais a previsão se apoia no que já aconteceu e menos no modelo.

> **v1 encerrada.** Limpeza, features, validação, modelo e avaliação prontos. Veja o [roadmap](#roadmap).
>
> **Nenhum dado real de loja, cliente ou pedido é versionado aqui.**

---

## Objetivo

Responder, em qualquer dia do mês: *"se continuar nesse ritmo, quanto a loja fatura até o fim do mês, e com qual margem de erro?"*. E entender de onde vem a previsão: do próprio histórico de vendas ou de variáveis externas, como mídia e datas comerciais.

---

## Metodologia

Baseada no artigo Shaheryar, M. Z. et al. *A Machine Learning Framework: E-Commerce Retail Sales Forecasting with External Weather Features.* **Logistics** 2026, 10, 214 ([doi](https://doi.org/10.3390/logistics10090214)), que compara modelos de árvore e deep learning para prever receita diária. Este projeto segue a mesma linha e corrige pontos em que o artigo usa informação do futuro:

| No artigo | Neste projeto |
|---|---|
| Normalização ajustada antes de separar treino e teste | Toda transformação é ajustada só no treino |
| Faltantes preenchidos também "para trás" (`bfill`) | Só informação do passado |
| Validação cruzada comum | Walk-forward (treina no passado, testa no mês seguinte) |
| Variáveis do próprio dia previsto entre as features | Só entra o que se conhece no momento da previsão |
| Sem baseline | Toda comparação é feita contra uma regra simples |

---

## Pipeline

```
fonte ──► data/raw ──► data/interim ──► data/processed ──► modelo ──► avaliação
          cru          limpo            features           treino     erro do fechamento
```

### Etapa 2: limpeza (`src/forecast/limpeza.py`)

Deixa o dado verdadeiro, sem criar informação nova.

- **Calendário contínuo:** todo dia vira uma linha, mesmo sem venda.
- **Zero × desconhecido:** dia sem pedido depois da abertura da loja é venda zero; mídia antes do primeiro gasto registrado fica vazia (a fonte não cobria o período).
- **Outliers marcados, não removidos:** um pico pode ser campanha real. A regra compara o dia com a mediana dos 28 dias anteriores.
- **Contratos:** o pipeline para com mensagem clara se a fonte mudar de formato.

Achado: na loja mais nova, os "outliers" caíram quase todos nas primeiras semanas. A regra estava detectando a fase de lançamento, que se comporta diferente do resto.

### Etapa 3: features (`src/forecast/features.py`)

A previsão cobre todos os dias que faltam no mês, então cada linha da base é um par **(dia de corte, dia alvo)**. O corte é o último dia com dado conhecido. Um corte em 05/12 gera 26 linhas, uma para cada dia de 06/12 a 31/12.

| Grupo | Features | De quando |
|---|---|---|
| Nível | receita de ontem, médias de 7 e 28 dias, mídia dos últimos 7 dias | até o corte |
| Horizonte | distância entre corte e alvo (1 a 31) | |
| Calendário | dia da semana, dia do mês, mês, dias até o fim do mês, Black Friday, Natal, feriados | do dia alvo (conhecido com antecedência) |
| Ano anterior | receita no mesmo período do ano passado e crescimento anual | sempre conhecida |

A mídia do dia alvo não entra: no momento da previsão ainda não se sabe quanto vai ser gasto. Um contrato (`validar_base`) para o pipeline se algum alvo estiver no dia do corte ou antes dele.

### Etapa 4: validação walk-forward (`src/forecast/validacao.py`)

Simula o uso real: treina com tudo que se sabia até o fim de um mês e testa no mês seguinte. São 13 meses de teste (nov/2025 a nov/2026), cada um com seu modelo. O treino é filtrado pela data do **alvo**, para a receita do mês de teste nunca entrar no treino.

### Etapa 5: modelo (`src/forecast/modelos.py`)

| Modelo | Como prevê |
|---|---|
| Baseline | repete a média dos últimos 7 dias para todos os dias que faltam |
| XGBoost | prevê quanto cada dia vai vender em relação à média dos últimos 7 dias |

- **Por que XGBoost:** vai bem em dado de tabela, aceita valor vazio e treina rápido. Funciona com muitas árvores pequenas em sequência, cada uma corrigindo o erro das anteriores.
- **Por que prever uma razão:** árvore não prevê acima do maior valor que viu no treino, e as lojas têm escalas bem diferentes. Na razão elas ficam na mesma escala. A primeira versão dividia pela média de 28 dias e errava muito em dezembro, porque essa média ainda carregava a Black Friday.
- **Métrica principal:** erro percentual do fechamento do mês, medido com o corte no fim do mês anterior e nos dias 5, 10, 15, 20 e 25 (média e mediana dos 13 meses). Como apoio, o erro diário em reais (MAE).

**Resultado:** o XGBoost **não bate a baseline**. Ele só chega perto quando o mês inteiro ainda está por prever; do dia 5 em diante, a média dos últimos 7 dias erra menos. O resultado também oscila com a semente aleatória do modelo, sinal de que 2 lojas e 13 meses ainda são pouco para separar os dois. Próximos passos: mais lojas no treino, escolher parâmetros num período de validação separado e usar o modelo só no começo do mês.

### Etapa 6: teste no mês corrente (`src/forecast/simulacao_mes.py`)

Dezembro/2026 ainda não terminou, mas a primeira metade já aconteceu. Para cada dia de corte, de 30/11 a 14/12, o modelo é retreinado só com o que se sabia naquele dia, prevê o acumulado até o último dia conhecido (15/12) e o resultado é comparado com o real.

| Corte | Erro baseline | Erro XGBoost |
|---|---|---|
| 30/11 (dia 0) | +142% | +52% |
| 05/12 | +47% | +12% |
| 10/12 | +8% | +8% |
| 14/12 | +1% | 0% |
| **Média dos 15 cortes** | **50%** | **21%** |

Aqui o XGBoost ganha com folga. A Black Friday caiu em 27/11, então no começo de dezembro a média dos últimos 7 dias ainda carrega o pico e a baseline projeta o mês como se a Black Friday continuasse. O modelo já tem no treino um dezembro pós-Black Friday (o de 2025) e aprendeu que a venda cai. Em dezembro/2025, sem esse exemplo, ele errou tanto quanto a baseline. É um mês só, então isso mostra onde o modelo agrega, não que ele seja melhor em geral.

O gráfico com os dois resultados (backtest e mês corrente, só em %) sai de `src/forecast/resultados.py`, em `reports/resultados.png`.

Para rodar cada etapa, da raiz do projeto: `.venv/bin/python src/forecast/<arquivo>.py`.

---

## Estrutura

```
src/forecast/    código do pipeline
synthetic/       dados sintéticos (o único dado que pode ser versionado)
data/            raw, interim e processed (local, fora do git)
reports/         resultados da avaliação (local, fora do git)
tools/           hook de pre-commit e limpeza de anotações de estudo
```

**Proteção de dados:** o `.gitignore` ignora `data/`, `reports/`, `.env` e modelos treinados, e o hook `tools/hooks/pre-commit` bloqueia o commit de dado tabular fora de `synthetic/`, arquivo de ambiente ou modelo treinado, mesmo se adicionado à força. Para ativar:

```bash
cp tools/hooks/pre-commit .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
```

---

## Como rodar

Python 3.12. No macOS, o XGBoost precisa do OpenMP (`brew install libomp`).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env
```

---

## Roadmap

- [x] **Etapa 0** — Estrutura, ambiente e proteção de dados
- [x] **Etapa 1** — Ingestão: fonte → `data/raw` (Parquet, agregado por dia, idempotente; o conector da fonte real é local e não é versionado)
- [x] **Etapa 2** — Limpeza: calendário contínuo, zero × desconhecido, outliers marcados, contratos de dados
- [x] **Etapa 3** — Features: pares (corte, alvo), níveis até o corte, calendário do alvo, baseline média 7d
- [x] **Etapa 4** — Validação walk-forward: um fold por mês, treino congelado no fim do mês anterior
- [x] **Etapa 5** — Modelo: baseline média 7d × XGBoost com alvo relativo, erro do fechamento por dia de corte
- [x] **Etapa 6** — Avaliação: erro do fechamento por dia de corte no walk-forward e teste no mês corrente

Próximos passos (fora da v1): mais lojas no treino, escolha de parâmetros num período de validação separado, usar o modelo no começo do mês e a baseline no fim, ablação e SHAP, dados sintéticos para rodar o pipeline publicamente.

---

## Stack

Python 3.12 · pandas · scikit-learn · XGBoost
