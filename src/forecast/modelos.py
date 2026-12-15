"""
Etapa 5 - modelos (data/processed -> reports)

Para cada fold da Etapa 4, treino o modelo so com o passado, preve cada dia
do mes de teste e somo tudo no fechamento:

    fechamento previsto = receita real ate o corte + soma das previsoes dos dias que faltam

Comparo dois jeitos de prever:
    baseline_7d: repete a media dos ultimos 7 dias para todos os dias que faltam
    xgboost:     o modelo desta v1

Como o XGBoost funciona
    Ele junta muitas arvores de decisao pequenas. Uma arvore e uma sequencia de
    perguntas de sim ou nao sobre as colunas ("o horizonte e maior que 10?",
    "o dia alvo e domingo?") que termina num valor previsto. No XGBoost as arvores
    sao feitas em sequencia: cada nova arvore tenta corrigir o erro que as
    anteriores ainda deixam, e a previsao final e a soma de todas. Isso se chama
    gradient boosting.

Por que escolhi o XGBoost para a v1
    - Funciona bem em dado de tabela, que e o formato da base (uma linha por par corte x alvo).
    - Aceita valor vazio sem eu preencher: receita_ano_passado e crescimento_anual
      ficam vazios na maior parte das linhas, porque as lojas tem menos de 2 anos.
    - E rapido: treina 13 vezes (um modelo por fold) em segundos.
    - E um dos modelos usados no artigo de referencia, entao da pra comparar.
    A v1 tem so ele para eu entender bem um modelo antes de comparar varios.

O que aconteceu no caminho
    1. Arvore nao extrapola: nunca preve acima do maior valor que viu no treino.
       A loja alvo vende umas 4 vezes mais que a de treino, entao prever em reais
       nao funcionaria. O modelo preve uma razao e eu multiplico de volta.
    2. Primeiro dividi pela media_28d. O XGBoost perdeu da baseline em todos os
       dias de corte. Motivo: no fim de novembro e em dezembro essa media ainda
       carrega a Black Friday, o nivel fica inflado e a previsao vai muito pra cima.
    3. Troquei para media_7d, que sai do pico em uma semana. Como a baseline e
       exatamente a media_7d, razao 1 e a propria baseline: o modelo so aprende
       a correcao (dia da semana, fim de mes, Black Friday).
    4. Resultado: nessa v1 o XGBoost nao bate a baseline. Ele so chega perto
       no corte do dia 0, quando o mes inteiro ainda e previsao. Do dia 5 em
       diante a baseline erra menos o fechamento.
    5. O resultado muda com a semente aleatoria (o sorteio de linhas e colunas
       que cada arvore usa): com 5 sementes, o erro no dia 0 foi de 28% a 34%.
       Com 13 meses de teste e 2 lojas, a diferenca entre modelos ainda e pequena
       perto dessa oscilacao. Tirar o sorteio deixou pior (44% no dia 0).
    6. Ressalva: escolhi a media_7d depois de ver o erro nesses mesmos folds,
       entao o numero do modelo esta um pouco otimista.

Para rodar (da raiz do projeto):
    .venv/bin/python src/forecast/modelos.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from validacao import CLIENTE_TESTE, carregar_base, montar_folds, validar_folds

RAIZ = Path(__file__).resolve().parents[2]
INTERIM_DIR = RAIZ / 'data' / 'interim'
REPORTS_DIR = RAIZ / 'reports'

MODELOS = ['baseline_7d', 'xgboost']

# dias do mes em que olho o erro do fechamento (0 = corte no ultimo dia do mes anterior)
DIAS_DE_CORTE = [0, 5, 10, 15, 20, 25]

# o nivel em reais fica de fora: so entram as razoes e o calendario
FEATURES = [
    'ontem_rel',
    'media_28d_rel',
    'midia_7d_rel',
    'ano_passado_rel',
    'crescimento_anual',
    'horizonte',
    'dia_semana',
    'dia_mes',
    'mes',
    'dias_ate_fim_mes',
    'semana_black',
    'dias_ate_natal',
    'feriado',
]

# fixos e iguais em todos os folds, sem tuning nessa versao
PARAMS_XGB = {
    'n_estimators': 300,
    'learning_rate': 0.05,
    'max_depth': 4,
    'min_child_weight': 50,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42,
}


def carregar_interim():
    """
    Le o arquivo limpo mais recente de data/interim (receita real por dia).
    Retorna: DataFrame com cliente, data e receita_aprovada.
    """
    arquivos = sorted(INTERIM_DIR.glob('diario_limpo__*.parquet'))
    df = pd.read_parquet(arquivos[-1])
    df = df[['cliente', 'data', 'receita_aprovada']]
    return df


def features_relativas(base):
    """
    Divide as features de nivel e o alvo pela media_7d, para as duas lojas
    ficarem na mesma escala.
    Retorna: copia da base com as colunas _rel e alvo_rel.
    """
    base = base.copy()
    nivel = base['media_7d']

    base['ontem_rel'] = base['receita_ontem'] / nivel
    base['media_28d_rel'] = base['media_28d'] / nivel
    base['midia_7d_rel'] = base['midia_7d'] / nivel
    base['ano_passado_rel'] = base['receita_ano_passado'] / nivel
    base['alvo_rel'] = base['alvo'] / nivel
    return base


def matriz(tabela):
    """
    Separa as colunas de entrada do modelo.
    Retorna: DataFrame so com FEATURES, tudo em numero (True/False vira 1/0).
    """
    x = tabela[FEATURES]
    x = x.astype(float)
    return x


def prever_fold(base, fold):
    """
    Treina o XGBoost no treino do fold e preve o teste com os dois jeitos.
    Retorna: DataFrame do teste com prev_baseline_7d e prev_xgboost (em reais).
    """
    treino = base.loc[fold['treino']]
    teste = base.loc[fold['teste']].copy()

    modelo = xgb.XGBRegressor(**PARAMS_XGB)
    modelo.fit(matriz(treino), treino['alvo_rel'])

    teste['prev_baseline_7d'] = teste['media_7d']

    # o modelo devolve a razao; multiplico pela media_7d para voltar a reais
    razao = modelo.predict(matriz(teste))
    # receita nao fica negativa
    razao = np.clip(razao, 0, None)
    teste['prev_xgboost'] = razao * teste['media_7d']

    teste['fold'] = str(fold['mes'])
    return teste


def erro_fechamento(previsoes, interim, mes):
    """
    Para cada dia de DIAS_DE_CORTE, monta o fechamento previsto do mes
    e compara com o real.
    Retorna: DataFrame com uma linha por (dia de corte, modelo).
    """
    real = interim[interim['cliente'] == CLIENTE_TESTE]
    real = real[real['data'].dt.to_period('M') == mes]
    total_real = real['receita_aprovada'].sum()

    linhas = []
    for dia in DIAS_DE_CORTE:
        # dia 0 e o ultimo dia do mes anterior
        data_corte = mes.start_time + pd.Timedelta(days=dia - 1)

        ja_aconteceu = real[real['data'] <= data_corte]
        realizado = ja_aconteceu['receita_aprovada'].sum()

        do_corte = previsoes[previsoes['data_corte'] == data_corte]

        for nome in MODELOS:
            previsto = realizado + do_corte['prev_' + nome].sum()
            erro_pct = (previsto - total_real) / total_real * 100
            linha = {
                'fold': str(mes),
                'dia_corte': dia,
                'modelo': nome,
                'fechamento_real': total_real,
                'fechamento_previsto': previsto,
                'erro_pct': erro_pct,
            }
            linhas.append(linha)

    return pd.DataFrame(linhas)


def erro_diario(previsoes):
    """
    MAE de cada dia previsto (em reais), por fold e modelo.
    Retorna: DataFrame com fold, modelo e mae.
    """
    linhas = []
    for fold, grupo in previsoes.groupby('fold'):
        for nome in MODELOS:
            erro = (grupo['prev_' + nome] - grupo['alvo']).abs()
            linha = {'fold': fold, 'modelo': nome, 'mae': erro.mean()}
            linhas.append(linha)
    return pd.DataFrame(linhas)


def main():
    base, caminho = carregar_base()
    folds = montar_folds(base)
    validar_folds(base, folds)

    base = features_relativas(base)
    interim = carregar_interim()

    todas_previsoes = []
    todos_fechamentos = []
    for fold in folds:
        previsoes = prever_fold(base, fold)
        fechamento = erro_fechamento(previsoes, interim, fold['mes'])
        todas_previsoes.append(previsoes)
        todos_fechamentos.append(fechamento)

    previsoes = pd.concat(todas_previsoes, ignore_index=True)
    fechamentos = pd.concat(todos_fechamentos, ignore_index=True)
    diario = erro_diario(previsoes)

    REPORTS_DIR.mkdir(exist_ok=True)
    fechamentos.to_csv(REPORTS_DIR / 'etapa5_fechamento.csv', index=False)
    diario.to_csv(REPORTS_DIR / 'etapa5_erro_diario.csv', index=False)

    print(f'base: {caminho.name}, {len(folds)} folds, teste em {CLIENTE_TESTE}')
    print()

    fechamentos['erro_abs_pct'] = fechamentos['erro_pct'].abs()

    media = fechamentos.pivot_table(index='dia_corte', columns='modelo', values='erro_abs_pct', aggfunc='mean')
    print('erro do fechamento do mes (|%|), media dos folds')
    print(media.round(1).to_string())
    print()

    # a mediana mostra o mes tipico, sem o peso dos meses de evento
    mediana = fechamentos.pivot_table(index='dia_corte', columns='modelo', values='erro_abs_pct', aggfunc='median')
    print('erro do fechamento do mes (|%|), mediana dos folds')
    print(mediana.round(1).to_string())
    print()

    mae = diario.pivot_table(index='fold', columns='modelo', values='mae')
    print('MAE diario (R$) por fold')
    print(mae.round(0).to_string())


if __name__ == '__main__':
    main()
