"""
Simulacao do mes corrente (data/processed -> reports)

O mes atual ainda nao terminou, mas uma parte dele ja aconteceu. Entao da
pra testar a calculadora nesse pedaco: volto para cada dia do mes, faco a
previsao so com o que se sabia naquele dia e comparo com o que de fato
aconteceu ate o ultimo dia conhecido.

    corte 05/12, ultimo dia conhecido 15/12:
        previsto ate 15/12 = receita real ate 05/12 + previsao de 06/12 a 15/12
        real ate 15/12     = receita real de 01/12 a 15/12

O modelo e retreinado a cada dia de corte, com as linhas cujo dia alvo ja
tinha acontecido no corte (o mesmo uso que a calculadora teria no dia a dia).
Junto vai a projecao do fechamento do mes inteiro feita em cada corte.

Para rodar (da raiz do projeto):
    .venv/bin/python src/forecast/simulacao_mes.py
"""

import numpy as np
import pandas as pd
import xgboost as xgb

from modelos import PARAMS_XGB, REPORTS_DIR, carregar_interim, features_relativas, matriz
from validacao import CLIENTE_TESTE, carregar_base


def prever_corte(base, data_corte):
    """
    Treina o XGBoost com o que se sabia ate o corte e preve os dias que faltam
    no mes da loja de teste.
    Retorna: DataFrame com data_alvo, prev_baseline_7d e prev_xgboost (em reais).
    """
    no_treino = (base['data_alvo'] <= data_corte) & base['alvo'].notna()
    treino = base[no_treino]

    eh_teste = (base['cliente'] == CLIENTE_TESTE) & (base['data_corte'] == data_corte)
    teste = base[eh_teste].copy()

    modelo = xgb.XGBRegressor(**PARAMS_XGB)
    modelo.fit(matriz(treino), treino['alvo_rel'])

    teste['prev_baseline_7d'] = teste['media_7d']

    razao = modelo.predict(matriz(teste))
    razao = np.clip(razao, 0, None)
    teste['prev_xgboost'] = razao * teste['media_7d']
    return teste[['data_alvo', 'prev_baseline_7d', 'prev_xgboost']]


def simular(base, interim):
    """
    Para cada dia de corte do mes (do ultimo dia do mes anterior ate a vespera
    do ultimo dia conhecido), compara o acumulado previsto com o real.
    Retorna: DataFrame com uma linha por dia de corte.
    """
    real = interim[interim['cliente'] == CLIENTE_TESTE]
    ultimo_dia = real['data'].max()
    mes = ultimo_dia.to_period('M')

    real = real[real['data'].dt.to_period('M') == mes]
    real_ate_hoje = real['receita_aprovada'].sum()

    primeiro_corte = mes.start_time - pd.Timedelta(days=1)
    cortes = pd.date_range(primeiro_corte, ultimo_dia - pd.Timedelta(days=1), freq='D')

    linhas = []
    for data_corte in cortes:
        previsoes = prever_corte(base, data_corte)

        ja_aconteceu = real[real['data'] <= data_corte]
        realizado = ja_aconteceu['receita_aprovada'].sum()

        ate_hoje = previsoes[previsoes['data_alvo'] <= ultimo_dia]

        linha = {
            'data_corte': data_corte.date(),
            'dia_corte': data_corte.day if data_corte >= mes.start_time else 0,
            'realizado_no_corte': realizado,
            'real_ate_ultimo_dia': real_ate_hoje,
        }
        for nome in ['baseline_7d', 'xgboost']:
            previsto = realizado + ate_hoje['prev_' + nome].sum()
            fechamento = realizado + previsoes['prev_' + nome].sum()
            linha['previsto_' + nome] = previsto
            linha['erro_pct_' + nome] = (previsto - real_ate_hoje) / real_ate_hoje * 100
            linha['fechamento_' + nome] = fechamento
        linhas.append(linha)

    return pd.DataFrame(linhas), ultimo_dia


def main():
    base, caminho = carregar_base()
    base = features_relativas(base)
    interim = carregar_interim()

    resultado, ultimo_dia = simular(base, interim)

    REPORTS_DIR.mkdir(exist_ok=True)
    nome = 'simulacao_' + ultimo_dia.strftime('%Y-%m') + '.csv'
    resultado.to_csv(REPORTS_DIR / nome, index=False)

    print(f'base: {caminho.name}, teste em {CLIENTE_TESTE}')
    print(f'real de {ultimo_dia:%m/%Y} ate {ultimo_dia:%d/%m}: R$ {resultado["real_ate_ultimo_dia"].iloc[0]:,.0f}')
    print()

    tabela = pd.DataFrame()
    tabela['corte'] = resultado['data_corte'].astype(str)
    tabela['realizado'] = (resultado['realizado_no_corte'] / 1000).round(0)
    tabela['prev_base_mil'] = (resultado['previsto_baseline_7d'] / 1000).round(0)
    tabela['erro_base_%'] = resultado['erro_pct_baseline_7d'].round(1)
    tabela['prev_xgb_mil'] = (resultado['previsto_xgboost'] / 1000).round(0)
    tabela['erro_xgb_%'] = resultado['erro_pct_xgboost'].round(1)
    tabela['fech_base_mil'] = (resultado['fechamento_baseline_7d'] / 1000).round(0)
    tabela['fech_xgb_mil'] = (resultado['fechamento_xgboost'] / 1000).round(0)
    print(f'acumulado ate {ultimo_dia:%d/%m} previsto em cada corte (R$ mil)')
    print(tabela.to_string(index=False))
    print()

    erro_base = resultado['erro_pct_baseline_7d'].abs().mean()
    erro_xgb = resultado['erro_pct_xgboost'].abs().mean()
    print(f'erro |%| medio nos {len(resultado)} cortes: baseline {erro_base:.1f}, xgboost {erro_xgb:.1f}')


if __name__ == '__main__':
    main()
