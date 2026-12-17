"""
Resultados (reports -> reports/resultados.png)

Junta num grafico so o que as etapas 5 e 6 mediram:

    esquerda: backtest de 13 meses (walk-forward), erro |%| medio do
              fechamento do mes em cada dia de corte
    direita:  dezembro em andamento, erro % do acumulado ate o ultimo dia
              conhecido, previsto em cada dia de corte

Os dois lados mostram so erro em %, nunca receita em reais.
Precisa ter rodado antes modelos.py e simulacao_mes.py.

Para rodar (da raiz do projeto):
    .venv/bin/python src/forecast/resultados.py
"""

import matplotlib.pyplot as plt
import pandas as pd

from modelos import REPORTS_DIR

COR_BASELINE = '#f47230'
COR_XGBOOST = '#257de0'
COR_TEXTO = '#191919'
COR_TEXTO_2 = '#666666'
COR_GRADE = '#e6e6e6'

NOMES = {
    'baseline_7d': 'Baseline (média 7 dias)',
    'xgboost': 'XGBoost',
}
CORES = {
    'baseline_7d': COR_BASELINE,
    'xgboost': COR_XGBOOST,
}


def carregar():
    """
    Le os resultados salvos pelas etapas 5 e 6.
    Retorna: (fechamentos do backtest, simulacao do mes corrente, nome do mes).
    """
    fechamentos = pd.read_csv(REPORTS_DIR / 'etapa5_fechamento.csv')
    arquivos = sorted(REPORTS_DIR.glob('simulacao_*.csv'))
    simulacao = pd.read_csv(arquivos[-1])
    mes = arquivos[-1].stem.replace('simulacao_', '')
    return fechamentos, simulacao, mes


def resumo_backtest(fechamentos):
    """
    Erro absoluto em % do fechamento, media e mediana dos folds por dia de corte.
    Retorna: (tabela da media, tabela da mediana), uma coluna por modelo.
    """
    fechamentos = fechamentos.copy()
    fechamentos['erro_abs_pct'] = fechamentos['erro_pct'].abs()
    media = fechamentos.pivot_table(index='dia_corte', columns='modelo', values='erro_abs_pct', aggfunc='mean')
    mediana = fechamentos.pivot_table(index='dia_corte', columns='modelo', values='erro_abs_pct', aggfunc='median')
    return media, mediana


def estilo(ax):
    """
    Deixa grade e eixos discretos para os dados aparecerem.
    Retorna: nada.
    """
    for lado in ['top', 'right', 'left']:
        ax.spines[lado].set_visible(False)
    ax.spines['bottom'].set_color(COR_TEXTO_2)
    ax.grid(axis='y', color=COR_GRADE, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=COR_TEXTO_2, length=0)


def linha(ax, x, y, modelo, ponta):
    """
    Desenha a serie de um modelo com o valor escrito numa ponta da linha
    ('inicio' ou 'fim').
    Retorna: nada.
    """
    cor = CORES[modelo]
    ax.plot(x, y, color=cor, linewidth=2, marker='o', markersize=5,
            markeredgecolor='white', markeredgewidth=1.5, label=NOMES[modelo])
    if ponta == 'inicio':
        posicao = 0
        deslocamento = (-8, 0)
        alinhamento = 'right'
    else:
        posicao = -1
        deslocamento = (8, 0)
        alinhamento = 'left'
    valor = y.iloc[posicao]
    ax.annotate(f'{valor:.0f}%', (x.iloc[posicao], valor), xytext=deslocamento,
                textcoords='offset points', va='center', ha=alinhamento, color=COR_TEXTO, fontsize=9)


def grafico_backtest(ax, media):
    """
    Painel da esquerda: erro medio do fechamento no walk-forward.
    Retorna: nada.
    """
    x = pd.Series(media.index)
    for modelo in ['baseline_7d', 'xgboost']:
        y = media[modelo].reset_index(drop=True)
        linha(ax, x, y, modelo, 'fim')

    estilo(ax)
    ax.set_xticks(x)
    ax.set_xlabel('dia de corte (0 = véspera do mês)', color=COR_TEXTO_2)
    ax.set_ylabel('erro do fechamento, |%| médio', color=COR_TEXTO_2)
    ax.set_ylim(0, None)
    ax.set_title('Backtest, 13 meses (nov/25 a nov/26)', loc='left', color=COR_TEXTO, fontsize=11)


def grafico_mes(ax, simulacao, mes):
    """
    Painel da direita: erro do acumulado do mes corrente em cada dia de corte.
    Positivo = previu acima do real.
    Retorna: nada.
    """
    x = simulacao['dia_corte']
    for modelo in ['baseline_7d', 'xgboost']:
        y = simulacao['erro_pct_' + modelo]
        # no fim as duas linhas chegam juntas no zero; o que conta a historia e o comeco do mes
        linha(ax, x, y, modelo, 'inicio')

    estilo(ax)
    ax.set_xlim(-1.2, None)
    ax.axhline(0, color=COR_TEXTO_2, linewidth=1)
    ax.set_xticks(x)
    ax.set_xlabel('dia de corte (0 = véspera do mês)', color=COR_TEXTO_2)
    ax.set_ylabel('erro do acumulado, % (+ = acima do real)', color=COR_TEXTO_2)
    titulo = f'Mês corrente ({mes}), acumulado até o último dia conhecido'
    ax.set_title(titulo, loc='left', color=COR_TEXTO, fontsize=11)


def main():
    fechamentos, simulacao, mes = carregar()
    media, mediana = resumo_backtest(fechamentos)

    fig, (esquerda, direita) = plt.subplots(1, 2, figsize=(13, 5))
    grafico_backtest(esquerda, media)
    grafico_mes(direita, simulacao, mes)

    esquerda.legend(frameon=False, loc='upper right', labelcolor=COR_TEXTO)
    fig.tight_layout()

    destino = REPORTS_DIR / 'resultados.png'
    fig.savefig(destino, dpi=150, facecolor='white')

    print('backtest: erro |%| do fechamento por dia de corte')
    tabela = pd.DataFrame()
    tabela['baseline_media'] = media['baseline_7d']
    tabela['xgboost_media'] = media['xgboost']
    tabela['baseline_mediana'] = mediana['baseline_7d']
    tabela['xgboost_mediana'] = mediana['xgboost']
    print(tabela.round(1).to_string())
    print()

    erro_base = simulacao['erro_pct_baseline_7d'].abs().mean()
    erro_xgb = simulacao['erro_pct_xgboost'].abs().mean()
    print(f'mes corrente ({mes}): erro |%| medio nos {len(simulacao)} cortes')
    print(f'  baseline {erro_base:.1f}  xgboost {erro_xgb:.1f}')
    print()
    print(f'grafico: {destino}')


if __name__ == '__main__':
    main()
