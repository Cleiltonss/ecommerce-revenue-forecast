"""
Etapa 4 - validacao walk-forward (data/processed -> folds)

Para medir o erro do jeito que o modelo vai ser usado, volto no tempo:
treino so com o que se sabia ate o fim de um mes e testo no mes seguinte.
Depois ando um mes e repito. Cada repeticao e um fold.

    fold de mar/2026:
        treino = linhas com data_alvo <= 28/02/2026 (as duas lojas)
        teste  = linhas com data_alvo em marco, so da loja que quero prever

O filtro do treino e pela data_alvo porque e ela que diz quando a resposta
ficou conhecida. O corte de 28/02 preve marco inteiro: se o filtro fosse pela
data_corte, a receita de marco entraria no treino do fold de marco.

Para rodar (da raiz do projeto):
    .venv/bin/python src/forecast/validacao.py
"""

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
PROCESSED_DIR = RAIZ / 'data' / 'processed'

# a loja que a calculadora quer prever; a outra entra so no treino
CLIENTE_TESTE = 'cliente_alvo'

# antes de nov/2025 a loja alvo tem pouco historico (abriu em jul/2025)
PRIMEIRO_MES_TESTE = '2025-11'
# dez/2026 ainda nao terminou, entao e o mes a prever, nao a testar
ULTIMO_MES_TESTE = '2026-11'


def carregar_base():
    """
    Le a base de modelagem mais recente de data/processed.
    Retorna: (DataFrame da base, caminho do arquivo).
    """
    arquivos = sorted(PROCESSED_DIR.glob('base_modelo__*.parquet'))
    caminho = arquivos[-1]
    base = pd.read_parquet(caminho)
    return base, caminho


def montar_folds(base):
    """
    Cria um fold para cada mes de teste, do PRIMEIRO ao ULTIMO_MES_TESTE.
    O treino de cada fold para no ultimo dia do mes anterior ao teste.
    Retorna: lista de dicts com mes, fim_treino e os indices de treino e teste.
    """
    folds = []
    meses = pd.period_range(PRIMEIRO_MES_TESTE, ULTIMO_MES_TESTE, freq='M')
    mes_do_alvo = base['data_alvo'].dt.to_period('M')
    tem_alvo = base['alvo'].notna()
    eh_cliente_teste = base['cliente'] == CLIENTE_TESTE

    for mes in meses:
        # ultimo dia do mes anterior: tudo ate ele ja aconteceu
        fim_treino = mes.start_time - pd.Timedelta(days=1)

        no_treino = (base['data_alvo'] <= fim_treino) & tem_alvo
        no_teste = (mes_do_alvo == mes) & eh_cliente_teste & tem_alvo

        fold = {
            'mes': mes,
            'fim_treino': fim_treino,
            'treino': base.index[no_treino],
            'teste': base.index[no_teste],
        }
        folds.append(fold)

    return folds


def validar_folds(base, folds):
    """
    Confere as regras que impedem o treino de ver o mes do teste.
    Retorna: nada (so levanta erro se falhar).
    """
    for fold in folds:
        treino = base.loc[fold['treino']]
        teste = base.loc[fold['teste']]
        nome = str(fold['mes'])

        assert len(treino) > 0, f'{nome}: treino vazio'
        assert len(teste) > 0, f'{nome}: teste vazio'

        # a regra principal: nenhuma resposta do treino eh posterior ao fim do treino
        assert treino['data_alvo'].max() <= fold['fim_treino'], f'{nome}: treino ve o futuro'
        assert teste['data_alvo'].min() > fold['fim_treino'], f'{nome}: teste comeca antes do fim do treino'

        # a mesma linha nunca pode estar nos dois lados
        em_comum = fold['treino'].intersection(fold['teste'])
        assert len(em_comum) == 0, f'{nome}: linha no treino e no teste'


def main():
    base, caminho = carregar_base()
    folds = montar_folds(base)
    validar_folds(base, folds)

    print(f'base: {caminho.name} ({len(base)} linhas)')
    print(f'{len(folds)} folds, teste em {CLIENTE_TESTE}')
    print()
    print('mes      fim_treino  linhas_treino  linhas_teste')
    for fold in folds:
        mes = str(fold['mes'])
        fim = fold['fim_treino'].date()
        n_treino = len(fold['treino'])
        n_teste = len(fold['teste'])
        print(f'{mes}  {fim}  {n_treino:>13}  {n_teste:>12}')


if __name__ == '__main__':
    main()
