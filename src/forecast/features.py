"""
Etapa 3 - features (data/interim -> data/processed)

A previsao do mes e feita assim: no dia de corte (ontem) eu ja sei tudo que
aconteceu ate ali, e preciso prever cada dia que falta ate o fim do mes.
Entao cada linha da base e um par (dia de corte, dia alvo):

    cliente | data_corte | data_alvo | horizonte | features do corte | calendario do alvo | alvo

As features de nivel (medias de receita e midia) usam so dados ate o corte.
As de calendario sao do dia alvo, porque o calendario se conhece com antecedencia.

Para rodar (da raiz do projeto):
    .venv/bin/python src/forecast/features.py
"""

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
INTERIM_DIR = RAIZ / 'data' / 'interim'
PROCESSED_DIR = RAIZ / 'data' / 'processed'

# o mes mais longo tem 31 dias, entao nunca preciso prever mais longe que isso
HORIZONTE_MAX = 31

# nos primeiros dias a loja ainda esta nascendo e vende quase nada; comparar
# o ritmo de hoje com essa fase daria um crescimento enorme e sem sentido
DIAS_LANCAMENTO = 60

# feriados nacionais de data fixa (mes, dia). Carnaval, Sexta Santa e Corpus Christi
# mudam todo ano e ficaram de fora nessa primeira versao.
FERIADOS_FIXOS = [
    (1, 1),
    (4, 21),
    (5, 1),
    (9, 7),
    (10, 12),
    (11, 2),
    (11, 15),
    (11, 20),
    (12, 25),
]


def carregar_interim():
    """
    Le o arquivo limpo mais recente de data/interim.
    Retorna: (DataFrame limpo, caminho do arquivo).
    """
    arquivos = sorted(INTERIM_DIR.glob('diario_limpo__*.parquet'))
    caminho = arquivos[-1]
    df = pd.read_parquet(caminho)
    return df, caminho


def features_do_corte(g):
    """
    Calcula, para cada dia de um cliente, o que se sabia ao fim daquele dia.
    Esse dia vai ser usado como dia de corte, entao a linha dele pode entrar
    na conta (quando estou prevendo, o corte e ontem e ontem ja aconteceu).
    Retorna: DataFrame com cliente, data_corte e as features de nivel.
    """
    g = g.copy()
    receita = g['receita_aprovada']
    midia = g['midia_total']

    saida = pd.DataFrame()
    saida['cliente'] = g['cliente']
    saida['data_corte'] = g['data']

    saida['receita_ontem'] = receita
    saida['media_7d'] = receita.rolling(7, min_periods=7).mean()
    saida['media_28d'] = receita.rolling(28, min_periods=28).mean()

    # sem cobertura de midia a media fica NaN, e o modelo decide o que fazer com isso
    saida['midia_7d'] = midia.rolling(7, min_periods=7).mean()

    # crescimento contra o ano anterior: ritmo de agora / ritmo nos mesmos 28 dias de um ano antes.
    # mediana e nao media, para uma campanha em um dos anos nao distorcer a comparacao
    mediana_28d = receita.rolling(28, min_periods=28).median()
    # aqui o shift funciona porque o dia de corte sempre existe no interim (ja aconteceu)
    mediana_ano_passado = mediana_28d.shift(364)
    # mediana zero no ano passado (loja comecando) daria divisao por zero, entao vira NaN
    mediana_ano_passado = mediana_ano_passado.where(mediana_ano_passado > 0)

    # se a janela do ano passado comeca na fase de lancamento, a comparacao nao vale
    t0 = g['data'].min()
    # primeiro dia da janela de 28 dias do ano passado: 364 dias leva ao mesmo dia da semana, +27 volta ate o inicio
    inicio_janela_passada = g['data'] - pd.Timedelta(days=364 + 27)
    fora_do_lancamento = inicio_janela_passada >= t0 + pd.Timedelta(days=DIAS_LANCAMENTO)
    mediana_ano_passado = mediana_ano_passado.where(fora_do_lancamento)
    saida['crescimento_anual'] = mediana_28d / mediana_ano_passado
    return saida


def nivel_ano_passado(g):
    """
    Media de receita dos 7 dias que terminam 364 dias antes de cada data.
    364 = 52 semanas, entao cai no mesmo dia da semana do ano anterior.
    Como 364 e bem maior que o horizonte maximo, esse valor ja e conhecido no corte.
    Retorna: DataFrame com cliente, data_alvo e receita_ano_passado.
    """
    receita = g['receita_aprovada']
    media_7d = receita.rolling(7, min_periods=7).mean()

    # em vez de deslocar linhas, empurro a data 364 dias pra frente: assim o valor
    # chega tambem nos dias alvo que ainda nao aconteceram (os de previsao)
    saida = pd.DataFrame()
    saida['cliente'] = g['cliente']
    saida['data_alvo'] = g['data'] + pd.Timedelta(days=364)
    saida['receita_ano_passado'] = media_7d
    return saida


def montar_pares(cortes):
    """
    Para cada dia de corte, cria uma linha para cada dia que falta no mes.
    O mes que importa e o do dia seguinte ao corte: se o corte e o ultimo dia
    do mes, os alvos sao o mes seguinte inteiro.
    Retorna: DataFrame com uma linha por (cliente, data_corte, data_alvo).
    """
    partes = []
    for h in range(1, HORIZONTE_MAX + 1):
        parte = cortes.copy()
        parte['horizonte'] = h
        parte['data_alvo'] = parte['data_corte'] + pd.Timedelta(days=h)

        # so fica o alvo que esta no mesmo mes do dia seguinte ao corte
        amanha = parte['data_corte'] + pd.Timedelta(days=1)
        mesmo_mes = parte['data_alvo'].dt.to_period('M') == amanha.dt.to_period('M')
        parte = parte[mesmo_mes]
        partes.append(parte)

    pares = pd.concat(partes, ignore_index=True)
    return pares


def black_friday(ano):
    """
    A Black Friday e a sexta depois da quarta quinta-feira de novembro.
    Retorna: a data (Timestamp) da Black Friday daquele ano.
    """
    dias_novembro = pd.date_range(f'{ano}-11-01', f'{ano}-11-30', freq='D')
    quintas = dias_novembro[dias_novembro.day_of_week == 3]
    quarta_quinta = quintas[3]
    return quarta_quinta + pd.Timedelta(days=1)


def features_calendario(pares):
    """
    Cria as features de calendario do dia alvo. Todas sao conhecidas com
    antecedencia, entao podem entrar mesmo sendo do dia que estou prevendo.
    Retorna: DataFrame com as colunas de calendario adicionadas.
    """
    pares = pares.copy()
    alvo = pares['data_alvo']

    pares['dia_semana'] = alvo.dt.day_of_week
    pares['dia_mes'] = alvo.dt.day
    pares['mes'] = alvo.dt.month
    pares['dias_ate_fim_mes'] = alvo.dt.days_in_month - alvo.dt.day

    # semana da Black Friday: de 7 dias antes ate a Cyber Monday (3 dias depois)
    pares['semana_black'] = False
    for ano in alvo.dt.year.unique():
        bf = black_friday(ano)
        dentro = (alvo >= bf - pd.Timedelta(days=7)) & (alvo <= bf + pd.Timedelta(days=3))
        pares.loc[dentro, 'semana_black'] = True

    # quantos dias faltam pro Natal, limitado a 30 (fora de dezembro tanto faz)
    natal = pd.to_datetime(alvo.dt.year.astype(str) + '-12-25')
    dias_ate_natal = (natal - alvo).dt.days
    dias_ate_natal = dias_ate_natal.where(dias_ate_natal >= 0, 30)
    pares['dias_ate_natal'] = dias_ate_natal.clip(upper=30)

    pares['feriado'] = False
    for mes, dia in FERIADOS_FIXOS:
        e_feriado = (alvo.dt.month == mes) & (alvo.dt.day == dia)
        pares.loc[e_feriado, 'feriado'] = True
    return pares


def montar_base(df):
    """
    Monta a base de treino a partir do interim, cliente por cliente.
    A coluna alvo e a receita aprovada do dia alvo. Ela fica NaN quando o
    dia alvo ainda nao aconteceu (sao essas as linhas da previsao de verdade).
    Retorna: DataFrame com features e alvo de todos os clientes.
    """
    partes = []
    for cliente in sorted(df['cliente'].unique()):
        g = df[df['cliente'] == cliente]
        g = g.sort_values('data')
        g = g.reset_index(drop=True)

        cortes = features_do_corte(g)
        # sem 28 dias de historico nao tem nivel pra comparar, entao o corte nao entra
        cortes = cortes[cortes['media_28d'].notna()]

        pares = montar_pares(cortes)
        pares = features_calendario(pares)

        ano_passado = nivel_ano_passado(g)
        pares = pares.merge(ano_passado, on=['cliente', 'data_alvo'], how='left')

        # o alvo vem do proprio interim, pela data alvo
        alvo = g[['cliente', 'data', 'receita_aprovada']]
        alvo = alvo.rename(columns={'data': 'data_alvo', 'receita_aprovada': 'alvo'})
        pares = pares.merge(alvo, on=['cliente', 'data_alvo'], how='left')

        partes.append(pares)

    base = pd.concat(partes, ignore_index=True)
    base['cliente'] = base['cliente'].astype('category')
    base = base.sort_values(['cliente', 'data_corte', 'data_alvo'])
    base = base.reset_index(drop=True)
    return base


def validar_base(base, ultima_data):
    """
    Confere as regras que impedem leakage antes de salvar.
    Retorna: nada (so levanta erro se falhar).
    """
    distancia = (base['data_alvo'] - base['data_corte']).dt.days
    assert (distancia >= 1).all(), 'tem alvo no mesmo dia ou antes do corte'
    assert (distancia == base['horizonte']).all(), 'horizonte nao bate com as datas'
    assert (distancia <= HORIZONTE_MAX).all(), 'horizonte maior que um mes'

    duplicados = base.duplicated(subset=['cliente', 'data_corte', 'data_alvo']).sum()
    assert duplicados == 0, 'tem par (corte, alvo) duplicado'

    # alvo NaN so pode acontecer no futuro (depois do ultimo dia do interim)
    sem_alvo = base['alvo'].isna()
    no_passado = base['data_alvo'] <= ultima_data
    assert not (sem_alvo & no_passado).any(), 'alvo NaN em dia que ja aconteceu'


def salvar_base(base, interim_path):
    """
    Salva em data/processed com a data do snapshot de origem no nome.
    Retorna: o caminho do arquivo salvo.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    nome = interim_path.stem.replace('diario_limpo__', 'base_modelo__') + '.parquet'
    destino = PROCESSED_DIR / nome
    base.to_parquet(destino, index=False)
    return destino


def main():
    df, interim_path = carregar_interim()
    ultima_data = df['data'].max()

    base = montar_base(df)
    validar_base(base, ultima_data)
    destino = salvar_base(base, interim_path)

    print(f'interim: {interim_path.name} ({len(df)} dias)')
    print(f'base:    {destino.name} ({len(base)} linhas)')

    for cliente in base['cliente'].unique():
        b = base[base['cliente'] == cliente]
        com_alvo = b[b['alvo'].notna()]
        futuro = b[b['alvo'].isna()]

        # baseline: repetir a media dos ultimos 7 dias pra todo dia que falta
        erro = (com_alvo['alvo'] - com_alvo['media_7d']).abs()
        mae_baseline = erro.mean()

        print()
        print(f'{cliente}: {len(com_alvo)} pares com alvo, {len(futuro)} pares a prever')
        print(f'  cortes de {b["data_corte"].min().date()} a {b["data_corte"].max().date()}')
        print(f'  MAE diario do baseline (media 7d): R$ {mae_baseline:,.0f}')


if __name__ == '__main__':
    main()
