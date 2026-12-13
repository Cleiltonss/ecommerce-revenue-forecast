"""
Etapa 2 - limpeza dos dados (data/raw -> data/interim)

Entrada: o parquet cru, com uma linha por cliente e dia (so os dias que a fonte devolveu).
Saida: a mesma serie com todos os dias do calendario, os faltantes tratados,
os tipos certos e os dias fora do padrao marcados.

Para rodar (da raiz do projeto):
    .venv/bin/python src/forecast/limpeza.py
"""

from pathlib import Path

import pandas as pd

# pasta raiz do projeto: limpeza.py -> forecast -> src -> raiz
RAIZ = Path(__file__).resolve().parents[2]
RAW_DIR = RAIZ / 'data' / 'raw'
INTERIM_DIR = RAIZ / 'data' / 'interim'

CHAVE = ['cliente', 'data']
COLS_VENDAS = ['receita_aprovada', 'pedidos_aprovados', 'receita_pendente', 'pedidos_pendentes']
COLS_MIDIA = ['midia_total', 'midia_facebook', 'midia_google', 'midia_tiktok']
COLS_CONTAGEM = ['pedidos_aprovados', 'pedidos_pendentes']

# um dia vira "evento" se a receita passar de 3x a mediana dos 28 dias anteriores
JANELA_EVENTO = 28
LIMIAR_EVENTO = 3.0


def carregar_raw(caminho):
    """
    Le o parquet cru e ordena por cliente e data.
    Retorna: DataFrame com os dados crus.
    """
    df = pd.read_parquet(caminho)
    df = df.sort_values(CHAVE)
    df = df.reset_index(drop=True)
    return df


def validar_raw(df):
    """
    Confere se o dado cru veio no formato esperado. Se algo mudou na fonte,
    para aqui com uma mensagem clara em vez de seguir com dado errado.
    Retorna: nada (so levanta erro se falhar).
    """
    colunas_esperadas = CHAVE + COLS_VENDAS + COLS_MIDIA
    faltando = set(colunas_esperadas) - set(df.columns)
    assert not faltando, f'colunas faltando na raw: {faltando}'

    assert pd.api.types.is_datetime64_any_dtype(df['data']), 'coluna data nao e datetime'

    duplicados = df.duplicated(subset=CHAVE).sum()
    assert duplicados == 0, 'tem (cliente, data) duplicado'

    negativos = (df[COLS_VENDAS + COLS_MIDIA] < 0).sum().sum()
    assert negativos == 0, 'tem valor negativo em vendas ou midia'


def completar_calendario(g):
    """
    Recebe os dados de um cliente e cria uma linha para cada dia entre a
    primeira e a ultima data. Os dias que nao existiam entram com NaN.
    Retorna: DataFrame do cliente com o calendario completo.
    """
    nome_cliente = g['cliente'].iloc[0]

    # todos os dias, do primeiro ao ultimo registro desse cliente
    todos_os_dias = pd.date_range(g['data'].min(), g['data'].max(), freq='D', name='data')

    # coloca a data no indice e reindexa: dia que faltava vira linha com NaN
    g = g.set_index('data')
    g = g.reindex(todos_os_dias)
    g = g.reset_index()

    # nas linhas novas o cliente tambem veio NaN
    g['cliente'] = nome_cliente
    return g


def cortar_inicio(g):
    """
    Corta os dias antes do primeiro registro de venda (t0). Antes disso a
    loja ainda nao operava, entao nao faz sentido contar como venda zero.
    Retorna: DataFrame do cliente a partir do t0.
    """
    tem_venda = g['receita_aprovada'].notna()
    t0 = g.loc[tem_venda, 'data'].min()

    g = g[g['data'] >= t0] # Armazena true ou false em cada linha que é >= t0 => pega só as linhas de True
    g = g.reset_index(drop=True)
    return g


def preencher_vendas(g):
    """
    Depois do t0, dia sem registro de venda e venda zero mesmo.
    Retorna: DataFrame do cliente sem NaN nas colunas de venda.
    """
    g = g.copy() # evita de fazer mudanças no df original:  SettingWithCopyWarning
    g[COLS_VENDAS] = g[COLS_VENDAS].fillna(0)
    return g


def tratar_midia(g):
    """
    Separa os dois significados de NaN na midia:
    - antes do primeiro gasto maior que zero a fonte nao cobria, entao continua NaN
    - depois disso, NaN quer dizer que nao gastou naquele dia, entao vira 0
    Cria a coluna midia_coberta (True a partir do primeiro gasto).
    Retorna: DataFrame do cliente com a midia tratada.
    """
    g = g.copy()

    # gasto 0 nao serve como inicio: a integracao pode estar ligada sem os dados chegarem
    # (uma das lojas tinha 24 dias seguidos de gasto 0 logo no comeco, vendendo normal)
    tem_gasto = g['midia_total'] > 0
    inicio_midia = g.loc[tem_gasto, 'data'].min()
    g['midia_coberta'] = g['data'] >= inicio_midia # guarda nessa coluna nova midia_coberta valores True ou False mediante a desigualdade apresentada

    # so preenche com 0 as linhas do periodo coberto
    coberto = g['midia_coberta'] # também máscara de True ou False
    g.loc[coberto, COLS_MIDIA] = g.loc[coberto, COLS_MIDIA].fillna(0)
    return g


def marcar_eventos(g):
    """
    Marca os dias muito acima do padrao recente (campanha, lancamento, bug).
    So marca, nao apaga nem altera o valor.
    Cria as colunas evento (True/False) e ticket (receita / pedidos), que ajuda
    a ver se o pico foi de volume de pedidos ou de valor por pedido.
    Retorna: DataFrame do cliente com as duas colunas novas.
    """
    g = g.copy()
    receita = g['receita_aprovada']

    # receita dos dias anteriores (shift tira o proprio dia da conta)
    receita_ontem = receita.shift(1) # joga a receita uma linha atrás, para calcular a mediana a partir do dia atual

    # mediana dos 28 dias anteriores; com menos de 7 dias de historico fica NaN
    referencia = receita_ontem.rolling(JANELA_EVENTO, min_periods=7).median()

    g['evento'] = receita > LIMIAR_EVENTO * referencia # Registra os picos (detecção de outliers) sem precisar os deletar. Usei 3x aleatoriamente, vale seguir nela nessa v1

    # dia sem pedido da 0/0 = NaN, o que esta certo (nao existe ticket)
    g['ticket'] = receita / g['pedidos_aprovados'] # ticket médio por dia
    return g


def ajustar_tipos(df):
    """
    Pedidos vieram como float por causa dos NaN. Agora que foram preenchidos,
    voltam a ser inteiros. Cliente vira category.
    Retorna: DataFrame com os tipos corrigidos.
    """
    df = df.copy()
    for col in COLS_CONTAGEM:
        df[col] = df[col].round().astype('Int64')
    df['cliente'] = df['cliente'].astype('category')
    return df


def limpar_cliente(g):
    """
    Aplica as etapas de limpeza em um cliente, nessa ordem.
    Retorna: DataFrame do cliente limpo.
    """
    g = completar_calendario(g)
    g = cortar_inicio(g)
    g = preencher_vendas(g)
    g = tratar_midia(g)
    g = marcar_eventos(g)
    return g


def limpar(df):
    """
    Limpa cada cliente separadamente e junta tudo de novo.
    Nao le nem grava arquivo: o mesmo raw sempre gera o mesmo resultado.
    Retorna: DataFrame limpo com todos os clientes.
    """
    partes = []
    for cliente in sorted(df['cliente'].unique()):
        g = df[df['cliente'] == cliente]
        partes.append(limpar_cliente(g))

    resultado = pd.concat(partes, ignore_index=True)
    resultado = ajustar_tipos(resultado)
    resultado = resultado.sort_values(CHAVE)
    resultado = resultado.reset_index(drop=True)
    return resultado


def validar_interim(df):
    """
    Confere o resultado da limpeza antes de salvar.
    Retorna: nada (so levanta erro se falhar).
    """
    duplicados = df.duplicated(subset=CHAVE).sum()
    assert duplicados == 0, 'tem (cliente, data) duplicado'

    # dentro de cada cliente, a diferenca entre uma data e a anterior tem que ser 1 dia
    for cliente in df['cliente'].unique():
        datas = df.loc[df['cliente'] == cliente, 'data']
        saltos = datas.diff().dropna()
        assert (saltos == pd.Timedelta(days=1)).all(), f'buraco no calendario do {cliente}'

    nan_vendas = df[COLS_VENDAS].isna().sum().sum()
    assert nan_vendas == 0, 'sobrou NaN nas colunas de venda'

    # NaN de midia so pode existir antes da cobertura
    linha_com_nan_midia = df[COLS_MIDIA].isna().any(axis=1)
    nan_fora_do_lugar = linha_com_nan_midia & df['midia_coberta']
    assert not nan_fora_do_lugar.any(), 'NaN de midia dentro do periodo coberto'


def salvar_interim(df, raw_path):
    """
    Salva o resultado em data/interim com a mesma data do arquivo cru de origem
    (diario__2026-12-07 -> diario_limpo__2026-12-07).
    Retorna: o caminho do arquivo salvo.
    """
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    nome = raw_path.stem.replace('diario__', 'diario_limpo__') + '.parquet'
    destino = INTERIM_DIR / nome
    df.to_parquet(destino, index=False)
    return destino


def main():
    # pega o arquivo cru mais recente (o nome tem a data, entao ordenar resolve)
    arquivos = sorted(RAW_DIR.glob('diario__*.parquet'))
    raw_path = arquivos[-1]

    raw = carregar_raw(raw_path)
    validar_raw(raw)
    df = limpar(raw)
    validar_interim(df)
    destino = salvar_interim(df, raw_path)

    print(f'raw:     {raw_path.name} ({len(raw)} linhas)')
    print(f'interim: {destino.name} ({len(df)} linhas)')

    # resumo por cliente
    for cliente in df['cliente'].unique():
        g = df[df['cliente'] == cliente]
        inicio = g['data'].min().date()
        fim = g['data'].max().date()
        dias_venda_zero = (g['receita_aprovada'] == 0).sum()
        dias_evento = g['evento'].sum()
        dias_sem_midia = (~g['midia_coberta']).sum()

        print()
        print(f'{cliente}: {inicio} a {fim} ({len(g)} dias)')
        print(f'  dias com venda zero:       {dias_venda_zero}')
        print(f'  dias marcados como evento: {dias_evento}')
        print(f'  dias sem cobertura de midia: {dias_sem_midia}')


if __name__ == '__main__':
    main()
