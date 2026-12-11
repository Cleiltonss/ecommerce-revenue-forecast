"""Etapa 2 — Limpeza: data/raw → data/interim.

Entrada: um snapshot cru (uma linha por cliente × dia, só os dias que a fonte devolveu).
Saída:   a mesma série com calendário completo, faltantes resolvidos, tipos certos e eventos marcados.

Rodar da raiz:  .venv/bin/python src/forecast/limpeza.py
"""

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
RAW_DIR = RAIZ / "data" / "raw"
INTERIM_DIR = RAIZ / "data" / "interim"

CHAVE = ["cliente", "data"]
COLS_VENDAS = ["receita_aprovada", "pedidos_aprovados", "receita_pendente", "pedidos_pendentes"]
COLS_MIDIA = ["midia_total", "midia_facebook", "midia_google", "midia_tiktok"]
COLS_CONTAGEM = ["pedidos_aprovados", "pedidos_pendentes"]

JANELA_EVENTO = 28
LIMIAR_EVENTO = 3.0


def carregar_raw(caminho: Path) -> pd.DataFrame:
    df = pd.read_parquet(caminho)
    df = df.sort_values(CHAVE).reset_index(drop=True)
    return df


def validar_raw(df: pd.DataFrame) -> None:
    """Contrato da entrada. Falha cedo, com mensagem clara, se a fonte mudou."""
    faltando = set(CHAVE + COLS_VENDAS + COLS_MIDIA) - set(df.columns)
    assert not faltando, f"colunas faltando na raw: {faltando}"
    assert pd.api.types.is_datetime64_any_dtype(df['data']), "coluna data não é datetime"
    assert df.duplicated(subset=CHAVE).sum() == 0, "há (cliente, data) duplicado"
    assert (df[COLS_VENDAS + COLS_MIDIA] < 0).sum().sum() == 0, "tem valor negativo em vendas/mídia (impossível)"


def completar_calendario(g: pd.DataFrame) -> pd.DataFrame:
    """Um cliente. Transforma faltante IMPLÍCITO (linha ausente) em EXPLÍCITO (linha com NaN)."""
    # TODO: pd.date_range(min, max, freq="D") e reindex pela data.
    # TODO: lembrar de repor a coluna `cliente` nas linhas novas.
    ...


def cortar_inicio(g: pd.DataFrame) -> pd.DataFrame:
    """Um cliente. A série começa no t0: 1º dia em que a fonte registrou QUALQUER pedido."""
    # TODO: achar a 1ª data com receita_aprovada não nula (notna) e manter só daí em diante.
    ...


def preencher_vendas(g: pd.DataFrame) -> pd.DataFrame:
    """Um cliente, já cortado. Dia sem linha de pedido, DEPOIS do início, é venda zero de verdade."""
    # TODO: fillna(0) nas COLS_VENDAS.
    ...


def tratar_midia(g: pd.DataFrame) -> pd.DataFrame:
    """Um cliente. NaN de mídia tem dois significados — separar os dois."""
    # TODO: achar a 1ª data com midia_total não nulo (cobertura).
    # TODO: a partir dela, fillna(0) nas COLS_MIDIA.
    # TODO: criar a coluna booleana `midia_coberta` (True a partir da cobertura).
    ...


def marcar_eventos(g: pd.DataFrame) -> pd.DataFrame:
    """Um cliente. MARCA (não remove, não altera) dias muito acima do padrão recente."""
    # TODO: referencia = receita_aprovada.shift(1).rolling(JANELA_EVENTO, min_periods=7).median()
    # TODO: coluna booleana `evento` = receita_aprovada > LIMIAR_EVENTO * referencia
    # TODO (diagnóstico, opcional): coluna `ticket` = receita_aprovada / pedidos_aprovados,
    #       pra olhar depois se o pico foi de VOLUME (pedidos) ou de VALOR (ticket).
    ...


def ajustar_tipos(df: pd.DataFrame) -> pd.DataFrame:
    # TODO: COLS_CONTAGEM → "Int64"; `cliente` → "category".
    ...


def limpar_cliente(g: pd.DataFrame) -> pd.DataFrame:
    # TODO: encadear as funções acima (dica: g.pipe(f1).pipe(f2)...).
    ...


def limpar(df: pd.DataFrame) -> pd.DataFrame:
    """Função PURA: mesmo raw → mesmo interim. Não lê nem escreve arquivo."""
    # TODO: aplicar limpar_cliente em cada cliente (um loop + pd.concat é mais legível que groupby.apply).
    # TODO: ajustar_tipos no resultado e ordenar pela CHAVE.
    ...


def validar_interim(df: pd.DataFrame) -> None:
    """Contrato da saída."""
    # TODO: assert sem (cliente, data) duplicado.
    # TODO: assert de que, por cliente, as datas são contínuas (diff == 1 dia em todas as linhas).
    # TODO: assert de que COLS_VENDAS não têm nenhum NaN.
    # TODO: assert de que mídia só tem NaN onde midia_coberta é False.
    ...


def salvar_interim(df: pd.DataFrame, raw_path: Path) -> Path:
    # TODO: montar o nome a partir de raw_path.stem, salvar em INTERIM_DIR e devolver o caminho.
    ...


def main() -> None:
    # TODO: pegar o raw mais recente em RAW_DIR (sorted(glob("diario__*.parquet"))[-1]).
    # TODO: carregar → validar_raw → limpar → validar_interim → salvar_interim.
    # TODO: imprimir um resumo por cliente: período, nº de dias, dias de venda zero, dias com evento.
    ...


if __name__ == "__main__":
    main()
