"""Remove comentários de estudo (marcados com 🎓) dos arquivos .py antes de um commit.

Uso:
    python tools/strip_study_comments.py            # mostra o que sairia (dry-run)
    python tools/strip_study_comments.py --apply    # aplica

Regras:
- Linha que é só comentário com 🎓  -> a linha inteira sai.
- Código com comentário 🎓 no fim  -> só o comentário sai, o código fica.
"""
import re
import sys
from pathlib import Path

MARK = "🎓"
ROOTS = [Path("src"), Path("tools"), Path("notebooks")]
SKIP = {Path("tools/strip_study_comments.py")}
INLINE = re.compile(r"\s*#[^\n]*" + MARK + r".*$")


def strip(text: str) -> str:
    out = []
    for line in text.splitlines(keepends=True):
        if MARK not in line:
            out.append(line)
            continue
        if line.lstrip().startswith("#"):
            continue  # comentário de linha inteira
        nl = "\n" if line.endswith("\n") else ""
        out.append(INLINE.sub("", line.rstrip("\n")) + nl)
    return "".join(out)


def main() -> None:
    apply = "--apply" in sys.argv
    for root in ROOTS:
        for path in root.rglob("*.py"):
            if path in SKIP:
                continue
            before = path.read_text(encoding="utf-8")
            after = strip(before)
            if before != after:
                removed = before.count(MARK)
                print(f"{'limpo' if apply else 'sairia'}: {path} ({removed} comentário(s) 🎓)")
                if apply:
                    path.write_text(after, encoding="utf-8")


if __name__ == "__main__":
    main()
