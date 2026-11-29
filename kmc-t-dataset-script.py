#!/usr/bin/env python3
"""
kmc-t-dataset-script.py — gera o dataset KMC-T (.jsonl) para treinar modelos de escrita
criativa de longo horizonte, a partir de um .zip com os dados em .txt.

USO (soltar o zip)
    python kmc-t-dataset-script.py
    -> arraste o .zip para a janela do terminal e aperte Enter. O dataset é gerado
       na mesma pasta do zip (<nome-do-zip>.jsonl).

    python kmc-t-dataset-script.py kmc-t-dataset.zip            # direto, sem perguntar
    python kmc-t-dataset-script.py kmc-t-dataset.zip -o saida.jsonl --prefix kmc-t

ESTRUTURA DO ZIP
    kmc-t-dataset/                 (pasta raiz opcional, qualquer nome)
        1-5/                       faixa de capítulos: 1, 1-5, 5-10, 10+ ...
            fanfic/                fanfic | original
                naruto/            gênero / universo (horror, naruto, ...)
                    normal/        nicho (normal, bimbo, fat, ...)
                        minha-obra/        a obra
                            ptbr/          idioma (ptbr, eng, esp)
                                prompt1.txt     output1.txt
                                prompt2.txt     output2.txt
                                ...
    Cada par prompt N + output N é o capítulo N da obra.
    Também vale separar em subpastas:  .../ptbr/prompt/1.txt  e  .../ptbr/output/1.txt

    Nomes aceitos (.txt ou .md, número em qualquer posição do nome):
        prompt N: prompt1, prompt_02, 3-prompt, input1, user1
        output N: output1, output_02, 3-output, response1, assistant1
    O capítulo N só entra se tiver prompt N e output N.

SCHEMA (um registro por linha, nesta ordem)
    id            kmc-t-0001  (uma obra = um id; obra em vários idiomas ganha -<idioma>)
    chapters      pasta da faixa de capítulos (ex.: "1-5")
    type          fanfic | original
    genre         gênero / universo
    niche         nicho
    work          nome da obra
    language      idioma
    num-chapters  capítulos completos (prompt + output) encontrados
    words         palavras de todos os capítulos somadas
    messages      [{"role": "user", "content": prompt1}, {"role": "assistant", "content": output1}, ...]

O zip é lido em memória (nada é extraído). Só usa a biblioteca padrão (Python 3.8+).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote, urlparse

FIELDS = ["id", "chapters", "type", "genre", "niche", "work", "language",
          "num-chapters", "words", "messages"]
EXTENSIONS = {".txt", ".md"}
PROMPT_WORDS = ("prompt", "input", "user", "entrada", "pergunta")
OUTPUT_WORDS = ("output", "response", "assistant", "saida", "saída", "resposta")
# faixa de capítulos: "1", "1-5", "5-10", "10+"
CHAPTERS_RE = re.compile(r"^(\d+)\s*(?:[-–_]\s*(\d+)|(\+))?$")
# chapters / type / genre / niche / work / language
LEVELS = 6


# --------------------------------------------------------------------------- #
# Entrada: caminho arrastado/colado
# --------------------------------------------------------------------------- #
def resolve_input(raw: str) -> Path:
    """Aceita caminho com aspas, espaços escapados (arrastar no terminal) ou file://."""
    s = raw.strip()
    if s.startswith("& "):  # PowerShell: & 'C:\pasta\arquivo.zip'
        s = s[2:].strip()
    if s.startswith("file://"):
        s = unquote(urlparse(s).path)
    unquoted = s[1:-1] if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'" else s
    candidates = [unquoted]
    if os.name != "nt":
        candidates.append(re.sub(r"\\(.)", r"\1", unquoted))  # 'meu\ arquivo.zip'
    for cand in candidates:
        p = Path(cand).expanduser()
        if p.is_file():
            return p
    sys.exit(f"Não encontrei o arquivo: {raw.strip()}")


# --------------------------------------------------------------------------- #
# Leitura do zip (em memória)
# --------------------------------------------------------------------------- #
def member_name(info: zipfile.ZipInfo) -> str:
    name = info.filename
    if not (info.flag_bits & 0x800):  # sem flag UTF-8 o Python assume cp437
        try:
            name = name.encode("cp437").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return name


def decode_text(data: bytes) -> str:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "")
    return text.strip()


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def role_of(name: str) -> str | None:
    """'prompt' | 'output' | None a partir do nome de um arquivo (sem extensão) ou pasta."""
    stem = name.lower()
    if any(w in stem for w in PROMPT_WORDS):
        return "prompt"
    if any(w in stem for w in OUTPUT_WORDS):
        return "output"
    return None


def locate(dirs: list[str]) -> tuple[tuple[str, ...], str | None] | str:
    """((chapters, type, genre, niche, work, language), papel da subpasta) ou o motivo."""
    start = next((i for i, d in enumerate(dirs) if CHAPTERS_RE.match(d)), None)
    if start is None:
        return "nenhuma pasta de faixa de capítulos (1, 1-5, 5-10, ...) no caminho"
    rest = dirs[start:]
    if len(rest) == LEVELS:
        return tuple(rest), None
    if len(rest) == LEVELS + 1 and role_of(rest[-1]):
        return tuple(rest[:LEVELS]), role_of(rest[-1])
    return (f"esperava capítulos/type/genre/niche/obra/idioma[/prompt|output], "
            f"achei {len(rest)} nível(is)")


def read_zip(zip_path: Path):
    """Agrupa os textos por obra+idioma: {chave: {"prompt": {n: texto}, "output": {n: texto}}}."""
    works: dict[tuple, dict[str, dict[int, str]]] = defaultdict(lambda: {"prompt": {}, "output": {}})
    notes: list[tuple[str, str]] = []
    ignored: list[tuple[str, str]] = []
    with zipfile.ZipFile(zip_path) as zf:
        infos = sorted(zf.infolist(), key=lambda i: natural_key(member_name(i)))
        for info in infos:
            if info.is_dir():
                continue
            name = member_name(info).replace("\\", "/")
            parts = [p.strip() for p in name.split("/") if p.strip() not in ("", ".")]
            if (not parts or ".." in parts or "__MACOSX" in parts
                    or any(p.startswith(".") for p in parts)):
                continue
            if Path(parts[-1]).suffix.lower() not in EXTENSIONS:
                continue
            where = locate(parts[:-1])
            if isinstance(where, str):
                ignored.append((name, where))
                continue
            key, dir_role = where
            stem = Path(parts[-1]).stem
            role = dir_role or role_of(stem)
            number = re.search(r"\d+", stem)
            if role is None:
                ignored.append((name, "nome não reconhecido (precisa de prompt ou output)"))
            elif number is None:
                ignored.append((name, "sem número do capítulo no nome"))
            else:
                n = int(number.group())
                text = decode_text(zf.read(info))
                label = "/".join(key[1:])
                if not text:
                    notes.append((label, f"{parts[-1]}: vazio, ignorado"))
                elif n in works[key][role]:
                    notes.append((label, f"{role} {n} repetido ({parts[-1]}), ignorado"))
                else:
                    works[key][role][n] = text
    return works, notes, ignored


# --------------------------------------------------------------------------- #
# Construção dos registros
# --------------------------------------------------------------------------- #
def chapters_sort_key(folder: str):
    m = CHAPTERS_RE.match(folder)
    return (int(m.group(1)), int(m.group(2)) if m.group(2) else 10**9) if m else (10**9, 0)


def in_range(folder: str, count: int) -> bool:
    m = CHAPTERS_RE.match(folder)
    lo = int(m.group(1))
    if m.group(3):  # "10+"
        return count >= lo
    hi = int(m.group(2)) if m.group(2) else lo
    return lo <= count <= hi


def build_records(works: dict, notes: list[tuple[str, str]]) -> list[dict]:
    records: list[dict] = []
    for key in sorted(works, key=lambda k: (chapters_sort_key(k[0]), [natural_key(x) for x in k[1:]])):
        chapters, type_, genre, niche, work, language = key
        label = "/".join(key[1:])
        prompts, outputs = works[key]["prompt"], works[key]["output"]
        for n in sorted(set(prompts) ^ set(outputs)):
            notes.append((label, f"capítulo {n}: falta o {'output' if n in prompts else 'prompt'}, ignorado"))
        numbers = sorted(set(prompts) & set(outputs))
        if not numbers:
            notes.append((label, "nenhum capítulo completo (prompt + output), obra ignorada"))
            continue
        gaps = sorted(set(range(numbers[0], numbers[-1] + 1)) - set(numbers))
        if gaps:
            notes.append((label, f"lacuna na sequência de capítulos: faltam {gaps}"))
        if not in_range(chapters, len(numbers)):
            notes.append((label, f"{len(numbers)} capítulo(s) não cabem na pasta '{chapters}'"))
        messages: list[dict] = []
        for n in numbers:
            messages.append({"role": "user", "content": prompts[n]})
            messages.append({"role": "assistant", "content": outputs[n]})
        records.append({
            "id": None, "chapters": chapters, "type": type_, "genre": genre, "niche": niche,
            "work": work, "language": language, "num-chapters": len(numbers),
            "words": sum(len(m["content"].split()) for m in messages), "messages": messages,
        })
    return records


def assign_ids(records: list[dict], prefix: str, start: int, width: int) -> None:
    """Uma obra = um id. Obra com mais de um idioma: o idioma entra no sufixo do id."""
    work_of = lambda r: (r["chapters"], r["type"], r["genre"], r["niche"], r["work"])
    langs: dict[tuple, int] = Counter(work_of(r) for r in records)
    numbers: dict[tuple, int] = {}
    for r in records:
        w = work_of(r)
        if w not in numbers:
            numbers[w] = start + len(numbers)
        r["id"] = f"{prefix}-{numbers[w]:0{width}d}" + (f"-{r['language']}" if langs[w] > 1 else "")


# --------------------------------------------------------------------------- #
# Saída
# --------------------------------------------------------------------------- #
def free_path(path: Path) -> Path:
    """Não sobrescreve: se já existe, usa nome-2.jsonl, nome-3.jsonl, ..."""
    if not path.exists():
        return path
    n = 2
    while path.with_name(f"{path.stem}-{n}{path.suffix}").exists():
        n += 1
    return path.with_name(f"{path.stem}-{n}{path.suffix}")


def generate(zip_path: Path, out: Path | None, prefix: str, start: int, width: int) -> None:
    print(f"📦 lendo {zip_path.name} …")
    try:
        works, notes, ignored = read_zip(zip_path)
    except zipfile.BadZipFile:
        sys.exit("Esse arquivo não é um .zip válido.")
    if not works:
        sys.exit("Nenhuma obra encontrada (.txt em capítulos/type/genre/niche/obra/idioma).")
    records = build_records(works, notes)
    if not records:
        sys.exit("Nenhuma obra com capítulo completo (prompt + output).")
    assign_ids(records, prefix, start, width)

    out = out or free_path(zip_path.with_suffix(".jsonl"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps({k: rec[k] for k in FIELDS}, ensure_ascii=False) + "\n")

    print(f"✔ {len(records)} registro(s) -> {out.resolve()}")
    print(f"  ids: {records[0]['id']} … {records[-1]['id']}")
    print(f"  {sum(r['num-chapters'] for r in records):,} capítulos, "
          f"{sum(r['words'] for r in records):,} palavras")
    for field in ("chapters", "type", "genre", "niche", "language"):
        counts = Counter(r[field] for r in records)
        print(f"  {field}: " + ", ".join(f"{k}={v}" for k, v in counts.most_common()))
    if ignored:
        print(f"⚠ {len(ignored)} arquivo(s) ignorado(s):")
        for name, reason in ignored:
            print(f"  - {name}: {reason}")
    if notes:
        print(f"⚠ {len(notes)} aviso(s):")
        for label, note in notes:
            print(f"  - {label}: {note}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Gera o dataset KMC-T (.jsonl) a partir de um .zip de obras.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("input", nargs="?", help=".zip dos dados (se omitido, o script pergunta)")
    ap.add_argument("-o", "--out", type=Path, default=None,
                    help="saída .jsonl (padrão: <nome-do-zip>.jsonl ao lado do zip)")
    ap.add_argument("--prefix", default="kmc-t", help="prefixo do id (padrão: kmc-t)")
    ap.add_argument("--start", type=int, default=1, help="número do primeiro id (padrão: 1)")
    ap.add_argument("--width", type=int, default=4, help="zeros à esquerda no id (padrão: 4)")
    args = ap.parse_args()

    interactive = not args.input
    raw_in = args.input
    if interactive:
        print("KMC-T • gerador de dataset (.jsonl)")
        try:
            raw_in = input("Arraste o .zip para cá e aperte Enter: ")
        except (EOFError, KeyboardInterrupt):
            sys.exit("\nNenhuma entrada informada.")
    try:
        generate(resolve_input(raw_in), args.out, args.prefix, args.start, args.width)
    finally:
        if interactive and os.name == "nt":  # janela aberta com duplo clique não fecha na hora
            try:
                input("\nEnter para sair…")
            except (EOFError, KeyboardInterrupt):
                pass


if __name__ == "__main__":
    main()
