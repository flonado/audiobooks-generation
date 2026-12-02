r"""
Чернетка глосарія й списку персонажів з тексту книги (для нової книги, яку ще не перекладали).

  python tools\make_glossary.py --book "<назва без .epub>" --out-dir draft
  python tools\make_glossary.py --book "<назва>" --no-lapa          # лише знайти кандидатів, без українських варіантів

Що робить:
  1. Знаходить у тексті власні назви: слова з великої літери, які не стоять на початку речення і не зустрічаються в тексті з малої (тобто це не звичайні слова).
     Відкидає рідкісні (менше --min-count разів). Ім'я з прізвищем («Tsubasa Hanekawa») береться як окремий запис, якщо трапляється разом.
  2. Рід визначає за займенниками he/his/him та she/her після імені (лише якщо голосів ≥3 і перевага ≥75%; інакше пусто).
  3. Український варіант просить у Lapa (транслітерація за звучанням з прикладом речення). Це чернетка, а не істина: перевірте написання вручну.
Вихід: <out-dir>/glossary.txt (рядки «English = Українське») і <out-dir>/characters.txt (рядки «Name: male|female»; без роду це рядки з «?»: допишіть або видаліть).
"""
import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(ROOT / "src"))

CAP = r"[A-Z][a-z’'ʼ]+(?:-[A-Za-z]+)?"
NAME_RE = re.compile(rf"\b({CAP}(?:\s+{CAP})?)\b")
SENT_START = re.compile(r"(?:^|[.!?…]\s+|[“\"«(\[─—–-]\s*)$")
MALE = re.compile(r"\b(he|his|him|himself)\b", re.I)
FEMALE = re.compile(r"\b(she|her|hers|herself)\b", re.I)
COMMON = {"January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December", "Monday", "Tuesday",
          "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Japanese", "English", "American", "Chinese", "Russian", "Russia", "Hawaiian", "Japan"}
STOP = {"I", "I'm", "I’m", "I'll", "I’ll", "I'd", "I’d", "I've", "I’ve", "Mr", "Mrs", "Ms", "Miss", "Dr", "Mister"}

PROMPT = """You are preparing a name glossary for a Ukrainian translation of a novel. Give the Ukrainian rendering of the proper name or term below.
Rules: transliterate names by sound using standard Ukrainian practice (Japanese names via Hepburn, e.g. Hitagi -> Хітаґі, Shinobu -> Шінобу); translate ordinary-word terms (places, objects, titles) naturally; keep it short.
Output only the Ukrainian rendering, nothing else.

Name or term: {term}
Example sentence: {context}
Ukrainian:"""


def candidates(paragraphs: list[str], min_count: int) -> dict[str, dict]:
    """{назва: {count, male, female, context}} для слів із великої літери всередині речення."""
    inside, lower = Counter(), Counter()
    votes = defaultdict(lambda: [0, 0])
    context = {}
    for p in paragraphs:
        for w in re.findall(r"\b[a-z][a-z’'ʼ]+\b", p):
            lower[w] += 1
        for m in NAME_RE.finditer(p):
            before = p[:m.start()]
            if SENT_START.search(before):
                continue
            name = re.sub(r"[’'ʼ]s$", "", m.group(1))
            if name in COMMON or name in STOP or name.split()[0] in STOP:
                continue
            inside[name] += 1
            context.setdefault(name, p if len(p) < 240 else p[max(0, m.start() - 110):m.end() + 110])
            tail = re.split(r"[.!?”\"»]| [A-Z][a-z]+ ", p[m.end():m.end() + 140])[0]  # лише до кінця речення або до наступного імені
            nxt = min(((x.start(), "m") for x in MALE.finditer(tail)), default=(999, ""))
            nxf = min(((x.start(), "f") for x in FEMALE.finditer(tail)), default=(999, ""))
            first = min(nxt, nxf)
            if first[0] < 999:
                votes[name][0 if first[1] == "m" else 1] += 1
    out = {}
    for name, n in inside.items():
        words = name.split()
        if n < min_count:
            continue
        if len(words) == 1 and lower[name.lower().split("-")[0]] >= max(2, n // 3):  # звичайне слово, яке просто траплялось з великої
            continue
        m, f = votes[name]
        out[name] = {"count": n, "male": m, "female": f, "context": context[name]}
    return out


def gender(v: dict) -> str:
    total = v["male"] + v["female"]
    if total < 3:
        return ""
    if v["male"] / total >= 0.75:
        return "male"
    if v["female"] / total >= 0.75:
        return "female"
    return ""


def drop_subsumed(cands: dict[str, dict]) -> dict[str, dict]:
    """«Tsubasa» і «Hanekawa» лишаємо окремо (ними й користуються), але повторні дублікати з суфіксами -san/-kun прибираємо."""
    return {k: v for k, v in cands.items() if not re.search(r"-(san|kun|chan|sama|senpai|sensei|dono)$", k, re.I) or v["count"] >= 10}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--book", required=True, help="назва книги в books/ без розширення (або з ним)")
    ap.add_argument("--out-dir", default="glossary_draft")
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--max", type=int, default=150, help="не більше стільки записів (найчастіші)")
    ap.add_argument("--no-lapa", action="store_true")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--gpu-layers", type=int, default=99)
    args = ap.parse_args()

    from audiobooks.books import load_book
    name = args.book if Path(args.book).suffix.lower() in (".epub", ".fb2", ".pdf") else args.book + ".epub"
    paragraphs = [l for _, text in load_book(name) for l in text.splitlines() if l.strip()]
    cands = drop_subsumed(candidates(paragraphs, args.min_count))
    ranked = sorted(cands.items(), key=lambda kv: -kv[1]["count"])[:args.max]
    print(f"Абзаців {len(paragraphs)}, кандидатів {len(cands)}; беремо {len(ranked)}.", flush=True)

    uk = {}
    if not args.no_lapa and ranked:
        from audiobooks.translate import lapa
        with lapa.LlamaServer(ctx=args.ctx, gpu_layers=args.gpu_layers) as server:
            for i, (term, v) in enumerate(ranked, 1):
                try:
                    out = server.complete(PROMPT.format(term=term, context=v["context"].replace("\n", " ")), max_tokens=40, temperature=0.1)
                except Exception as e:  # noqa: BLE001  один збій не повинен зупиняти чернетку
                    print(f"  {term}: {type(e).__name__}", flush=True)
                    continue
                out = out.strip().splitlines()[0].strip(" .\"'«»") if out.strip() else ""
                uk[term] = out
                if i % 20 == 0:
                    print(f"  {i}/{len(ranked)}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chars, gloss = [], []
    for term, v in ranked:
        g = gender(v)
        gloss.append(f"{term} = {uk.get(term, '')}")
        if g:
            chars.append(f"{term}: {g}  # he/his {v['male']}, she/her {v['female']}: перевірте")
        elif v["male"] + v["female"] >= 1 and " " not in term:
            chars.append(f"{term}: ?  # he/his {v['male']}, she/her {v['female']}")
    nl = chr(10)
    header_c = "# Персонажі: «Ім'я: male|female». Рядки з «?» допишіть (male або female) або видаліть. Імена повинні бути як в англійському тексті." + nl
    header_g = "# Глосарій: «English = Українське». Виправте написання, видаліть зайве, допишіть пропущене." + nl
    (out_dir / "characters.txt").write_text(header_c + nl.join(chars) + nl, encoding="utf-8")
    (out_dir / "glossary.txt").write_text(header_g + nl.join(gloss) + nl, encoding="utf-8")
    print(f"Записано {out_dir / 'glossary.txt'} ({len(gloss)}) і {out_dir / 'characters.txt'} ({len(chars)}).")


if __name__ == "__main__":
    main()
