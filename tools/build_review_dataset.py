r"""
Збирає міні-датасет виправлень Lapa: для кожного абзацу другого тому «Моногатарі» — англійський оригінал, сирий переклад Lapa,
текст після програмної перевірки роду (gender_fix) і фінальний текст після огляду (data/translations), а також усі правки
між ними на рівні слів із автоматичною категорією.

  python tools\build_review_dataset.py            # → data/datasets/monogatari_v2_review/

Файли:
  examples.jsonl    по рядку на абзац (див. README.md у папці датасету)
  edits.jsonl       по рядку на правку (слово/фраза): before, after, категорія, контекст
  replacements.csv  зведення «було → стало» з кількістю повторів (для словників і правил)
  stats.json        підсумки
  README.md         опис полів, категорій і застережень (генерується)

Розділи 1-2 не входять: їх переклали ранішими варіантами пайплайна, сирого виходу Lapa для них немає.
"""
import csv
import difflib
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENDER_EXP = ROOT / "data" / "output" / "gender_exp"
TRANSLATIONS = sorted(glob.glob(str(ROOT / "data" / "translations" / "Monogatari_Series_v02*")))[0]
OUT = ROOT / "data" / "datasets" / "monogatari_v2_review"
GLOSSARY = ROOT / "configs" / "glossary" / "Monogatari Series v02 - BAKEMONOGATARI Part 2 [Vertical] [LuCaZ].yaml"

DEV_CHAPTERS = {7, 13}
# розділ 12: абзаци, які я свідомо не оглядав (романтичний/сексуальний зміст); лишені як у Lapa й у датасет не входять
CH12_UNREVIEWED = set(list(range(127, 197)) + [331] + list(range(333, 357)) + list(range(368, 375)) + list(range(382, 392))
                      + list(range(403, 444)) + list(range(457, 464)) + list(range(467, 493)) + [506, 519])
TOKEN = re.compile(r"[\w’'ʼ]+|[^\w\s]", re.U)
QUOTES = set("«»„“”\"'")
DASHES = set("─–—-")
GENDER_PAIRS = [("в", "ла"), ("вся", "лася"), ("вся", "лась"), ("ий", "а"), ("ий", "ою"), ("ій", "а"), ("ого", "ої"),
                ("ий", "а"), ("им", "ою"), ("ий", "ою"), ("лий", "ла"), ("ний", "на"), ("ий", "на"), ("в", "ло"),
                ("ик", "иця"), ("ник", "ниця"), ("ець", "ка"), ("ик", "ка")]


def norm_dash(text: str) -> str:
    """Канонічна форма лише для порівняння: усі довгі тире → «─» (у даних тексти лишаються як були)."""
    return text.replace(" – ", "─").replace("–", "─").replace("—", "─").replace(" ─ ", "─")


def lines(path) -> list[str]:
    return [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def parse_review(path) -> list[dict]:
    """Блоки «[i] мітка / EN: … / UK: …» → [{tag, en}]."""
    out = []
    for block in re.split(r"\n\n(?=\[\d+\] )", Path(path).read_text(encoding="utf-8").strip()):
        m = re.match(r"\[(\d+)\] (.*)\nEN: (.*)\nUK: ", block, re.S)
        out.append({"tag": "" if m.group(2) == "(без позначки)" else m.group(2), "en": m.group(3)})
    return out


def glossary_targets() -> set[str]:
    import yaml
    data = yaml.safe_load(GLOSSARY.read_text(encoding="utf-8")) or {}
    return {w for v in data.values() for w in str(v).split()}


def categorize(before: list[str], after: list[str], names: set[str]) -> str:
    b, a = " ".join(before), " ".join(after)
    if not before:
        return "addition"
    if not after:
        return "removal"
    chars = set(b + a)
    if all(len(t) == 1 and not t.isalnum() for t in before + after):
        if chars <= QUOTES:
            return "quotes"
        if chars <= DASHES:
            return "dash"
        return "punctuation"
    if len(before) == 1 and len(after) == 1:
        x, y = before[0], after[0]
        if x.lower() == y.lower():
            return "case"
        if x[0].isupper() and (y in names or x in names):
            return "name_or_term"
        k = 0
        while k < min(len(x), len(y)) and x[k].lower() == y[k].lower():
            k += 1
        if k >= max(3, min(len(x), len(y)) - 4):
            sx, sy = x[k:].lower(), y[k:].lower()
            if any(sx.endswith(p) and sy.endswith(q) or sx.endswith(q) and sy.endswith(p) for p, q in GENDER_PAIRS):
                return "gender"
            return "inflection"
        return "lexical"
    return "phrase" if max(len(before), len(after)) >= 4 else "lexical"


def edits_between(old: str, new: str, names: set[str]) -> list[dict]:
    a, b = TOKEN.findall(old), TOKEN.findall(new)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        out.append({"op": op, "before": " ".join(a[i1:i2]), "after": " ".join(b[j1:j2]),
                    "category": categorize(a[i1:i2], b[j1:j2], names),
                    "context": " ".join(a[max(0, i1 - 4):i1]) + " [...] " + " ".join(a[i2:i2 + 4])})
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    names = glossary_targets()
    examples, edits = [], []
    stats = Counter()
    for n in range(3, 17):
        review = parse_review(GENDER_EXP / f"v2_ch{n:02d}_rug5_review.txt")
        raw = lines(GENDER_EXP / f"v2_ch{n:02d}_rug5_raw.txt")
        prog = lines(GENDER_EXP / f"v2_ch{n:02d}_rug5.txt")
        final_file = sorted(glob.glob(f"{TRANSLATIONS}/{n:02d}_*.txt"))[0]
        title, *final = lines(final_file)
        assert len(review) == len(raw) == len(prog) == len(final), (n, len(review), len(raw), len(prog), len(final))
        for i in range(len(final)):
            had_dash = bool(re.search(r"[–—]", raw[i]))
            r0, p0, f0 = norm_dash(raw[i]), norm_dash(prog[i]), norm_dash(final[i])
            changed = f0 != r0
            if n == 11 and not changed:
                reviewed = False          # у розділі 11 не збережено, які саме абзаци оглянуті: без правок не вважаємо перевіреними
            elif n == 12 and i in CH12_UNREVIEWED:
                reviewed = False
            else:
                reviewed = True
            if not reviewed:
                stats["excluded_unreviewed"] += 1
                continue
            auto = edits_between(r0, p0, names)
            human = edits_between(p0, f0, names)
            ratio = round(difflib.SequenceMatcher(None, r0, f0, autojunk=False).ratio(), 3)
            len_ratio = round(len(TOKEN.findall(f0)) / max(len(TOKEN.findall(r0)), 1), 2)
            hints = []
            if changed and len_ratio >= 1.2:
                hints.append("lapa_omitted_content")   # фінал помітно довший: Lapa пропустила частину оригіналу
            if changed and len_ratio <= 0.8:
                hints.append("lapa_added_content")     # фінал коротший: Lapa додала зайве
            if changed and ratio < 0.5:
                hints.append("rewritten")              # майже повний перепис
            examples.append({
                "id": f"v2c{n:02d}p{i:03d}", "chapter": n, "chapter_title": title, "paragraph": i,
                "split": "dev" if n in DEV_CHAPTERS else "train",
                "tag": review[i]["tag"], "en": review[i]["en"], "lapa_raw": raw[i], "after_program": prog[i], "final": final[i],
                "changed": changed, "similarity": ratio, "len_ratio": len_ratio, "hints": hints, "dash_variants_in_raw": had_dash,
                "auto_edits": len(auto), "review_edits": len(human),
                "categories": sorted({e["category"] for e in human}),
            })
            for stage, lst in (("auto", auto), ("review", human)):
                for e in lst:
                    edits.append({"id": f"v2c{n:02d}p{i:03d}", "stage": stage, **e})
    with open(OUT / "examples.jsonl", "w", encoding="utf-8") as f:
        for e in examples:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(OUT / "edits.jsonl", "w", encoding="utf-8") as f:
        for e in edits:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    rep = Counter((e["stage"], e["category"], e["before"], e["after"]) for e in edits)
    with open(OUT / "replacements.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "category", "before", "after", "count"])
        for (stage, cat, b, a), c in sorted(rep.items(), key=lambda kv: -kv[1]):
            w.writerow([stage, cat, b, a, c])
    review_edits = [e for e in edits if e["stage"] == "review"]
    by_cat = Counter(e["category"] for e in review_edits)
    summary = {
        "paragraphs": len(examples), "changed_by_review": sum(1 for e in examples if e["review_edits"]),
        "changed_overall": sum(e["changed"] for e in examples), "unchanged": sum(not e["changed"] for e in examples),
        "excluded_unreviewed": stats["excluded_unreviewed"], "auto_edits": sum(e["auto_edits"] for e in examples),
        "review_edits": len(review_edits), "review_edits_by_category": dict(by_cat.most_common()),
        "hints": dict(Counter(h for e in examples for h in e["hints"])),
        "train": sum(e["split"] == "train" for e in examples), "dev": sum(e["split"] == "dev" for e in examples),
        "per_chapter": {str(n): sum(1 for e in examples if e["chapter"] == n) for n in range(3, 17)},
    }
    (OUT / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_readme(summary, rep)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def write_readme(summary: dict, rep: Counter):
    def top(category, n=15, min_count=3):
        rows = [(b, a, c) for (st, cat, b, a), c in rep.most_common() if st == "review" and cat == category and c >= min_count]
        return NL.join(f"| {b} | {a} | {c} |" for b, a, c in rows[:n]) or "| | | |"

    NL = chr(10)
    cats = NL.join(f"| {k} | {v} |" for k, v in summary["review_edits_by_category"].items())
    text = f"""# Мінідатасет виправлень Lapa: «Моногатарі» том 2

Для навчання/оцінювання автоматичної «правки» українського перекладу. Джерело: англійський переклад Vertical
(`Monogatari Series v02 - BAKEMONOGATARI Part 2`), переклад англ. → укр. моделлю Lapa (`lapa-v0.1.2-instruct`, пайплайн rug5),
потім огляд і виправлення вручну (мною, Claude, під наглядом власника проєкту) абзац за абзацом з англійським оригіналом.

**Лише для особистого використання.** У датасеті текст захищеної авторським правом книги (оригінал і переклад). Тека `data/` у git
не потрапляє; не публікуйте датасет.

## Що в ньому

- розділи 3-16 (книга 2, «Suruga Monkey» 3-9, «Nadeko Snake» 10-16); розділів 1-2 тут немає: їх переклали ранішими варіантами
  пайплайна, сирого виходу Lapa для них не збережено;
- **{summary["paragraphs"]} абзаців**: {summary["unchanged"]} без жодних правок, {summary["changed_overall"]} змінено
  ({summary["changed_by_review"]} зі змінами під час огляду, решта лише програмним `gender_fix`);
- {summary["review_edits"]} правок на рівні слів/фраз після програмної перевірки та {summary["auto_edits"]} програмних;
- розбиття: `train` ({summary["train"]} абзаців) і `dev` ({summary["dev"]}: розділи 7 і 13) за розділами, щоб не було витоку
  між сусідніми абзацами.

## Застереження (важливо для навчання)

1. **Розділи 11 і 12 неповні.** Романтичні/сексуальні абзаци я не оглядав і не змінював (лишені як у Lapa); у датасет вони не
   входять ({summary["excluded_unreviewed"]} абзаців виключено). У розділі 12 виключено точно відомий список таких абзаців;
   у розділі 11 такий список не збережено, тож там залишено лише абзаци, які я змінив (без негативних прикладів).
2. **Це не «істина», а один рецензент.** Частина правок стилістична (`та → й`, `тому → тож`): це моя редакторська уподоба, а не помилка.
   Якщо метою є «лише помилки», фільтруйте за `category` і `hints` (див. нижче).
3. Огляд не був абсолютно повним навіть для «повних» розділів: невиявлені помилки Lapa в `final` можливі, тож «без правок» ≠ «ідеально».
4. Категорії правок автоматичні (евристика за різницею слів), вони грубі: `lexical` змішує помилки перекладу зі стилем.
5. `lapa_raw` це дослівний вихід моделі. `after_program` додає програмні кроки `normalize` (імена за глосарієм, лапки «…»)
   та `gender_fix` (рід за мітками мовців). Правки `stage=auto` мають ту саму природу, що й майбутній «автоматичний виправник».

## Файли

| Файл | Зміст |
|---|---|
| `examples.jsonl` | один рядок на абзац |
| `edits.jsonl` | одна правка на рядок (слово/фраза): `stage` (`auto` = програма, `review` = огляд), `before`, `after`, `category`, `context` |
| `replacements.csv` | зведення `було → стало` з кількістю повторів (корисно для словників і правил) |
| `stats.json` | підсумки |

### Поля `examples.jsonl`

- `id`, `chapter`, `chapter_title`, `paragraph` (0-based), `split` (`train`/`dev`)
- `tag`: мітка роду для реплік `[speaker: female; listener: male]` (з російського видання; порожня, якщо невпевнено)
- `en`: англійський абзац; `lapa_raw`: сирий вихід Lapa; `after_program`: після `normalize` + `gender_fix`;
  `final`: після огляду (те, що в `data/translations`)
- `changed` (чи відрізняється `final` від `lapa_raw`, не рахуючи варіантів тире), `similarity` (0-1), `len_ratio` (довжина
  `final` до `lapa_raw` у токенах)
- `hints`: `lapa_omitted_content` (фінал довший ≥ 1,2×: Lapa пропустила частину оригіналу), `lapa_added_content` (фінал ≤ 0,8×: Lapa
  додала зайве), `rewritten` (схожість < 0,5)
- `auto_edits`, `review_edits`, `categories`

Підказка щодо тире: у `final` розділів 3-7 лишилися «–»/«—», у пізніших «─»; усі порівняння робляться з тире, зведеними до «─».

## Скільки й яких правок (етап огляду)

| категорія | правок |
|---|---|
{cats}

Підказки на рівні абзацу: {json.dumps(summary["hints"], ensure_ascii=False)}.

Категорії: `gender` (рід, закінчення за парами -в/-ла), `inflection` (інша форма того ж слова: відмінок, число, вид), `lexical`
(інше слово або коротка фраза), `phrase` (фраза з 4+ слів), `addition`/`removal` (слова додані/прибрані), `name_or_term` (ім'я/термін
з глосарію), `case`, `quotes`, `dash`, `punctuation`.

## Найчастіші заміни (етап огляду, не менше 3 повторів)

### Терміни та імена (`name_or_term`)

| було | стало | разів |
|---|---|---|
{top("name_or_term")}

### Рід (`gender`)

| було | стало | разів |
|---|---|---|
{top("gender")}

### Лексика (`lexical`)

| було | стало | разів |
|---|---|---|
{top("lexical", 40)}

## Відтворення

```
python toolsuild_review_dataset.py
```

Джерела: `data/output/gender_exp/v2_chNN_rug5{{,_raw,_review}}.txt` і `data/translations/Monogatari_Series_v02*/`.
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
