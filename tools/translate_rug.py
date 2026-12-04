r"""
Перекладає розділ з англійського, а рід беруть з російського видання; російський текст моделі не показується.
Варіант rug5 (за замовчуванням, найкращий з перевірених):
  1. tools/dialogue_labels.py: рід мовця й співрозмовника для кожної репліки (за російським і англійським абзацами,
     чергування по всій розмові); лишаються лише мітки з поріг впевненості margin >= 2;
  2. переклад Lapa з позначкою [speaker: female; listener: male] перед кожною реплікою та правилами про рід усіх персонажів;
  3. tools/gender_fix.py: «я/ти + слово з родом» за мітками, ролі дівчат (баскетболістка, капітанка), лапки «…», імена за глосарієм.
Результат (не в data/translations): data/output/gender_exp/<книга>_ch<NN>_<варіант>.txt (готовий текст), *_raw.txt (до перевірки),
*_changes.txt (що змінила перевірка) і *_review.txt (англійський | український абзаци для ручного огляду).

  python tools\translate_rug.py 2 3              # книга 2, розділ 3, rug5
  python tools\translate_rug.py 2 1 rug3         # старіші варіанти (rug2, rug3)
"""
import importlib.util
import json
import sys
from pathlib import Path

from audiobooks import gender as g
from audiobooks.books import load_book
from audiobooks.paths import DATA_DIR, OUTPUT_DIR
from audiobooks.speakers import load_notes
from audiobooks.translate import lapa
from dialogue_labels import confident, label_turns
from gender_fix import fix_paragraph, normalize
from ru_speaker_gender import propagate_genders

TOOLS = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gx = _load("gender_experiment")
STEMS = {"1": "Monogatari Series v01 - BAKEMONOGATARI Part 1 [Vertical] [LuCaZ]",
         "2": "Monogatari Series v02 - BAKEMONOGATARI Part 2 [Vertical] [LuCaZ]"}
ALIGN = {"1": "ru_align.json", "2": "ru_align_v2.json",
         "Monogatari Series v03 - BAKEMONOGATARI Part 3 [Vertical] [LuCaZ]": "ru_align_v3.json"}  # ключ: номер книги або повна назва
NAMES = {"Araragi": "masc", "Oshino": "masc", "Hanekawa": "femn", "Senjogahara": "femn", "Hachikuji": "femn", "Kanbaru": "femn",
         "Sengoku": "femn", "Karen": "femn", "Tsukihi": "femn", "Shinobu": "femn"}
RUG5_RULE = _load("gender_exp2").RUG4_RULE


def book_context(book: str, ru_align_path: Path | None = None) -> dict:
    """Усе, що не залежить від розділу: нотатки, глосарій, рід персонажів, промпт, російське вирівнювання (необов'язкове).

    book: "1" | "2" або повна назва книги без розширення (тоді вирівнювання береться з ru_align_path; без нього мітки роду
    за російським виданням не використовуються, а рід моделі підказують лише правила й cast у промпті).
    """
    stem = STEMS.get(book, book)
    try:
        notes = load_notes(stem)
    except SystemExit:  # нова книга без нотаток: персонажів немає, рід модель визначає з контексту
        notes = {"cast": {}}
    genders = g.cast_genders(notes["cast"])
    name = ALIGN.get(book) or ALIGN.get(stem)
    align = ru_align_path or (DATA_DIR / "gender_eval" / name if name else None)
    ru_all = json.loads(align.read_text(encoding="utf-8")) if align and Path(align).exists() else {}
    cast = ", ".join(f"{k} ({'male' if genders[k] == 'masc' else 'female'})" for k in notes["cast"] if genders.get(k))
    prompt = lapa.PROMPT.replace("Output only the translation.", "Output only the translation." + RUG5_RULE.format(cast=cast or "none listed, infer gender from the context"))
    return {"stem": stem, "notes": notes, "genders": genders, "ru_all": ru_all, "prompt": prompt,
            "glossary": lapa.load_glossary(stem + ".epub")}


def prepare_chapter(ctx: dict, n: int) -> dict:
    """Абзаци оригіналу, мітки роду мовців і тег кожного абзацу для розділу n."""
    title, text = load_book(ctx["stem"] + ".epub")[n - 1]
    en = [l for l in text.splitlines() if l.strip()]
    ru = ctx["ru_all"].get(str(n))
    labels = {}
    if ru:
        labels = confident(label_turns(en, ru, NAMES))  # лише переконливі мітки: хибні гірші за відсутні
    else:
        print(f"  Увага: немає російського вирівнювання для розділу {n}; мітки роду не використовуються.")
    word = {"masc": "male", "femn": "female"}
    tags = [f"[speaker: {word[labels[i]['speaker']]}; listener: {word[labels[i]['addressee']]}]" if i in labels else ""
            for i in range(len(en))]
    return {"n": n, "title": title, "en": en, "labels": labels, "tags": tags}


def translate_prepared(server, ctx: dict, prep: dict, variant: str = "rug5") -> list[str]:
    """Сирий переклад Lapa (мітки з тексту прибрано); кеш по групах абзаців лежить у data/cache/gender_exp/<variant>."""
    uk, _ = gx.translate_window(server, variant, prep["en"], prep["tags"], ctx["glossary"], ctx["prompt"], (), ())
    return uk


def postprocess(prep: dict, uk: list[str]) -> tuple[list[str], list[str]]:
    """Програмна перевірка: імена, лапки, рід за мітками. Повертає (абзаци, журнал змін)."""
    final, log = [], []
    for i, t in enumerate(uk):
        t = normalize(t)
        l = prep["labels"].get(i, {})
        t, changes = fix_paragraph(t, l.get("speaker"), l.get("addressee"), i in prep["labels"])
        log += [f"[{i}] {old} → {new} ({who})" for old, new, who in changes]
        final.append(t)
    return final, log


def server_from_env() -> lapa.LlamaServer:
    import os
    return lapa.LlamaServer(ctx=int(os.environ.get("LAPA_CTX", 6144)), gpu_layers=int(os.environ.get("LAPA_GPU_LAYERS", 24)))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    book, n = sys.argv[1], int(sys.argv[2])
    variant = sys.argv[3] if len(sys.argv) > 3 else "rug5"
    if variant != "rug5":  # старіші експериментальні варіанти (rug2, rug3, …): лишилися як були
        return main_legacy(book, n, variant)
    ctx = book_context(book)
    prep = prepare_chapter(ctx, n)
    with server_from_env() as server:
        uk = translate_prepared(server, ctx, prep, variant)
    final, log = postprocess(prep, uk)
    out = OUTPUT_DIR / "gender_exp"
    stem_out = f"v{book}_ch{n:02d}_{variant}"
    nl = chr(10)
    (out / f"{stem_out}_raw.txt").write_text(nl.join(uk) + nl, encoding="utf-8")
    (out / f"{stem_out}.txt").write_text(nl.join(final) + nl, encoding="utf-8")
    (out / f"{stem_out}_changes.txt").write_text(nl.join(log) + nl, encoding="utf-8")
    review = [f"[{i}] {prep['tags'][i] or '(без позначки)'}{nl}EN: {prep['en'][i]}{nl}UK: {final[i]}{nl}" for i in range(len(prep["en"]))]
    (out / f"{stem_out}_review.txt").write_text(nl.join(review), encoding="utf-8")
    print(f"готово: {len(final)} абзаців, програмна перевірка змінила {len(log)} слів")


def main_legacy(book, n, variant):
    stem = STEMS[book]
    en = [l for l in load_book(stem + ".epub")[n - 1][1].splitlines() if l.strip()]
    ru = json.loads((DATA_DIR / "gender_eval" / ALIGN[book]).read_text(encoding="utf-8"))[str(n)]
    notes = load_notes(stem)
    genders = g.cast_genders(notes["cast"])
    glossary = lapa.load_glossary(stem + ".epub")
    labels = {}
    if variant == "rug5":
        labels = confident(label_turns(en, ru, NAMES))  # лише переконливі мітки: хибні гірші за відсутні
        word = {"masc": "male", "femn": "female"}
        tags = [f"[speaker: {word[labels[i]['speaker']]}; listener: {word[labels[i]['addressee']]}]" if i in labels else ""
                for i in range(len(en))]
        cast = ", ".join(f"{k} ({'male' if genders[k] == 'masc' else 'female'})" for k in notes["cast"] if genders.get(k))
        prompt = lapa.PROMPT.replace("Output only the translation.", "Output only the translation." + RUG5_RULE.format(cast=cast))
    else:
        alt = propagate_genders(en, ru)
        tags = [{"masc": "[speaker: male]", "femn": "[speaker: female]"}.get(alt.get(i), "") for i in range(len(en))]
        prompt = gx.prompt_for(variant, notes, genders)
    with lapa.LlamaServer(ctx=6144, gpu_layers=24) as server:
        uk, _ = gx.translate_window(server, variant, en, tags, glossary, prompt, (), ru if variant.startswith("ru") and variant != "rug5" else ())
    out = OUTPUT_DIR / "gender_exp"
    stem_out = f"v{book}_ch{n:02d}_{variant}"
    (out / f"{stem_out}_raw.txt").write_text("\n".join(uk) + "\n", encoding="utf-8")
    final, log = [], []
    for i, t in enumerate(uk):
        t = normalize(t)
        if variant == "rug5":
            l = labels.get(i, {})
            t, changes = fix_paragraph(t, l.get("speaker"), l.get("addressee"), i in labels)
            log += [f"[{i}] {old} → {new} ({who})" for old, new, who in changes]
        final.append(t)
    (out / f"{stem_out}.txt").write_text("\n".join(final) + "\n", encoding="utf-8")
    (out / f"{stem_out}_changes.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    review = [f"[{i}] {tags[i] or '(без позначки)'}\nEN: {en[i]}\nUK: {final[i]}\n" for i in range(len(en))]
    (out / f"{stem_out}_review.txt").write_text("\n".join(review), encoding="utf-8")
    print(f"готово: {len(final)} абзаців, програмна перевірка змінила {len(log)} слів")


if __name__ == "__main__":
    main()
