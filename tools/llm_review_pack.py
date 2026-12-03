r"""
Готує запити до LLM (Gemini, ChatGPT, Claude…) для пошуку помилок у перекладі розділу: промпт + глосарій + персонажі + пронумеровані абзаци
EN / UK (/ RU) шматками. Кожен шматок це окремий текстовий файл, який можна вставити в чат або надіслати через API.

  python tools\llm_review_pack.py --print-prompt                          # показати шаблон промпта
  python tools\llm_review_pack.py --book 2 --chapter 13                   # data/output/llm_review/v2_ch13/…
  python tools\llm_review_pack.py --book 2 --chapter 13 --groups accuracy,grammar --chunk 25 --context 3
  python tools\llm_review_pack.py --book 2 --chapter 13 --uk мій_переклад.txt --ru   # власний переклад, з російським текстом

Номери абзаців починаються з 0 і збігаються з датасетом (id v2c13p007 = розділ 13, абзац 7), тож відповіді можна оцінити tools/score_review.py.
Що саме й навіщо давати моделі, див. prompts/HOW_TO_USE.md.
"""
import argparse
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ROOT / "src"))

GROUPS = {
    "accuracy": ["MEANING", "OMISSION", "ADDITION", "UNTRANSLATED"],
    "terminology": ["NAME_TERM"],
    "grammar": ["GENDER", "ADDRESS", "TENSE_ASPECT", "CASE_AGREEMENT"],
    "style": ["WORD_CHOICE", "FUNCTION_WORDS", "PHRASING", "INTERJECTION"],
    "format": ["TYPOGRAPHY"],
}
CLASS_TEXT = {
    "MEANING": "UK says something different from EN: wrong word sense, idiom, referent, negation, who-does-what, a misread sentence.",
    "OMISSION": "a meaningful word or clause of EN is missing in UK.",
    "ADDITION": "UK contains content that is not in EN: repeated words, an invented phrase, a label or a note.",
    "UNTRANSLATED": "English words, non-Ukrainian characters (e.g. Chinese), or a cut-off sentence left in UK.",
    "NAME_TERM": "a name, honorific or term differs from GLOSSARY, or is rendered inconsistently within the chunk.",
    "GENDER": "the gender ending of a word about a person contradicts that person's gender: «я» follows the SPEAKER, «ти» the LISTENER, third persons "
              "follow their own gender (past-tense verbs, adjectives, participles, role nouns like п’ятикласниця, relative pronouns). Use CAST and the tags; if unsure, do not report.",
    "ADDRESS": "«ти»/«ви» (and the matching verb and possessive forms) is wrong for the relationship; the default between peers and friends is «ти».",
    "TENSE_ASPECT": "verb tense, aspect or mood differs from EN or from the surrounding narration (present in past narration, wrong perfective/imperfective, gerund aspect).",
    "CASE_AGREEMENT": "wrong case, number, agreement, government or preposition (including inflection of names).",
    "WORD_CHOICE": "a word that is a calque or unnatural in Ukrainian where a clearly better word exists (not a mere synonym preference).",
    "FUNCTION_WORDS": "a conjunction, particle or pronoun that breaks the logic or sounds unnatural. Clear cases only.",
    "PHRASING": "a sentence a native editor would restructure: calqued word order, redundant subject pronoun («Я знаю…», «Ти хочеш…»), heavy chains. Clear cases only.",
    "INTERJECTION": "a sound word, interjection or hesitation rendered wrongly or transliterated.",
    "TYPOGRAPHY": "quotes must be «…» (nested „…“), apostrophe ’, interruption dash ─ without spaces.",
}

TEMPLATE = """You are a meticulous Ukrainian literary editor. You are checking a machine translation (English → Ukrainian) of a light novel.

INPUT
- GLOSSARY: fixed renderings of names and terms.
- CAST: characters and their gender. Dialogue paragraphs may carry a tag [speaker: female; listener: male] = gender of the speaker and of the person addressed.
- Numbered paragraphs, each with EN (source) and UK (translation under review){ru_line}. Paragraphs marked [context] are for reference only: do not review them.
- Register: characters are friends, classmates and siblings, so by default they use «ти». «Ви» only for strangers, much older people, teachers or deliberate formality.

TASK
Compare every UK paragraph with its EN paragraph sentence by sentence and find real errors in UK. Report an error only if you can point to the exact UK words and give a fix.
Do NOT report style preferences, acceptable synonyms, or anything that is correct Ukrainian that fits the source. Fix the minimal span; never rewrite a whole paragraph.

ERROR CLASSES
{classes}

OUTPUT
Return ONLY a JSON array (no prose, no code fence). One object per error:
{{"p": <paragraph number>, "class": "<CODE>", "uk": "<exact substring copied from the UK paragraph>", "fix": "<replacement for that substring>", "why": "<at most 12 words>", "sev": <1|2|3>}}
sev: 3 = changes the meaning or is plainly wrong; 2 = clearly ungrammatical or unnatural; 1 = minor. If there are no errors, return [].

{glossary}{cast}
{paragraphs}"""


def class_block(codes: list[str]) -> str:
    return "\n".join(f"{c}: {CLASS_TEXT[c]}" for c in codes)


def pick_classes(spec: str) -> list[str]:
    codes = []
    for part in spec.split(","):
        part = part.strip()
        codes += GROUPS.get(part.lower(), [part.upper()])
    return [c for c in dict.fromkeys(codes) if c in CLASS_TEXT]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--book", default="2")
    ap.add_argument("--chapter", type=int)
    ap.add_argument("--uk", help="файл з перекладом (абзаци по рядку); за замовчуванням data/output/gender_exp/v<book>_ch<NN>_rug5.txt")
    ap.add_argument("--groups", default="accuracy,terminology,grammar,style",
                    help="групи або коди класів через кому: accuracy, terminology, grammar, style, format (TYPOGRAPHY краще лишити коду)")
    ap.add_argument("--chunk", type=int, default=30, help="скільки абзаців перевіряти в одному запиті")
    ap.add_argument("--context", type=int, default=3, help="скільки попередніх абзаців додати як контекст (їх не перевіряють)")
    ap.add_argument("--ru", action="store_true", help="додати російський абзац (лише для визначення роду мовців; див. HOW_TO_USE.md)")
    ap.add_argument("--no-tags", action="store_true", help="не додавати мітки роду мовця/співрозмовника")
    ap.add_argument("--out")
    ap.add_argument("--print-prompt", action="store_true")
    args = ap.parse_args()
    codes = pick_classes(args.groups)
    if args.print_prompt or args.chapter is None:
        print(TEMPLATE.format(ru_line=" and RU (Russian edition, ONLY to tell the gender of speakers; never copy its wording)" if args.ru else "",
                              classes=class_block(codes), glossary="GLOSSARY:\n<name> -> <fixed rendering>\n\n", cast="CAST:\n<name>: male|female\n\n",
                              paragraphs="PARAGRAPHS:\n[12] [speaker: female; listener: male]\nEN: …\nUK: …\n"))
        return

    import translate_rug as tr
    ctx = tr.book_context(args.book)
    prep = tr.prepare_chapter(ctx, args.chapter)
    n = args.chapter
    uk_path = Path(args.uk) if args.uk else ROOT / "data" / "output" / "gender_exp" / f"v{args.book}_ch{n:02d}_rug5.txt"
    uk = [l for l in uk_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    en = prep["en"]
    if len(uk) == len(en) + 1:  # файл з виходу colab_translate.py: перший рядок це заголовок розділу
        uk = uk[1:]
    if len(uk) != len(en):
        raise SystemExit(f"Абзаців в оригіналі {len(en)}, у перекладі {len(uk)}: потрібне 1:1 вирівнювання.")
    ru = ctx["ru_all"].get(str(n)) if args.ru else None
    cast = {k: ("male" if ctx["genders"][k] == "masc" else "female") for k in ctx["notes"]["cast"] if ctx["genders"].get(k)}
    out_dir = Path(args.out) if args.out else ROOT / "data" / "output" / "llm_review" / f"v{args.book}_ch{n:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    def block(i: int, is_context: bool) -> str:
        head = f"[context {i}]" if is_context else f"[{i}]"
        if prep["tags"][i] and not args.no_tags:
            head += " " + prep["tags"][i]
        lines = [head, f"EN: {en[i]}", f"UK: {uk[i]}"]
        if ru:
            lines.append(f"RU: {ru[i]}")
        return "\n".join(lines)

    manifest = []
    for part, start in enumerate(range(0, len(en), args.chunk), 1):
        end = min(start + args.chunk, len(en))
        body = "\n\n".join([block(i, True) for i in range(max(0, start - args.context), start)] + [block(i, False) for i in range(start, end)])
        text_en = " ".join(en[max(0, start - args.context):end])
        gl = {k: v for k, v in ctx["glossary"].items() if k.isascii() and re.search(rf"\b{re.escape(k)}\b", text_en)}
        names_in = {k: v for k, v in cast.items() if re.search(rf"\b{re.escape(k)}\b", text_en)}
        prompt = TEMPLATE.format(
            ru_line=" and RU (Russian edition, ONLY to tell the gender of speakers; never copy its wording)" if ru else "",
            classes=class_block(codes),
            glossary="GLOSSARY:\n" + "\n".join(f"{k} -> {v}" for k, v in gl.items()) + "\n\n" if gl else "",
            cast="CAST:\n" + "\n".join(f"{k}: {v}" for k, v in names_in.items()) + "\n\n" if names_in else "",
            paragraphs="PARAGRAPHS:\n" + body)
        f = out_dir / f"part{part:02d}.txt"
        f.write_text(prompt, encoding="utf-8")
        manifest.append({"file": f.name, "paragraphs": [start, end - 1], "chars": len(prompt)})
    (out_dir / "manifest.json").write_text(json.dumps({"book": args.book, "chapter": n, "classes": codes, "chunks": manifest}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(manifest)} запитів у {out_dir} (≈{sum(m['chars'] for m in manifest) // 3} токенів на вхід). Класи: {', '.join(codes)}")
    print("Відповіді моделі зберігайте як part01.json, part02.json… у тій самій теці й оцінюйте: python tools\\score_review.py --chapter", n, "--dir", out_dir)


if __name__ == "__main__":
    main()
