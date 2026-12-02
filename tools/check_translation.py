r"""
Автоматична перевірка перекладу розділу на дефекти (не на якість мови: стиль і точність лишаються для ручного огляду).

Що ловить:
  помилка (error): порожній абзац, службова мітка [speaker: …], непереведений абзац, російські літери (ы э ъ ё), ієрогліфи й інші
    чужі писемності, зациклення (повтори слів і фраз), різка розбіжність довжини (пропуск або вигадка), незбалансовані «»,
    збіг із відомою помилкою Lapa з configs/known_errors.yaml (severity: error), іншу кількість абзаців, ніж в оригіналі;
  попередження (warn): незначна розбіжність довжини, англійські слова серед українських, репліка з тире замість «…», обірване
    закінчення, відсутність імені з глосарію, збіг із відомою помилкою (severity: warn).

  python tools\check_translation.py <англійський epub> <розділ> <файл перекладу.txt> [--glossary файл.yaml]

Файл перекладу: абзаци по рядку (перший рядок-назва, якщо передати --title-line).
Бібліотека: check_chapter(en, uk, glossary, known) → {"issues": {i: [Issue]}, "chapter": [Issue], "summary": {...}};
apply_known_fixes(uk, known) → (текст, список застосованих правил).
"""
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
KNOWN_ERRORS = ROOT / "configs" / "known_errors.yaml"

LATIN = re.compile(r"[A-Za-z]")
CYR = re.compile(r"[Ѐ-ӿ]")
RUSSIAN_ONLY = re.compile(r"[ыэъёЫЭЪЁ]")
FOREIGN_SCRIPT = re.compile(r"[぀-ヿ一-鿿가-힯Ͱ-Ͽ֐-׿؀-ۿ\U0001F300-\U0001FAFF]")
CRY = re.compile(r"^[\W_]*(?:[AaАаHhХхOoОоEeЕеUuУуIiІіWwВв]+[-─–—]*)+[\W_]*$")
WORD = re.compile(r"[\w’'ʼ]+", re.U)
OPEN_QUOTES = "«“\"„"
END_MARKS = ".?!…─»”\"—–:;)"

LEN_ERROR = (0.45, 2.4)     # uk/en за кількістю символів: за межами → помилка (пропуск або вигадка)
LEN_WARN = (0.62, 1.9)
MIN_LEN_CHECK = 50          # коротші абзаци за довжиною не перевіряємо


@dataclass
class Issue:
    code: str
    severity: str           # "error" | "warn"
    message: str

    def __str__(self):
        return f"{self.severity}:{self.code} {self.message}"


def load_known(path: Path = KNOWN_ERRORS) -> list[dict]:
    if not Path(path).exists():
        return []
    rules = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []
    for r in rules:
        r["_re"] = re.compile(r["pattern"], re.I if r.get("ignorecase") else 0)
    return rules


def apply_known_fixes(text: str, known: list[dict]) -> tuple[str, list[str]]:
    """Механічні виправлення для правил з auto: true. Повертає (текст, список застосованих patterns)."""
    applied = []
    for r in known:
        if r.get("auto") and "replace" in r and r["_re"].search(text):
            text = re.sub(r"\s{2,}", " ", r["_re"].sub(r["replace"], text)).strip()
            applied.append(r["pattern"])
    return text, applied


def _letters(text: str) -> int:
    return len(LATIN.findall(text)) + len(CYR.findall(text))


def _loop(text: str) -> str | None:
    words = [w.lower() for w in WORD.findall(text)]
    run = 1
    for a, b in zip(words, words[1:]):
        run = run + 1 if a == b and len(a) > 3 else 1   # «тук тук тук» і подібні вигуки не рахуємо
        if run >= 5:
            return f"слово «{a}» повторено {run}+ разів поспіль"
    if len(words) >= 12:
        grams = {}
        for i in range(len(words) - 3):
            g = " ".join(words[i:i + 4])
            grams[g] = grams.get(g, 0) + 1
        g, c = max(grams.items(), key=lambda kv: kv[1])
        if c >= 4:
            return f"фраза «{g}» повторена {c} рази"
    return None


def glossary_stems(glossary: dict[str, str]) -> dict[str, str]:
    """{англійське ім'я або термін з однієї лексеми: основа українського відповідника}."""
    stems = {}
    for en, uk in (glossary or {}).items():
        if " " in en.strip() or not en.isascii():
            continue
        word = str(uk).split()[-1]
        stems[en] = word[: max(len(word) - 2, 3)]
    return stems


def check_paragraph(en: str, uk: str, glossary: dict[str, str] | None = None, known: list[dict] | None = None,
                    stems: dict[str, str] | None = None) -> list[Issue]:
    out: list[Issue] = []
    err = lambda code, msg: out.append(Issue(code, "error", msg))
    warn = lambda code, msg: out.append(Issue(code, "warn", msg))
    uk_s = uk.strip()
    if not uk_s:
        err("empty", "порожній абзац")
        return out
    if re.search(r"\[\s*(speaker|listener)", uk_s, re.I):
        err("tag", "у тексті лишилася службова мітка [speaker/listener]")
    if RUSSIAN_ONLY.search(uk_s):
        err("russian", "російські літери: " + "".join(sorted(set(RUSSIAN_ONLY.findall(uk_s)))))
    if FOREIGN_SCRIPT.search(uk_s):
        err("script", "символи чужої писемності: " + "".join(sorted(set(FOREIGN_SCRIPT.findall(uk_s)))[:5]))
    lat, cyr = len(LATIN.findall(uk_s)), len(CYR.findall(uk_s))
    is_cry = bool(CRY.match(uk_s)) or _letters(uk_s) <= 3
    if not is_cry:
        if cyr == 0 and lat >= 4:
            err("untranslated", "абзац без кириличних літер (схоже на англійський оригінал)")
        elif lat and lat / (lat + cyr) > 0.45:
            err("untranslated", f"{lat} латинських літер із {lat + cyr}: частина лишилася англійською")
        elif lat and lat / (lat + cyr) > 0.3:
            warn("latin_word", f"{lat} латинських літер із {lat + cyr}: англійського тексту забагато")
        elif re.search(r"\b[A-Za-z]{3,}\b", uk_s):
            warn("latin_word", "англійське слово серед українських: " + ", ".join(re.findall(r"\b[A-Za-z]{3,}\b", uk_s)[:3]))
        if re.sub(r"\W+", "", uk_s.lower()) == re.sub(r"\W+", "", en.lower()) and lat >= 4:
            err("untranslated", "збігається з оригіналом")
        loop = _loop(uk_s)
        if loop:
            err("loop", "зациклення: " + loop)
    # репліка може тривати на кілька абзаців: порівнюємо дисбаланс лапок у перекладі з дисбалансом в оригіналі
    uk_gap = uk_s.count("«") - uk_s.count("»")
    en_gap = en.count("“") - en.count("”") if "“" in en or "”" in en else 0
    if uk_gap != en_gap:
        err("quotes", f"незбалансовані лапки «» ({uk_s.count('«')} відкривних, {uk_s.count('»')} закривних)")
    if len(en) >= MIN_LEN_CHECK:
        r = len(uk_s) / max(len(en.strip()), 1)
        if r < LEN_ERROR[0] or r > LEN_ERROR[1]:
            err("length", f"довжина перекладу {r:.2f}× від оригіналу (схоже на {'пропуск' if r < 1 else 'вигадку'})")
        elif r < LEN_WARN[0] or r > LEN_WARN[1]:
            warn("length", f"довжина перекладу {r:.2f}× від оригіналу")
    en_s = en.strip()
    if en_s[:1] in OPEN_QUOTES and uk_s[:1] not in "«„“" + '"':
        warn("dialogue", "в оригіналі репліка в лапках, у перекладі абзац починається інакше")
    if uk_s[:1] in "─—–-" and len(uk_s) > 1:
        warn("dialogue", "абзац починається з тире (репліки мають бути в «…»)")
    if en_s[-1:] in END_MARKS + "'" and len(en_s) >= MIN_LEN_CHECK and uk_s[-1:].isalnum():
        warn("ending", "оригінал закінчується розділовим знаком, переклад обірваний або без знака")
    if glossary:
        for term, stem in (stems if stems is not None else glossary_stems(glossary)).items():
            if re.search(rf"\b{re.escape(term)}\b", en) and stem.lower() not in uk_s.lower():
                warn("name", f"в оригіналі «{term}», у перекладі немає «{stem}…»")
    for rule in known or []:
        m = rule["_re"].search(uk_s)
        if m:
            (err if rule.get("severity") == "error" else warn)("known", f"«{m.group()}»: {rule.get('note', rule['pattern'])}")
    return out


def check_chapter(en: list[str], uk: list[str], glossary: dict[str, str] | None = None, known: list[dict] | None = None) -> dict:
    chapter: list[Issue] = []
    if len(en) != len(uk):
        chapter.append(Issue("count", "error", f"абзаців {len(uk)}, а в оригіналі {len(en)}"))
    stems = glossary_stems(glossary or {})
    issues = {}
    for i, (a, b) in enumerate(zip(en, uk)):
        found = check_paragraph(a, b, glossary, known, stems)
        if found:
            issues[i] = found
    for i in range(1, len(uk)):
        if len(uk[i]) > 60 and uk[i] == uk[i - 1] and en[min(i, len(en) - 1)] != en[min(i - 1, len(en) - 1)]:
            issues.setdefault(i, []).append(Issue("duplicate", "error", "дослівно повторює попередній абзац"))
    n_err = sum(1 for v in issues.values() if any(x.severity == "error" for x in v))
    n_warn = sum(1 for v in issues.values() if all(x.severity == "warn" for x in v))
    summary = {"paragraphs": len(uk), "with_errors": n_err, "with_warnings_only": n_warn,
               "error_share": round(n_err / max(len(uk), 1), 3), "chapter_errors": [str(x) for x in chapter]}
    return {"issues": issues, "chapter": chapter, "summary": summary}


def format_report(result: dict, en: list[str], uk: list[str], only_errors: bool = False, limit: int = 60) -> str:
    lines = [f"Абзаців: {result['summary']['paragraphs']}; з помилками: {result['summary']['with_errors']}; "
             f"лише з попередженнями: {result['summary']['with_warnings_only']}"]
    lines += [f"  РОЗДІЛ: {x}" for x in result["chapter"]]
    shown = 0
    for i, found in sorted(result["issues"].items()):
        if only_errors and not any(x.severity == "error" for x in found):
            continue
        lines.append(f"[{i}] " + "; ".join(map(str, found)))
        lines.append(f"    EN: {en[i][:160] if i < len(en) else ''}")
        lines.append(f"    UK: {uk[i][:160]}")
        shown += 1
        if shown >= limit:
            lines.append("    …решта в JSON-звіті")
            break
    return "\n".join(lines)


def main():
    import argparse
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("book", help="англійська книга (epub/fb2) або шлях до неї")
    ap.add_argument("chapter", type=int)
    ap.add_argument("translation", help="txt: абзаци по рядку")
    ap.add_argument("--title-line", action="store_true", help="перший рядок файлу перекладу це назва розділу")
    ap.add_argument("--glossary")
    ap.add_argument("--errors-only", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from audiobooks.books import load_book
    en = [l for l in load_book(args.book)[args.chapter - 1][1].splitlines() if l.strip()]
    uk = [l for l in Path(args.translation).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.title_line:
        uk = uk[1:]
    glossary = yaml.safe_load(Path(args.glossary).read_text(encoding="utf-8")) if args.glossary else {}
    result = check_chapter(en, uk, glossary, load_known())
    print(format_report(result, en, uk, args.errors_only))


if __name__ == "__main__":
    main()
