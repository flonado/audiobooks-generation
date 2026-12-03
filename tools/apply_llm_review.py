r"""
Перевірка зауважень LLM і застосування прийнятих виправлень до розділу.

  # 1. Розбір відповіді моделі: перевіряє цитати, групує за абзацами, пише аркуш для огляду
  python tools\apply_llm_review.py prepare --uk out\05_Назва.txt --response resp.json --out review\05
  #    → review\05\issues.json (усі зауваження з номерами id) і review\05\worksheet.md (абзац: EN/UK + зауваження)

  # 2. Рішення: файл decisions.json  {"accept": [1, 2, 5], "edit": {"7": "власний варіант заміни"}, "reject": [3]}
  #    (id з issues.json; незгаданий id вважається відхиленим)
  python tools\apply_llm_review.py apply --uk out\05_Назва.txt --issues review\05\issues.json --decisions review\05\decisions.json --out out\05_Назва.txt

Нумерація абзаців з нуля, без першого рядка-заголовка. Заміна робиться підрядка "uk" на "fix" (або на правку з "edit"): лише якщо "uk" знайдено в абзаці
рівно один раз (лапки й апострофи порівнюються без урахування їх вигляду); інакше правка пропускається й потрапляє в лог. Вихідний файл перезаписується
лише з ключем --out; оригінал зберігається як <файл>.before_review.txt.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

QUOTES = str.maketrans({"«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "’": "'", "ʼ": "'", "‘": "'"})


def norm(s: str) -> str:
    """Посимвольна нормалізація лапок/апострофів: довжина не змінюється, тож індекси збігаються."""
    return s.translate(QUOTES)


def read_chapter(path: Path) -> tuple[str, list[str]]:
    """(заголовок, абзаци). Перший рядок файлу це заголовок розділу, як у виході colab_translate.py."""
    lines = [l for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    return lines[0], lines[1:]


def parse_response(text: str) -> list[dict]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from score_review import parse_response as parse
    return parse(text)


def find_once(paragraph: str, quote: str) -> tuple[int, str]:
    """(позиція, "") або (-1, причина)."""
    q = norm(quote.strip())
    if not q:
        return -1, "порожня цитата"
    hay = norm(paragraph)
    n = hay.count(q)
    if n == 0:
        return -1, "цитати немає в абзаці"
    if n > 1:
        return -1, f"цитата зустрічається {n} разів"
    return hay.index(q), ""


def cmd_prepare(args):
    title, paras = read_chapter(Path(args.uk))
    issues = parse_response(Path(args.response).read_text(encoding="utf-8-sig"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in issues:
        try:
            p = int(i["p"])
        except (KeyError, TypeError, ValueError):
            continue
        row = {"p": p, "class": str(i.get("class", "")), "uk": str(i.get("uk", "")), "fix": str(i.get("fix", "")),
               "why": str(i.get("why", "")), "sev": i.get("sev", "")}
        if not 0 <= p < len(paras):
            row["problem"] = f"абзацу {p} немає (їх {len(paras)})"
        else:
            pos, why = find_once(paras[p], row["uk"])
            if pos < 0:
                row["problem"] = why
        rows.append(row)
    rows.sort(key=lambda r: (r["p"], r["uk"]))
    for k, r in enumerate(rows, 1):
        r["id"] = k
    (out / "issues.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    nl = chr(10)
    en_path = Path(args.en) if args.en else None
    en = [l for l in en_path.read_text(encoding="utf-8-sig").splitlines() if l.strip()] if en_path else []
    lines = [f"# Огляд: {title}", "", f"Зауважень {len(rows)}; з проблемною цитатою {sum('problem' in r for r in rows)}. "
             "Рішення записуйте в decisions.json: {\"accept\": [id…], \"edit\": {\"id\": \"текст\"}}.", ""]
    for p in sorted({r["p"] for r in rows}):
        lines.append(f"## [{p}]")
        if p < len(en):
            lines.append(f"EN: {en[p]}")
        if 0 <= p < len(paras):
            lines.append(f"UK: {paras[p]}")
        for r in rows:
            if r["p"] == p:
                mark = f"  ⚠ {r['problem']}" if "problem" in r else ""
                lines.append(f"- #{r['id']} {r['class']} sev{r['sev']}: «{r['uk']}» → «{r['fix']}»  ({r['why']}){mark}")
        lines.append("")
    (out / "worksheet.md").write_text(nl.join(lines), encoding="utf-8")
    bad = sum("problem" in r for r in rows)
    print(f"Зауважень {len(rows)}, із проблемною цитатою {bad}. Аркуш: {out / 'worksheet.md'}")


def cmd_apply(args):
    uk_path = Path(args.uk)
    title, paras = read_chapter(uk_path)
    issues = {r["id"]: r for r in json.loads(Path(args.issues).read_text(encoding="utf-8-sig"))}
    d = json.loads(Path(args.decisions).read_text(encoding="utf-8-sig"))
    accept = {int(x) for x in d.get("accept", [])}
    edit = {int(k): v for k, v in d.get("edit", {}).items()}
    chosen = sorted(accept | set(edit))
    by_p: dict[int, list[tuple[int, int, str, int]]] = {}
    log = []
    for k in chosen:
        r = issues.get(k)
        if r is None:
            log.append(f"#{k}: немає такого id")
            continue
        fix = edit.get(k, r["fix"])
        if not 0 <= r["p"] < len(paras):
            log.append(f"#{k}: немає абзацу {r['p']}")
            continue
        pos, why = find_once(paras[r["p"]], r["uk"])
        if pos < 0:
            log.append(f"#{k} [{r['p']}]: пропущено ({why})")
            continue
        by_p.setdefault(r["p"], []).append((pos, pos + len(r["uk"].strip()), fix, k))
    applied = 0
    for p, items in by_p.items():
        items.sort()
        last_end = -1
        ok = []
        for a, b, fix, k in items:
            if a < last_end:
                log.append(f"#{k} [{p}]: пропущено (перетинається з попередньою правкою)")
                continue
            ok.append((a, b, fix, k))
            last_end = b
        text = paras[p]
        for a, b, fix, k in reversed(ok):
            text = text[:a] + fix + text[b:]
            applied += 1
        paras[p] = text
    out = Path(args.out)
    if out.exists() and out.resolve() == uk_path.resolve():
        shutil.copy(uk_path, uk_path.with_suffix(".before_review.txt"))
    out.write_text(chr(10).join([title, *paras]) + chr(10), encoding="utf-8")
    print(f"Застосовано {applied} з {len(chosen)} вибраних.")
    for l in log:
        print("  " + l)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--uk", required=True)
    a.add_argument("--response", required=True)
    a.add_argument("--en", help="(необов'язково) файл з англійськими абзацами по рядку, щоб аркуш показував оригінал")
    a.add_argument("--out", required=True)
    b = sub.add_parser("apply")
    b.add_argument("--uk", required=True)
    b.add_argument("--issues", required=True)
    b.add_argument("--decisions", required=True)
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    {"prepare": cmd_prepare, "apply": cmd_apply}[args.cmd](args)


if __name__ == "__main__":
    main()
