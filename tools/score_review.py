r"""
Оцінює відповіді LLM (JSON зі списком помилок) проти виправлень датасету data/datasets/monogatari_v2_review.

  python tools\score_review.py --chapter 13 --dir data\output\llm_review\v2_ch13     # part01.json, part02.json…
  python tools\score_review.py --chapter 13 --responses a.json b.json --label gemini

Метрики (за абзацами розділу, які є в датасеті; перевірялись лише ті, що потрапили у відповіді):
  валідність    частка зауважень, де "uk" дослівно є в абзаці (інакше модель вигадала цитату);
  виявлення     які зі змінених мною абзаців модель позначила (recall) і скільки незмінених абзаців позначила даремно (false alarm; не точний
                показник помилки, бо в «незмінених» теж могли лишитися помилки, але добре порівнює моделі й промпти);
  правки        яку частку моїх правок етапу огляду модель «зачепила» (її "uk" перетинається з моїм «було»; для вставок з моїм «стало») і яку частку її пропозицій "fix" збігається з моїм
                фіналом (дослівно міститься у final);
  за класами    для 60 вручну розмічених абзаців (audit_gold.jsonl): чи є зауваження того ж класу.
Рахуйте кілька моделей/промптів на одних і тих самих розділах і порівнюйте.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "datasets" / "monogatari_v2_review"
WORD = re.compile(r"[\w’']+", re.U)


def plain(s: str) -> str:
    return re.sub(r"[’'ʼ]", "", s.lower())


def tokens(s: str) -> set[str]:
    return {plain(w) for w in WORD.findall(s) if len(w) > 2}


def parse_response(text: str) -> list[dict]:
    """Дістає JSON-масив із відповіді (навіть якщо модель додала прозу чи огорнула в ```)."""
    text = re.sub(r"```(?:json)?", "", text)
    out = []
    for m in re.finditer(r"\[\s*(?:\{.*?\}\s*,?\s*)*\]", text, re.S):
        try:
            data = json.loads(m.group())
        except json.JSONDecodeError:
            continue
        out += [x for x in data if isinstance(x, dict)]
    if not out:  # масив обірвано: беремо окремі об'єкти
        for m in re.finditer(r"\{[^{}]*\}", text):
            try:
                out.append(json.loads(m.group()))
            except json.JSONDecodeError:
                pass
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chapter", type=int, required=True)
    ap.add_argument("--dir", help="тека з part*.json (і manifest.json)")
    ap.add_argument("--responses", nargs="*", default=[])
    ap.add_argument("--label", default="")
    ap.add_argument("--ignore-classes", default="TYPOGRAPHY", help="класи, які не рахувати (їх краще робить код)")
    args = ap.parse_args()
    files = [Path(f) for f in args.responses] + (sorted(Path(args.dir).glob("part*.json")) if args.dir else [])
    if not files:
        raise SystemExit("Немає файлів відповідей.")
    ignore = {c.strip().upper() for c in args.ignore_classes.split(",") if c.strip()}
    issues = [i for f in files for i in parse_response(f.read_text(encoding="utf-8")) if str(i.get("class", "")).upper() not in ignore]
    by_p = defaultdict(list)
    for i in issues:
        try:
            by_p[int(i["p"])].append(i)
        except (KeyError, TypeError, ValueError):
            pass
    covered = set()  # абзаци, що були в запитах (з manifest.json), інакше ті, де є хоч одне зауваження ± усі
    if args.dir and (Path(args.dir) / "manifest.json").exists():
        for c in json.loads((Path(args.dir) / "manifest.json").read_text(encoding="utf-8"))["chunks"]:
            if any((Path(args.dir) / c["file"].replace(".txt", ".json")) == f for f in files):
                covered |= set(range(c["paragraphs"][0], c["paragraphs"][1] + 1))
    ex = {}
    for l in (DATASET / "examples.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(l)
        if e["chapter"] == args.chapter:
            ex[e["paragraph"]] = e
    if covered:
        ex = {p: e for p, e in ex.items() if p in covered}
    elif by_p:
        ex = {p: e for p, e in ex.items() if min(by_p) <= p <= max(by_p) + 30}
    edits = defaultdict(list)
    for l in (DATASET / "edits_classified.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(l)
        if e["stage"] == "review" and e["id"].startswith(f"v2c{args.chapter:02d}p") and e["class"] not in ignore:
            edits[int(e["id"].split("p")[-1])].append(e)
    gold = {}
    for l in (DATASET / "audit_gold.jsonl").read_text(encoding="utf-8").splitlines():
        g = json.loads(l)
        gold[g["id"]] = set(g["classes"])

    valid = total = 0
    for p, lst in by_p.items():
        if p not in ex:
            continue
        for i in lst:
            total += 1
            valid += str(i.get("uk", "")) in ex[p]["after_program"] and bool(i.get("uk"))
    changed = [p for p, e in ex.items() if e["review_edits"] and any(x["class"] not in ignore for x in edits.get(p, []))]
    unchanged = [p for p, e in ex.items() if not e["review_edits"]]
    flagged = {p for p in by_p if p in ex}
    rec = len(flagged & set(changed)) / max(len(changed), 1)
    fa = len(flagged & set(unchanged)) / max(len(unchanged), 1)

    hit = n_edits = 0
    per_class = defaultdict(lambda: [0, 0])
    for p, es in edits.items():
        if p not in ex:
            continue
        for e in es:
            n_edits += 1
            span = tokens(e["before"]) if e["before"].strip() else tokens(e["after"])
            ok = False
            for i in by_p.get(p, []):
                if span and span & (tokens(str(i.get("uk", ""))) | tokens(str(i.get("fix", "")))):
                    ok = True
                    break
            hit += ok
            per_class[e["class"]][0] += ok
            per_class[e["class"]][1] += 1
    fix_ok = fix_n = 0
    for p, lst in by_p.items():
        if p not in ex:
            continue
        final = plain(ex[p]["final"])
        for i in lst:
            if i.get("fix"):
                fix_n += 1
                fix_ok += plain(str(i["fix"])).strip(" .,;:!?«»„“”") in final
    print(f"Розділ {args.chapter} {args.label}: перевірено абзаців {len(ex)} (змінених мною {len(changed)}, незмінених {len(unchanged)}); зауважень моделі {total}")
    print(f"  валідність цитат:      {valid}/{total} ({valid / max(total, 1):.0%})")
    print(f"  виявлення змінених:    {len(flagged & set(changed))}/{len(changed)} ({rec:.0%})")
    print(f"  хибні тривоги:         {len(flagged & set(unchanged))}/{len(unchanged)} ({fa:.0%}) незмінених абзаців позначено")
    print(f"  мої правки зачеплено:  {hit}/{n_edits} ({hit / max(n_edits, 1):.0%})")
    print(f"  fix збігається з моїм фіналом: {fix_ok}/{fix_n} ({fix_ok / max(fix_n, 1):.0%})")
    print("  зачеплено правок за автоматичним класом:")
    for c, (h, n) in sorted(per_class.items(), key=lambda kv: -kv[1][1]):
        print(f"    {c:16} {h}/{n} ({h / max(n, 1):.0%})")
    g_in = {pid: cl for pid, cl in gold.items() if pid.startswith(f"v2c{args.chapter:02d}p") and int(pid.split("p")[-1]) in ex}
    if g_in:
        print("  ручна розмітка (audit_gold): клас зауваження збігається / абзац позначено будь-яким")
        for pid, cl in g_in.items():
            p = int(pid.split("p")[-1])
            got = {str(i.get("class", "")).upper() for i in by_p.get(p, [])}
            print(f"    {pid}: треба {sorted(cl)} | модель {sorted(got)}")


if __name__ == "__main__":
    main()
