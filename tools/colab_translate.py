r"""
Автоматичний переклад розділів (пайплайн rug5) із повторами, перевіркою на дефекти й звітами; розрахований на Colab, але працює скрізь.

Для кожного розділу:
  1. переклад Lapa (кеш по групах абзаців: після збою розділ продовжується з місця зупинки, а не з початку);
  2. програмна перевірка (імена, лапки, рід за мітками) і механічні виправлення відомих помилок (configs/known_errors.yaml);
  3. перевірка на дефекти (tools/check_translation.py);
  4. «ремонт»: кожен абзац з помилкою перекладається окремо ще до 3 разів (вища температура, інше зерно); лишається найкращий варіант,
     але лише якщо він строго кращий за наявний;
  5. збереження: <out>/NN_<назва>.txt, сирий текст у _raw/, абзаци для огляду у _review/, звіт у _reports/ і загальний REPORT.md.
Стан у <out>/state.json: завершені розділи при повторному запуску пропускаються (--force перероблює).
Збій розділу (виняток, мертвий сервер, зависання) не зупиняє решту: розділ повторюється до --attempts разів, потім позначається як failed.

  python tools\colab_translate.py --book 2 --chapters 3-16 --out /content/drive/MyDrive/monogatari/v2
  python tools\colab_translate.py --book "<назва книги без .epub>" --ru-align ru_align.json --chapters 1-5 --out out

Це не підміняє ручний огляд мови: звіт лише показує, де дефекти й де автоматична перевірка не впевнена.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ROOT / "src"))

import check_translation as ct  # noqa: E402
import translate_rug as tr  # noqa: E402
from audiobooks.text import parse_selection, slugify  # noqa: E402
from audiobooks.translate import lapa  # noqa: E402
from gender_fix import fix_paragraph, normalize  # noqa: E402

TEMPERATURES = (0.6, 0.9, 1.1)
MAX_ERROR_SHARE = 0.15   # розділ, де більше такої частки абзаців із помилками після ремонту, позначається як needs_review


def score(issues) -> tuple[int, int]:
    return (sum(i.severity == "error" for i in issues), sum(i.severity == "warn" for i in issues))


def finish_paragraph(text: str, prep: dict, i: int, known: list[dict]) -> str:
    """Той самий постобробіток, що й для звичайного абзацу: лігатури, імена/лапки, рід за мітками, відомі помилки."""
    text = lapa.fix_lookalikes(text)
    l = prep["labels"].get(i, {})
    text, _ = fix_paragraph(normalize(text), l.get("speaker"), l.get("addressee"), i in prep["labels"])
    return ct.apply_known_fixes(text, known)[0]


def repair_paragraph(server, ctx, prep, i, current, issues, known, repairs_log) -> str:
    """До len(TEMPERATURES) окремих перекладів абзацу; повертає найкращий (за кількістю помилок/попереджень), якщо він кращий за current."""
    en = prep["en"][i]
    line = f"{prep['tags'][i]} {en}" if prep["tags"][i] else en
    glossary_text = lapa._glossary_block(ctx["glossary"], en)
    prompt = ctx["prompt"].format(glossary=glossary_text, text=line)
    best, best_score = current, score(issues)
    for k, temp in enumerate(TEMPERATURES):
        try:
            out = server.complete(prompt, max_tokens=min(4096, len(line) * 2 + 300), temperature=temp, extra={"seed": 1000 + 17 * i + k})
        except Exception as e:  # noqa: BLE001  один невдалий запит не повинен зупиняти розділ
            print(f"    ремонт [{i}]: запит не вдався ({type(e).__name__})", flush=True)
            continue
        if server.truncated:
            continue
        cand = " ".join(x.strip() for x in out.splitlines() if x.strip())
        cand = tr_strip_tag(cand)
        if not cand:
            continue
        cand = finish_paragraph(cand, prep, i, known)
        s = score(ct.check_paragraph(en, cand, ctx["glossary"], known))
        if s < best_score:
            best, best_score = cand, s
            repairs_log.append({"paragraph": i, "temperature": temp, "score": list(s)})
        if best_score[0] == 0:
            break
    return best


def tr_strip_tag(text: str) -> str:
    import re
    return re.sub(r"^\s*\[[^\]]*\]\s*", "", text)


def process_chapter(server, ctx, n, out: Path, known, repair_log_dir: Path) -> dict:
    t0 = time.time()
    prep = tr.prepare_chapter(ctx, n)
    en = prep["en"]
    raw = tr.translate_prepared(server, ctx, prep)
    final, log = tr.postprocess(prep, raw)
    fixes = 0
    for i, t in enumerate(final):
        new, applied = ct.apply_known_fixes(t, known)
        if applied:
            final[i], fixes = new, fixes + 1
    result = ct.check_chapter(en, final, ctx["glossary"], known)
    errors_before = result["summary"]["with_errors"]
    repairs: list[dict] = []
    # абзаци, виправлені раніше (до збою): беремо збережене, а не перекладаємо вдруге
    repair_file = repair_log_dir / f"{n:02d}.json"
    done = json.loads(repair_file.read_text(encoding="utf-8")) if repair_file.exists() else {}
    for k, v in done.items():
        if int(k) < len(final) and score(ct.check_paragraph(en[int(k)], v, ctx["glossary"], known)) < score(result["issues"].get(int(k), [])):
            final[int(k)] = v
    result = ct.check_chapter(en, final, ctx["glossary"], known)
    bad = [i for i, v in result["issues"].items() if any(x.severity == "error" for x in v) and str(i) not in done]
    if bad:
        print(f"  Ремонт: {len(bad)} абзаців із помилками.", flush=True)
    for i in bad:
        new = repair_paragraph(server, ctx, prep, i, final[i], result["issues"][i], known, repairs)
        if new != final[i]:
            final[i] = new
        done[str(i)] = final[i]
        repair_file.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    result = ct.check_chapter(en, final, ctx["glossary"], known)
    s = result["summary"]
    remaining = [{"paragraph": i, "issues": [str(x) for x in v], "en": en[i], "uk": final[i]}
                 for i, v in sorted(result["issues"].items()) if any(x.severity == "error" for x in v)]
    warnings = [{"paragraph": i, "issues": [str(x) for x in v]} for i, v in sorted(result["issues"].items())
                if all(x.severity == "warn" for x in v)]
    status = "ok"
    if result["chapter"] or s["error_share"] > MAX_ERROR_SHARE:
        status = "needs_review"
    elif remaining:
        status = "ok_with_flags"
    nl = chr(10)
    slug = f"{n:02d}_{slugify(prep['title'])}"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{slug}.txt").write_text(nl.join([prep["title"], *final]) + nl, encoding="utf-8")
    for sub, name, text in (("_raw", f"{slug}_raw.txt", nl.join(raw) + nl),
                            ("_review", f"{slug}_review.txt", nl.join(
                                f"[{i}] {prep['tags'][i] or '(без позначки)'}{' ⚠ ' + '; '.join(map(str, result['issues'][i])) if i in result['issues'] else ''}"
                                f"{nl}EN: {en[i]}{nl}UK: {final[i]}{nl}" for i in range(len(en))))):
        (out / sub).mkdir(exist_ok=True)
        (out / sub / name).write_text(text, encoding="utf-8")
    report = {"chapter": n, "title": prep["title"], "status": status, "paragraphs": len(en), "seconds": round(time.time() - t0),
              "program_changes": len(log), "known_error_fixes": fixes, "errors_before_repair": errors_before,
              "errors_after_repair": s["with_errors"], "repairs": repairs, "chapter_errors": s["chapter_errors"],
              "warnings_only": s["with_warnings_only"], "remaining_errors": remaining, "warnings": warnings}
    (out / "_reports").mkdir(exist_ok=True)
    (out / "_reports" / f"{n:02d}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def write_summary(out: Path, state: dict):
    rows = ["# Звіт автоматичного перекладу", "", "| розділ | назва | статус | абзаців | помилок до ремонту | після | лише попереджень | хв |",
            "|---|---|---|---|---|---|---|---|"]
    for n in sorted(map(int, state["chapters"])):
        c = state["chapters"][str(n)]
        rows.append(f"| {n} | {c.get('title', '')} | {c['status']} | {c.get('paragraphs', '')} | {c.get('errors_before_repair', '')} | "
                    f"{c.get('errors_after_repair', '')} | {c.get('warnings_only', '')} | {round(c.get('seconds', 0) / 60, 1)} |")
    rows += ["", "Статуси: **ok** (дефектів не знайдено), **ok_with_flags** (лишилися позначені абзаци, див. `_reports/NN.json` і `_review/`), "
             "**needs_review** (багато помилок або розбіжність абзаців: дивитися обов'язково), **failed** (розділ не переклався: див. `error`)."]
    (out / "REPORT.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def load_state(out: Path) -> dict:
    f = out / "state.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"chapters": {}}


def save_state(out: Path, state: dict):
    (out / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")


def ensure_alive(server):
    """Перезапуск llama-server, якщо він помер між запитами (збій драйвера, OOM, зависання)."""
    if getattr(server, "proc", None) is not None and not server._alive():
        print("  llama-server не відповідає: перезапуск.", flush=True)
        server._stop()
        server._start()


def run(args, server_factory=None):
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.cache_dir:
        tr.gx.CACHE_DIR = Path(args.cache_dir)  # кеш груп (на Colab: Google Drive, щоб пережив розрив сесії)
    ctx = tr.book_context(args.book, Path(args.ru_align) if args.ru_align else None)
    known = ct.load_known()
    chapters = parse_selection(args.chapters, 10 ** 3)
    state = load_state(out)
    repair_dir = out / "_repairs"
    repair_dir.mkdir(exist_ok=True)
    server_factory = server_factory or (lambda: lapa.LlamaServer(ctx=args.ctx, gpu_layers=args.gpu_layers))
    with server_factory() as server:
        for n in chapters:
            prev = state["chapters"].get(str(n))
            if prev and prev["status"] in ("ok", "ok_with_flags", "needs_review") and not args.force:
                print(f"Розділ {n}: уже зроблено ({prev['status']}), пропускаю.")
                continue
            print(f"\n=== Розділ {n} ===", flush=True)
            for attempt in range(1, args.attempts + 1):
                try:
                    ensure_alive(server)
                    report = process_chapter(server, ctx, n, out, known, repair_dir)
                    state["chapters"][str(n)] = {k: v for k, v in report.items() if k not in ("remaining_errors", "warnings", "repairs")}
                    print(f"  Готово: {report['status']}, помилок {report['errors_before_repair']} → {report['errors_after_repair']}, "
                          f"{report['seconds'] // 60} хв.", flush=True)
                    break
                except KeyboardInterrupt:
                    raise
                except Exception as e:  # noqa: BLE001  будь-який збій: повтор, потім наступний розділ
                    print(f"  Спроба {attempt}/{args.attempts} не вдалася: {type(e).__name__}: {e}", flush=True)
                    traceback.print_exc()
                    state["chapters"][str(n)] = {"status": "failed", "error": f"{type(e).__name__}: {e}", "attempts": attempt}
                    time.sleep(min(10 * attempt, 60))
            save_state(out, state)
            write_summary(out, state)
    print("\nПідсумок: " + ", ".join(f"{n}: {c['status']}" for n, c in sorted(state["chapters"].items(), key=lambda kv: int(kv[0]))))
    return state


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--book", required=True, help='"1" | "2" або назва книги без розширення (epub лежить у books/)')
    ap.add_argument("--chapters", required=True, help="3 | 3-16 | 1,4,7-8")
    ap.add_argument("--out", required=True, help="куди писати переклад і звіти")
    ap.add_argument("--ru-align", help="JSON російського вирівнювання (без нього мітки роду не використовуються)")
    ap.add_argument("--cache-dir", help="де тримати кеш груп (за замовчуванням data/cache)")
    ap.add_argument("--attempts", type=int, default=3, help="спроб на розділ")
    ap.add_argument("--ctx", type=int, default=6144)
    ap.add_argument("--gpu-layers", type=int, default=99)
    ap.add_argument("--force", action="store_true", help="перероблювати й уже завершені розділи")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
