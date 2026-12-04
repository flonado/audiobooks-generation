r"""
Огляд розділу перекладу одним інструментом. Назва книги береться з configs/review.yaml (ключ book), усі шляхи виводяться самі; номер розділу це аргумент.

  python tools\review.py import                                            # розпакувати найновіший архів з data\work\<книга>\colab\ (розділи в raw, _configs у configs)
  python tools\review.py import "C:\шлях\до\архіву.zip"                    # або вказаний архів
  python tools\review.py status                                            # що зроблено по кожному розділу
  python tools\review.py pack 5 [--chunk 300]                              # запит для моделі: data\work\<книга>\review\ch5\part01.txt
  python tools\review.py prepare 5                                         # розбір відповіді моделі (part*.json) → worksheet.md
  python tools\review.py apply 5                                           # застосувати decisions.json → fixed\NN_назва.txt
  python tools\review.py check 5                                           # кінцева кодова перевірка (fixed або, якщо його немає, raw)
  python tools\review.py finish 5 [--force]                                # перевірка й копіювання в data\translations\<книга>\

Інша книга разом: --book "<назва EPUB без .epub>" перед підкомандою або інший configs/review.yaml.

Структура (під кореневою папкою проєкту):
  books\<книга>.epub
  data\work\<книга>\colab\*.zip               сюди зберігати translation_chapters.zip з колаба (одна тека на книгу)
  data\work\<книга>\raw\NN_назва.txt          розділи з колаба (не змінюються)
  data\work\<книга>\review\chN\               part01.txt (запит), part01.json (відповідь), issues.json, worksheet.md, decisions.json
  data\work\<книга>\fixed\NN_назва.txt        після огляду
  data\translations\<книга>\NN_назва.txt      готове
"""
import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import yaml

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
CONFIG = ROOT / "configs" / "review.yaml"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ROOT / "src"))


def book_name(arg: str | None) -> str:
    if arg:
        return arg
    if not CONFIG.exists():
        raise SystemExit(f"Немає {CONFIG}. Створіть його з рядком:  book: \"назва EPUB без .epub\"")
    book = (yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig")) or {}).get("book")
    if not book:
        raise SystemExit(f"У {CONFIG} немає ключа book.")
    return str(book)


class Paths:
    def __init__(self, book: str, n: int | None = None):
        self.book = book
        self.work = ROOT / "data" / "work" / book
        self.colab_dir = self.work / "colab"
        self.raw_dir = self.work / "raw"
        self.fixed_dir = self.work / "fixed"
        self.final_dir = ROOT / "data" / "translations" / book
        self.epub = ROOT / "books" / f"{book}.epub"
        self.n = n
        if n is not None:
            self.review = self.work / "review" / f"ch{n}"

    def raw(self) -> Path:
        found = sorted(self.raw_dir.glob(f"{self.n:02d}_*.txt"))
        if not found:
            raise SystemExit(f"Немає файлу розділу {self.n:02d}_*.txt у {self.raw_dir}. Спершу: review.py import <архів>")
        if len(found) > 1:
            raise SystemExit(f"Кілька файлів для розділу {self.n}: {[f.name for f in found]}")
        return found[0]

    def fixed(self) -> Path:
        return self.fixed_dir / self.raw().name


def run(cmd: list[str]) -> int:
    print("> " + " ".join(cmd), flush=True)
    return subprocess.run([sys.executable, *cmd], cwd=ROOT).returncode


def cmd_import(args):
    p = Paths(book_name(args.book))
    p.colab_dir.mkdir(parents=True, exist_ok=True)
    p.raw_dir.mkdir(parents=True, exist_ok=True)
    if args.archive:
        archive = Path(args.archive)
    else:
        zips = sorted(p.colab_dir.glob("*.zip"), key=lambda f: f.stat().st_mtime)
        if not zips:
            raise SystemExit(f"У {p.colab_dir} немає .zip. Збережіть туди translation_chapters.zip з колаба.")
        archive = zips[-1]
    print(f"Архів: {archive}")
    chapters, configs = [], []
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            parts = name.split("/")  # архів може лежати у вкладеній теці: беремо хвіст шляху
            if "_configs" in parts and name.endswith(".yaml") and len(parts) - parts.index("_configs") == 3:
                kind, fname = parts[-2], parts[-1]
                target = ROOT / "configs" / kind / fname
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(name))
                configs.append(str(target.relative_to(ROOT)))
            elif "_configs" not in parts and name.endswith(".txt") and parts[-1][:2].isdigit():
                (p.raw_dir / parts[-1]).write_bytes(z.read(name))
                chapters.append(parts[-1])
    print(f"Розділів: {len(chapters)} → {p.raw_dir}")
    for c in sorted(chapters):
        print("  " + c)
    for c in configs:
        print("Конфіг:", c)
    if not p.epub.exists():
        print(f"Увага: немає {p.epub}. Покладіть туди EPUB (назва файлу = book у configs/review.yaml).")


def cmd_pack(args):
    p = Paths(book_name(args.book), args.chapter)
    p.review.mkdir(parents=True, exist_ok=True)
    rc = run(["tools/llm_review_pack.py", "--book", p.book, "--chapter", str(args.chapter), "--uk", str(p.raw()),
              "--chunk", str(args.chunk), "--out", str(p.review)])
    if rc == 0:
        print(f"\nДалі: вставте {p.review / 'part01.txt'} у нову розмову з моделлю (глибоке міркування), відповідь збережіть як {p.review / 'part01.json'}.")
    return rc


def merged_response(p: Paths) -> Path:
    from score_review import parse_response
    files = sorted(p.review.glob("part*.json"))
    if not files:
        raise SystemExit(f"Немає відповіді моделі: збережіть її як {p.review / 'part01.json'}")
    items = []
    for f in files:
        items += parse_response(f.read_text(encoding="utf-8-sig"))
    out = p.review / "_merged.json"
    out.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Відповідей: {len(files)} файл(ів), зауважень {len(items)}")
    return out


def cmd_prepare(args):
    p = Paths(book_name(args.book), args.chapter)
    resp = merged_response(p)
    cmd = ["tools/apply_llm_review.py", "prepare", "--uk", str(p.raw()), "--response", str(resp), "--out", str(p.review)]
    if p.epub.exists():  # англійський оригінал в аркуш, щоб огляд ішов проти нього
        from audiobooks.books import load_book
        en = [l for l in load_book(p.book + ".epub")[p.n - 1][1].splitlines() if l.strip()]
        en_file = p.review / "_en.txt"
        en_file.write_text("\n".join(en) + "\n", encoding="utf-8")
        cmd += ["--en", str(en_file)]
    return run(cmd)


def cmd_apply(args):
    p = Paths(book_name(args.book), args.chapter)
    for need in ("issues.json", "decisions.json"):
        if not (p.review / need).exists():
            raise SystemExit(f"Немає {p.review / need}" + (" (його складає Claude після огляду worksheet.md)" if need == "decisions.json" else ""))
    p.fixed_dir.mkdir(parents=True, exist_ok=True)
    return run(["tools/apply_llm_review.py", "apply", "--uk", str(p.raw()), "--issues", str(p.review / "issues.json"),
                "--decisions", str(p.review / "decisions.json"), "--out", str(p.fixed())])


def check(p: Paths) -> bool:
    """True, якщо в розділі немає помилок (попередження дозволені)."""
    import check_translation as ct
    from audiobooks.books import load_book
    path = p.fixed() if p.fixed().exists() else p.raw()
    if not p.epub.exists():
        raise SystemExit(f"Немає {p.epub}")
    en = [l for l in load_book(p.book + ".epub")[p.n - 1][1].splitlines() if l.strip()]
    uk = [l for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()][1:]
    from audiobooks.translate import lapa
    glossary = lapa.load_glossary(p.book + ".epub")
    result = ct.check_chapter(en, uk, glossary, ct.load_known())
    print(f"Перевірено: {path}")
    print(ct.format_report(result, en, uk, True))
    s = result["summary"]
    return not result["chapter"] and s["with_errors"] == 0


def cmd_check(args):
    ok = check(Paths(book_name(args.book), args.chapter))
    print("ПЕРЕВІРКА ПРОЙДЕНА" if ok else "Є ПОМИЛКИ")
    return 0 if ok else 1


def cmd_finish(args):
    p = Paths(book_name(args.book), args.chapter)
    if not p.fixed().exists() and not args.force:
        raise SystemExit(f"Немає {p.fixed()}: спершу огляд і apply (або --force, щоб взяти raw без огляду).")
    if not check(p) and not args.force:
        raise SystemExit("Є помилки: виправте або повторіть з --force.")
    src = p.fixed() if p.fixed().exists() else p.raw()
    p.final_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, p.final_dir / src.name)
    print(f"Скопійовано: {p.final_dir / src.name}")


def cmd_status(args):
    p = Paths(book_name(args.book))
    print(f"Книга: {p.book}\n  EPUB: {'є' if p.epub.exists() else 'НЕМАЄ'} ({p.epub})")
    for cfg in ("speakers", "glossary"):
        print(f"  {cfg}: {'є' if (ROOT / 'configs' / cfg / (p.book + '.yaml')).exists() else 'немає'}")
    print("  розділ | raw | запит | відповідь | аркуш | рішення | fixed | готово")
    for f in sorted(p.raw_dir.glob("[0-9][0-9]_*.txt")):
        n = int(f.name[:2])
        r = Paths(p.book, n).review
        flags = [r.joinpath("part01.txt").exists(), bool(list(r.glob("part*.json"))), (r / "worksheet.md").exists(),
                 (r / "decisions.json").exists(), (p.fixed_dir / f.name).exists(), (p.final_dir / f.name).exists()]
        print(f"  {n:6} | так | " + " | ".join("так" if x else "—  " for x in flags) + f" {f.name}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--book", help="назва EPUB без .epub (за замовчуванням з configs/review.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("import"); s.add_argument("archive", nargs="?"); s.set_defaults(fn=cmd_import)
    s = sub.add_parser("status"); s.set_defaults(fn=cmd_status)
    s = sub.add_parser("pack"); s.add_argument("chapter", type=int); s.add_argument("--chunk", type=int, default=300); s.set_defaults(fn=cmd_pack)
    for name, fn in (("prepare", cmd_prepare), ("apply", cmd_apply), ("check", cmd_check)):
        s = sub.add_parser(name); s.add_argument("chapter", type=int); s.set_defaults(fn=fn)
    s = sub.add_parser("finish"); s.add_argument("chapter", type=int); s.add_argument("--force", action="store_true"); s.set_defaults(fn=cmd_finish)
    args = ap.parse_args()
    sys.exit(args.fn(args) or 0)


if __name__ == "__main__":
    main()
