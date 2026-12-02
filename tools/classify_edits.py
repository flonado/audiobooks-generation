r"""
Розкладає ВСІ правки датасету (data/datasets/monogatari_v2_review/edits.jsonl) на класи помилок Lapa.

Клас визначається правилами (морфологія pymorphy3-uk + списки службових слів/термінів), а не моделлю, тому відтворюється й перевіряється.
Для кожної правки: class (код), group, confidence (high | medium | low). Для кожного абзацу: перелік класів і «основний» клас.

  python tools\classify_edits.py     →  edits_classified.jsonl, paragraphs_classified.jsonl, class_stats.json у теці датасету

Таксономія (CLASSES) та її обґрунтування описані в data/datasets/monogatari_v2_review/ERROR_CLASSES.md (генерується tools/build_error_classes_doc.py).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "datasets" / "monogatari_v2_review"
GLOSSARY = ROOT / "configs" / "glossary" / "Monogatari Series v02 - BAKEMONOGATARI Part 2 [Vertical] [LuCaZ].yaml"

# код: (група, коротка назва)
CLASSES = {
    "MEANING": ("accuracy", "Хибний зміст: слово/фраза передає не те, що в оригіналі"),
    "OMISSION": ("accuracy", "Пропуск: частина змісту оригіналу відсутня"),
    "ADDITION": ("accuracy", "Додано зайве: слова, яких немає в оригіналі"),
    "UNTRANSLATED": ("accuracy", "Непереклад: англійське слово, чужі символи, обрив"),
    "NAME_TERM": ("terminology", "Імена, звертання, терміни не за глосарієм або непослідовні"),
    "GENDER": ("grammar", "Рід: закінчення не відповідає статі мовця/співрозмовника/героя"),
    "TENSE_ASPECT": ("grammar", "Час, вид, спосіб дієслова не відповідає оригіналу"),
    "CASE_AGREEMENT": ("grammar", "Відмінок, число, узгодження, керування, прийменник"),
    "ADDRESS": ("grammar", "Звертання «ти»/«ви» не відповідає стосункам героїв"),
    "WORD_CHOICE": ("style", "Невдалий вибір слова: калька, неприродний синонім, зайве книжне"),
    "FUNCTION_WORDS": ("style", "Службові слова й займенники: сполучники, частки, вставні слова, прийменники (та/й/і/а, тому/тож, насправді/власне, це/воно)"),
    "PHRASING": ("style", "Громіздка або калькована фраза, яку треба перебудувати"),
    "INTERJECTION": ("style", "Вигуки, звуконаслідування, мовні паузи"),
    "TYPOGRAPHY": ("format", "Лапки, тире, апостроф, пунктуація, регістр літер, милозвучність в/у, з/із"),
}

CONNECTORS = set("""та й і а але однак проте втім тому тож отже бо адже або чи якщо якби коли хоча хоч навіть лише тільки просто власне
насправді справді звичайно звісно мабуть напевно можливо мов ніби наче ж же ось ну то там ще вже також теж зате отож отакої зрештою
врешті зараз потім тоді тепер отож отже тобто якраз саме майже занадто надто дуже зовсім цілком абсолютно певна здається схоже
оскільки раз тому що ось чому так ні де звідси звідти однак все всі всю усе увесь""".split())
VY = set("""ви вас вам вами ваш ваша ваше ваші вашого вашої вашому вашим вашу вашою ваших вашими""".split())
TY = set("""ти тебе тобі тобою твій твоя твоє твої твого твоєї твоєму твоїм твою твоєю твоїх твоїми""".split())
INTERJ = set("""ах ох ух ой ех ем ум гм хм ага ну ей гей ого ай ой гух тук бах бум фу тьфу бр ек е а-а м-м угу ага апчхи ба нащо ура""".split())
GENDER_PRON = [({"він", "його", "йому", "ним", "нього", "ньому"}, {"вона", "її", "їй", "нею", "неї", "ній"}),
               ({"сам", "самого", "самому", "самим"}, {"сама", "самої", "самій", "самою"})]
ROLE_PAIRS = ("ик/иця", "ник/ниця", "ець/ка", "ст/стка", "ір/ірка", "ін/інка", "ор/орка", "ент/ентка", "ай/айка")
WORD = re.compile(r"[^\W\d_][\w’'ʼ-]*", re.U)
PUNCT_ONLY = re.compile(r"^[\W_]+$", re.U)

_morph = None


def morph():
    global _morph
    if _morph is None:
        import pymorphy3
        _morph = pymorphy3.MorphAnalyzer(lang="uk")
    return _morph


def names() -> set[str]:
    import yaml
    data = yaml.safe_load(GLOSSARY.read_text(encoding="utf-8")) or {}
    out = set()
    for v in data.values():
        out.update(str(v).split())
    # терміни, які вирішувалися під час огляду (див. configs/known_errors.yaml і мою термінологію)
    out.update("""Плащ Плаща Плащу Плащем Дощовий Дощового Дощовому Дощовим Диявол Диявола Дияволу Дияволом Валгалли Валгалла Валгаллі
        Змієносець Змієносця Мавпяча мавпяча мавпячої мавпячу лапа лапу лапи панна панно панни панні оберіг оберега оберегом пан пана пану
        Яґірінава Яґірінави Яґірінаві Яґірінаву""".split())
    return out


def plain(w: str) -> str:
    return w.lower().replace("’", "").replace("'", "").replace("ʼ", "")


def words(tokens: list[str]) -> list[str]:
    return [t for t in tokens if WORD.fullmatch(t)]


def parses(w: str):
    return morph().parse(w.lower())


FUNCTION_POS = ("CONJ", "PRCL", "PREP", "NPRO", "ADVB", "INTJ")


def is_function(p, w: str) -> bool:
    """Службове слово чи займенник (за списком або частиною мови); прислівники лише дуже короткі й поширені."""
    if plain(w) in CONNECTORS:
        return True
    return any(pos in p.tag for pos in ("CONJ", "PRCL", "PREP", "NPRO")) and len(plain(w)) <= 8


def best_pair(b: str, a: str):
    """Розбори двох словоформ; якщо в них є спільна лема, беремо цю пару."""
    pb, pa = parses(b), parses(a)
    for x in pb[:3]:
        for y in pa[:3]:
            if x.normal_form == y.normal_form:
                return x, y, True
    return pb[0], pa[0], False


PAST = re.compile(r"(в|вся|ла|лася|лась|ло|лося|лось|ли|лися|лись)$")


def tense(p, word: str = "") -> str | None:
    """Час: у словнику uk минулі форми часто розібрані як прикметники, тому минулий визначаємо ще й за закінченням."""
    t = p.tag
    if "infn" in t:
        return "inf"
    for k in ("pres", "futr"):
        if k in t:
            return k
    if "impr" in t:
        return "impr"
    w = plain(word or p.word)
    if PAST.search(w) and (p.normal_form.endswith(("ти", "тися", "ть")) or "actv" in t or "VERB" in t or "ADJF" in t):
        return "past"
    return None


def is_verbish(p, word: str) -> bool:
    t = p.tag
    return "VERB" in t or "infn" in t or "GRND" in t or "PRTF" in t or tense(p, word) in ("past", "pres", "futr", "inf", "impr")


def gender_of(p) -> str | None:
    t = p.tag
    if "plur" in t:
        return None
    for g in ("masc", "femn", "neut"):
        if g in t:
            return g
    return None


def end_gender_pair(b: str, a: str) -> bool:
    b, a = plain(b), plain(a)
    k = 0
    while k < min(len(b), len(a)) and b[k] == a[k]:
        k += 1
    if k < max(3, min(len(b), len(a)) - 4):
        return False
    sb, sa = b[k:], a[k:]
    pairs = [("ов", "ла"), ("ов", "ло"), ("ів", "ла"), ("в", "ла"), ("вся", "лася"), ("вся", "лась"), ("в", "ло"), ("ий", "а"), ("ий", "ою"), ("ій", "а"), ("ий", "на"), ("ий", "ка"),
             ("ик", "иця"), ("ник", "ниця"), ("ець", "ка"), ("ик", "ка"), ("ст", "стка"), ("ий", "ая"), ("ого", "ої"), ("ому", "ій"),
             ("им", "ою"), ("ий", "ій"), ("ен", "на"), ("ий", "ча"), ("", "ка"), ("", "ниця"), ("", "иця"), ("ч", "чка"), ("к", "ка")]
    return any((sb == x and sa == y) or (sb == y and sa == x) for x, y in pairs)


def _person_genders(ws: list[str]) -> dict[str, str]:
    """{слово: рід} для слів про особу: одухотворені іменники, дієслова минулого часу, дієприкметники (не займенники й не прикметники)."""
    out = {}
    for w in ws:
        lw = plain(w)
        p = parses(w)[0]
        t = p.tag
        g = gender_of(p)
        if PAST.search(lw) and lw.endswith(("в", "вся")) and (is_verbish(p, w) or "ADJF" in t):
            out[w] = "masc"
        elif PAST.search(lw) and lw.endswith(("ла", "лася", "лась")):
            out[w] = "femn"
        elif g and ("anim" in t or "PRTF" in t):
            out[w] = g
    return out


def gender_flip(bw: list[str], aw: list[str]) -> bool:
    """Слово про особу в «було» й слово з тією самою основою в «стало» мають різний рід (знайомим → знайомою, радий → рада)."""
    if len(bw) > 3 or len(aw) > 3:
        return False
    gb, ga = _person_genders(bw), _person_genders(aw)
    for x, gx in gb.items():
        for y, gy in ga.items():
            px, py = plain(x), plain(y)
            k = 0
            while k < min(len(px), len(py)) and px[k] == py[k]:
                k += 1
            if gx != gy and k >= max(3, min(len(px), len(py)) - 4):
                return True
    return False


def classify(before: str, after: str, names_set: set[str]) -> tuple[str, str]:
    """Повертає (клас, впевненість)."""
    bt, at = before.split(), after.split()
    bw, aw = words(bt), words(at)
    if not bw and not aw:
        return "TYPOGRAPHY", "high"
    if re.search(r"[A-Za-z]{3,}", before) and not re.search(r"[A-Za-z]{3,}", after):
        return "UNTRANSLATED", "high"
    if re.search(r"[぀-ヿ一-鿿]", before):
        return "UNTRANSLATED", "high"
    if not bw:                                     # лише додано слова
        if all(plain(w) in CONNECTORS for w in aw):
            return "FUNCTION_WORDS", "high"
        if any(w in names_set for w in aw):
            return "NAME_TERM", "medium"
        if len(aw) >= 3 or sum(len(w) for w in aw) >= 15:
            return "OMISSION", "high" if len(aw) >= 4 else "medium"
        return "WORD_CHOICE", "low"                 # 1-2 слова: нюанс, а не пропуск змісту
    if not aw:                                     # лише прибрано слова
        if all(plain(w) in CONNECTORS for w in bw):
            return "FUNCTION_WORDS", "high"
        if bw and all(plain(w) in ("я", "ти", "ми", "він", "вона", "вони", "це", "воно") for w in bw):
            return "PHRASING", "medium"            # зайвий займенник-підмет (калька з англійської)
        if any(w in names_set for w in bw):
            return "NAME_TERM", "medium"
        if len(bw) >= 3 or sum(len(w) for w in bw) >= 15:
            return "ADDITION", "high" if len(bw) >= 4 else "medium"
        return "WORD_CHOICE", "low"                 # 1-2 слова: нюанс, а не вигадка
    if [plain(w) for w in bw] == [plain(w) for w in aw]:
        return "TYPOGRAPHY", "high"                # лише апостроф/регістр/дефіс/пробіл
    # те саме слово/ім'я в іншому відмінку (Яґірінава → Яґірінаві, Плащ → Плаща)
    if len(bw) == 1 and len(aw) == 1 and bw[0][:1].isupper() and aw[0][:1].isupper():
        pb0, pa0 = plain(bw[0]), plain(aw[0])
        k0 = 0
        while k0 < min(len(pb0), len(pa0)) and pb0[k0] == pa0[k0]:
            k0 += 1
        if k0 >= max(3, min(len(pb0), len(pa0)) - 2) and not end_gender_pair(bw[0], aw[0]):
            return "CASE_AGREEMENT", "high"
    # імена й терміни
    if any(w in names_set for w in aw) or any(w in names_set for w in bw):
        if len(bw) <= 3 and len(aw) <= 3:
            return "NAME_TERM", "high"
    if len(bw) == 1 and len(aw) == 1 and bw[0][:1].isupper() and aw[0][:1].isupper() and bw[0].lower() not in CONNECTORS:
        import difflib
        pb0, pa0 = plain(bw[0]), plain(aw[0])
        k0 = 0
        while k0 < min(len(pb0), len(pa0)) and pb0[k0] == pa0[k0]:
            k0 += 1
        if difflib.SequenceMatcher(None, pb0, pa0).ratio() >= 0.6 and not end_gender_pair(bw[0], aw[0]):
            if k0 >= min(len(pb0), len(pa0)) - 2:
                return "CASE_AGREEMENT", "medium"       # те саме ім'я в іншому відмінку (Яґірінава → Яґірінаві)
            if not parses(bw[0])[0].is_known or not parses(aw[0])[0].is_known:
                return "NAME_TERM", "medium"
    # рід: у зміненому місці всі слова про особу змінили рід (старим знайомим → давньою знайомою)
    if len(bw) <= 6 and len(aw) <= 6 and gender_flip(bw, aw):
        return "GENDER", "medium"
    # звертання ти/ви
    bset, aset = {plain(w) for w in bw}, {plain(w) for w in aw}
    if (bset & VY and aset & TY) or (bset & TY and aset & VY):
        return "ADDRESS", "high"
    if len(bw) == 1 and len(aw) == 1:
        b, a = bw[0], aw[0]
        pb, pa, same = best_pair(b, a)
        for grp_b, grp_a in GENDER_PRON:
            if (plain(b) in grp_b and plain(a) in grp_a) or (plain(b) in grp_a and plain(a) in grp_b):
                return "GENDER", "high"
        if plain(b) in INTERJ or plain(a) in INTERJ or "INTJ" in pb.tag or "INTJ" in pa.tag:
            return "INTERJECTION", "high"
        if is_function(pb, b) and is_function(pa, a):
            return "FUNCTION_WORDS", "high"
        if plain(b) in ("в", "у", "з", "із", "зі", "й", "і", "та") and plain(a) in ("в", "у", "з", "із", "зі", "й", "і", "та"):
            return "TYPOGRAPHY" if plain(b) in ("в", "у", "з", "із", "зі") else "FUNCTION_WORDS", "high"
        # ти/ви у формах дієслова
        if same and ("2per" in pb.tag and "2per" in pa.tag) and ("plur" in pb.tag) != ("plur" in pa.tag):
            return "ADDRESS", "high"
        if end_gender_pair(b, a):
            return "GENDER", "high"
        if same:
            gb, ga = gender_of(pb), gender_of(pa)
            if gb and ga and gb != ga:
                return "GENDER", "high"
            tb, ta = tense(pb, b), tense(pa, a)
            if tb and ta and tb != ta:
                return "TENSE_ASPECT", "high"
            return "CASE_AGREEMENT", "high"
        # різні леми: ті самі корені → форма слова; інакше інше слово
        k = 0
        pb_, pa_ = plain(b), plain(a)
        while k < min(len(pb_), len(pa_)) and pb_[k] == pa_[k]:
            k += 1
        if k >= max(4, min(len(pb_), len(pa_)) - 3):
            tb, ta = tense(pb, b), tense(pa, a)
            if tb and ta and tb != ta:
                return "TENSE_ASPECT", "medium"
            if is_verbish(pb, b) and is_verbish(pa, a):
                return "TENSE_ASPECT", "medium"      # той самий корінь, інша форма/вид дієслова
            return "CASE_AGREEMENT", "medium"
        if "PREP" in pb.tag and "PREP" in pa.tag:
            return "CASE_AGREEMENT", "medium"
        return "WORD_CHOICE", "high"
    # кілька слів: зайвий займенник-підмет на початку (калька з англійського «I know» → «Знаю»)
    SUBJ = ("я", "ти", "ми", "він", "вона", "вони", "воно", "це", "ви")
    if len(bw) >= 2 and plain(bw[0]) in SUBJ and plain(bw[0]) not in {plain(x) for x in aw[:1]}:
        rest_b, rest_a = [parses(w)[0].normal_form for w in bw[1:]], [parses(w)[0].normal_form for w in aw]
        if rest_b[:len(rest_a)] == rest_a[:len(rest_b)] or set(rest_b) & set(rest_a):
            return "PHRASING", "medium"
    # кілька слів
    if len(bw) <= 3 and len(aw) <= 3:
        if bset <= CONNECTORS and aset <= CONNECTORS:
            return "FUNCTION_WORDS", "high"
        # той самий набір слів інакше відмінений: форми слів у фразі
        pbs, pas = [parses(w)[0].normal_form for w in bw], [parses(w)[0].normal_form for w in aw]
        if sorted(pbs) == sorted(pas):
            return "CASE_AGREEMENT", "medium"
        return "WORD_CHOICE", "medium"
    return "PHRASING", "medium"


def paragraph_gender_flip(raw: str, final: str) -> bool:
    """Чи змінився рід між Lapa й фіналом: слово з «було» має в «стало» однокореневу пару, що відрізняється лише родовим закінченням
    (знайомим → знайомою, зайшов → зайшла, молодшим → молодшою). Знаходить і те, що атомарний диф розірвав на шматки."""
    rw = {plain(w) for w in WORD.findall(raw)}
    fw = {plain(w) for w in WORD.findall(final)}
    return any(end_gender_pair(x, y) for x in rw - fw for y in fw - rw if len(x) > 3 and len(y) > 3)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    names_set = names()
    texts = {}
    for l in (DATASET / "examples.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(l)
        texts[e["id"]] = (e["lapa_raw"], e["final"])
    edits = [json.loads(l) for l in (DATASET / "edits.jsonl").read_text(encoding="utf-8").splitlines()]
    by_par: dict[str, list[dict]] = defaultdict(list)
    with open(DATASET / "edits_classified.jsonl", "w", encoding="utf-8") as f:
        for e in edits:
            cls, conf = classify(e["before"], e["after"], names_set)
            e = {**e, "class": cls, "group": CLASSES[cls][0], "confidence": conf}
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
            by_par[e["id"]].append(e)
    examples = [json.loads(l) for l in (DATASET / "examples.jsonl").read_text(encoding="utf-8").splitlines()]
    stats = {"edits": Counter(), "edits_review": Counter(), "paragraphs_with_class": Counter(), "paragraphs_with_class_review": Counter(),
             "confidence": Counter()}
    with open(DATASET / "paragraphs_classified.jsonl", "w", encoding="utf-8") as f:
        for ex in examples:
            es = by_par.get(ex["id"], [])
            rev = [e for e in es if e["stage"] == "review"]
            classes = {e["class"] for e in es}
            rev_classes = {e["class"] for e in rev}
            if rev and paragraph_gender_flip(*texts[ex["id"]]):
                rev_classes.add("GENDER")
                classes.add("GENDER")
            classes, rev_classes = sorted(classes), sorted(rev_classes)
            # абзаци з майже повним переписом: основним вважаємо PHRASING/MEANING, а не десятки дрібних шматків
            primary = Counter(e["class"] for e in rev).most_common(1)[0][0] if rev else (Counter(e["class"] for e in es).most_common(1)[0][0] if es else None)
            if "rewritten" in ex["hints"]:
                primary = "PHRASING"
            f.write(json.dumps({"id": ex["id"], "chapter": ex["chapter"], "classes": classes, "review_classes": rev_classes,
                                "primary_class": primary, "hints": ex["hints"], "n_edits": len(es)}, ensure_ascii=False) + "\n")
            for c in classes:
                stats["paragraphs_with_class"][c] += 1
            for c in rev_classes:
                stats["paragraphs_with_class_review"][c] += 1
    for e in (json.loads(l) for l in (DATASET / "edits_classified.jsonl").read_text(encoding="utf-8").splitlines()):
        stats["edits"][e["class"]] += 1
        stats["confidence"][e["confidence"]] += 1
        if e["stage"] == "review":
            stats["edits_review"][e["class"]] += 1
    out = {k: dict(v.most_common()) for k, v in stats.items()}
    (DATASET / "class_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
