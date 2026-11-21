"""Turn the raw public files in data/raw into section-aware chunks and exact code indexes.

Outputs (deterministic, so gold-set chunk ids stay stable):
  data/processed/chunks.jsonl   one {"id","plan","section","text"} per line
  data/processed/codes.json     {"HCPCS": {code: desc}, "CARC": {...}, "RARC": {...}}
"""
import html
import json
import re
import zipfile
from pathlib import Path

from pypdf import PdfReader

RAW = Path(__file__).parent / "data" / "raw"
OUT = Path(__file__).parent / "data" / "processed"

# plan id -> (file, human name). The plan id is the scope key for retrieval and the cache.
PLANS = {
    "medicare": ("10050-medicare-and-you.pdf", "Medicare & You 2027 (Original Medicare / Medicare Advantage)"),
    "cms_sample_ppo": ("Sample-Completed-SBC-Accessible-Format-01-2020.pdf", "CMS sample SBC: Insurance Company 1 Plan Option 1 (PPO)"),
    "nyship_hmo210": ("nyship-highmark-hmo-sbc-2026.pdf", "NYSHIP Highmark Blue Shield NY State Employees HMO 210 (2026)"),
    "njshbp_aetna_hmo10": ("njshbp-sbc078-2026.pdf", "NJ SHBP Aetna Select HMO 10 (2026)"),
}

MAX_WORDS = 180

# Every SBC uses the same federally mandated template, so its section headings are fixed text.
SBC_SECTIONS = [
    ("deductible", r"What is the overall deductible"),
    ("pre_deductible_services", r"Are there services covered before"),
    ("other_deductibles", r"Are there other deductibles"),
    ("oop_limit", r"What is the out-of-pocket limit"),
    ("oop_excluded", r"What is not included in the out-of-pocket limit"),
    ("network", r"Will you pay less if you use a network"),
    ("referral", r"Do you need a referral"),
    ("office_visit", r"If you visit a health care provider"),
    ("tests", r"If you have a test"),
    ("drugs", r"If you need drugs"),
    ("outpatient_surgery", r"If you have outpatient surgery"),
    ("emergency", r"If you need immediate medical attention"),
    ("hospital_stay", r"If you have a hospital stay"),
    ("mental_health", r"If you need mental health"),
    ("pregnancy", r"If you are pregnant"),
    ("recovery_special_needs", r"If you need help recovering"),
    ("child_dental_eye", r"If your child needs dental"),
    ("excluded_services", r"Excluded Services & Other Covered Services"),
    ("continue_coverage", r"Your Rights to Continue Coverage"),
    ("grievance_appeals", r"Your Grievance and Appeals Rights"),
    ("coverage_examples", r"About these Coverage Examples"),
]

SKIP_MEDICARE = {"Contents", "Index of topics", "Go digital!"}


def _norm(s):
    return re.sub(r"\s+", " ", s).strip()


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:50]


def _windows(words):
    """Split a section into roughly equal pieces of at most MAX_WORDS words."""
    n = max(1, -(-len(words) // MAX_WORDS))
    size = -(-len(words) // n)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def _emit(plan, section, title, text, seen):
    words = text.split()
    if len(words) < 5:
        return []
    out = []
    for i, piece in enumerate(_windows(words)):
        cid = f"{plan}:{section}:{i}"
        while cid in seen:  # repeated heading in one doc
            cid += "b"
        seen.add(cid)
        out.append({"id": cid, "plan": plan, "section": title, "text": f"{title}. {piece}"})
    return out


def chunk_sbc(plan, path):
    text = _norm(" ".join(p.extract_text() or "" for p in PdfReader(path).pages))
    starts = []
    for key, pat in SBC_SECTIONS:
        m = re.search(pat.replace(" ", r"\s+"), text, re.I)
        if m:
            starts.append((m.start(), key))
    starts.sort()
    seen, chunks = set(), []
    if starts and starts[0][0] > 0:
        chunks += _emit(plan, "overview", "Plan overview", text[:starts[0][0]], seen)
    for (s, key), nxt in zip(starts, starts[1:] + [(len(text), None)]):
        chunks += _emit(plan, key, key.replace("_", " ").capitalize(), text[s:nxt[0]], seen)
    return chunks


def chunk_medicare(plan, path):
    """Sections come from the PDF's own bookmark outline: title + page, located in the page text."""
    r = PdfReader(path)
    pages = [_norm(p.extract_text() or "") for p in r.pages]
    offsets, full = [], ""
    for p in pages:
        offsets.append(len(full))
        full += p + " "

    marks = []  # (char offset, title)

    def walk(items):
        for it in items:
            if isinstance(it, list):
                walk(it)
                continue
            title = _norm(it.title).replace("Preventive service ", "")
            pg = r.get_destination_page_number(it)
            hit = full.find(title, offsets[pg])
            ok = 0 <= hit < offsets[pg] + len(pages[pg])
            marks.append((hit if ok else offsets[pg], title))

    walk(r.outline)
    marks = sorted(set(marks))
    seen, chunks = set(), []
    for (s, title), nxt in zip(marks, marks[1:] + [(len(full), None)]):
        if title in SKIP_MEDICARE or len(title) == 1:  # contents + A-Z index letters
            continue
        chunks += _emit(plan, _slug(title), title, full[s:nxt[0]], seen)
    return chunks


def load_codes():
    codes = {"HCPCS": {}, "CARC": {}, "RARC": {}}
    # HCPCS Level II fixed-width record: code in cols 1-5, sequence 6-10, record id 11, long desc 12-91.
    with zipfile.ZipFile(RAW / "hcpcs_oct2026.zip") as z:
        name = next(n for n in z.namelist() if n.endswith(".txt") and "ANWEB" in n)
        for line in z.read(name).decode("latin-1").splitlines():
            code, rec, desc, term = line[0:5].strip(), line[10:11], line[11:91].strip(), line[284:292].strip()
            if not code:
                continue
            if rec == "3":  # first line of a long description
                codes["HCPCS"][code] = desc + (f" [terminated {term[:4]}-{term[4:6]}-{term[6:]}]" if term else "")
            elif rec == "4" and code in codes["HCPCS"]:  # continuation line
                codes["HCPCS"][code] += " " + desc
    # X12 CARC / RARC public lists (saved HTML tables: <td class="code">..</td><td class="description">..)
    row = re.compile(r'<td class="code">(.*?)</td>\s*<td class="description">(.*?)(?:<span class="dates">(.*?)</span>|</td>)', re.S)
    for system, f in [("CARC", "x12_carc.html"), ("RARC", "x12_rarc.html")]:
        for code, desc, dates in row.findall((RAW / f).read_text(encoding="utf8")):
            stop = re.search(r"Stop: ([\d/]+)", dates)
            desc = _norm(html.unescape(re.sub("<[^>]+>", " ", desc)))
            codes[system][_norm(html.unescape(code))] = desc + (f" [deactivated {stop.group(1)}]" if stop else "")
    return codes


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = []
    for plan, (f, _) in PLANS.items():
        chunks += (chunk_medicare if plan == "medicare" else chunk_sbc)(plan, RAW / f)
    with open(OUT / "chunks.jsonl", "w") as fh:
        for c in chunks:
            fh.write(json.dumps(c) + "\n")
    (OUT / "codes.json").write_text(json.dumps(load_codes()))


def load():
    if not ((OUT / "chunks.jsonl").exists() and (OUT / "codes.json").exists()):
        build()
    chunks = [json.loads(l) for l in open(OUT / "chunks.jsonl")]
    return chunks, json.loads((OUT / "codes.json").read_text())


if __name__ == "__main__":
    build()
    chunks, codes = load()
    print(len(chunks), "chunks;", {k: len(v) for k, v in codes.items()}, "codes")
