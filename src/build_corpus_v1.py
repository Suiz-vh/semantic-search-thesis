"""Bangun corpus dataset primer dari repo dokumentasi open-license."""
import hashlib
import html
import json
import random
import re
import subprocess
from collections import defaultdict
from datetime import date
from pathlib import Path

RAW = Path("dataset/raw")
OUT_DIR = Path("dataset/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_WORDS, MAX_WORDS, DROP_BELOW = 100, 300, 40
SEED = 42
TODAY = date.today().isoformat()

SOURCES = [
    dict(key="py", domain="python", name="Python 3 Documentation", dir="cpython", fmt="rst",
         globs=["Doc/tutorial/**/*.rst", "Doc/howto/**/*.rst", "Doc/faq/**/*.rst"],
         license="PSF License", quota=800),
    dict(key="pg", domain="database", name="PostgreSQL Documentation", dir="postgres", fmt="sgml",
         globs=["doc/src/sgml/*.sgml", "doc/src/sgml/ref/*.sgml"],
         license="PostgreSQL License", quota=800),
    dict(key="mdn", domain="webdev", name="MDN Web Docs", dir="mdn-content", fmt="mdn",
         globs=["files/en-us/**/*.md"], license="CC BY-SA 2.5+", quota=800),
    dict(key="pgit", domain="software_eng", name="Pro Git (2nd ed.)", dir="progit2", fmt="adoc",
         globs=["book/**/*.asc"], license="CC BY-NC-SA 3.0", quota=400),
    dict(key="ghd", domain="software_eng", name="GitHub Docs", dir="github-docs", fmt="ghmd",
         globs=["content/**/*.md"], license="CC BY 4.0", quota=400),
]


# ---------- pembersih teks ----------
def clean(t, strip_html=True):
    t = re.sub(r"\{\{\s*\w+\(\s*[\"']([^\"']+)[\"'][^)]*\)\s*\}\}", r"\1", t)  # makro MDN
    t = re.sub(r"\{\{.*?\}\}", "", t)
    t = re.sub(r"\{%.*?%\}", "", t)                       # Liquid (GitHub Docs)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)            # gambar markdown
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)        # link markdown
    if strip_html:                                        # hapus tag HTML di luar `code`
        parts = t.split("`")
        for i in range(0, len(parts), 2):
            parts[i] = re.sub(r"<[^>]+>", "", parts[i])
        t = "`".join(parts)
    t = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", t)
    t = t.replace("`", "")
    return re.sub(r"\s+", " ", t).strip()


class Collector:
    """Menampung (judul_bagian, [paragraf]) dari satu dokumen."""

    def __init__(self, title, strip_html=True):
        self.cur, self.strip_html = title, strip_html
        self.sections, self.paras = [], []

    def _flush(self):
        if self.paras:
            self.sections.append((self.cur, self.paras))
        self.paras = []

    def heading(self, h):
        self._flush()
        h = clean(h, self.strip_html)
        if h:
            self.cur = h

    def para(self, p):
        p = clean(p, self.strip_html)
        if len(p.split()) >= 5:
            self.paras.append(p)

    def done(self):
        self._flush()
        return self.sections


# ---------- parser per format ----------
def front_matter(text):
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.S)
    meta = {}
    if not m:
        return meta, text
    for line in m.group(1).splitlines():
        if re.match(r"^[A-Za-z_-]+:", line):
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip("'\"")
    return meta, text[m.end():]


def parse_md(text, rel, kind):
    meta, body = front_matter(text)
    c = Collector(meta.get("title", Path(rel).stem))
    body = re.sub(r"^(```|~~~).*?^\1[^\n]*$", "", body, flags=re.S | re.M)  # buang blok kode
    for block in re.split(r"\n\s*\n", body):
        buf = []
        for line in block.splitlines():
            s = line.strip()
            if s.startswith("#"):
                if buf:
                    c.para(" ".join(buf))
                    buf = []
                c.heading(s.lstrip("#"))
            elif s.startswith("|") or s.startswith("<!--"):
                continue
            else:
                s = re.sub(r"^(>\s*)?(\[![A-Za-z]+\]\s*)?", "", s)
                s = re.sub(r"^([-*+]|\d+\.)\s+", "", s)
                buf.append(s)
        if buf:
            c.para(" ".join(buf))
    if kind == "mdn":
        url = "https://developer.mozilla.org/en-US/docs/" + meta.get("slug", "")
    else:
        path = rel.removeprefix("content/").removesuffix(".md").removesuffix("/index")
        url = "https://docs.github.com/en/" + path
    return c.done(), url


RST_LINE = re.compile(r'^([=\-~^"#*+`:.\'_])\1{2,}\s*$')


def rst_inline(t):
    t = re.sub(r"`([^`<]+?)\s*<[^>]+>`_{1,2}", r"\1", t)
    t = re.sub(r":[\w:+-]+:`~?!?([^`<]*?)(?:\s*<[^>]*>)?`", r"\1", t)
    return re.sub(r"::\s*$", ":", t)


def parse_rst(text, rel):
    c = Collector(Path(rel).stem, strip_html=False)
    for block in re.split(r"\n\s*\n", text):
        lines = block.rstrip().splitlines()
        if not lines or lines[0].startswith(".. ") or lines[0].strip() == "..":
            continue                                     # direktif / komentar
        if all(l[:1].isspace() for l in lines):
            continue                                     # blok kode / literal
        if len(lines) == 2 and RST_LINE.match(lines[1]):
            c.heading(lines[0]); continue
        if len(lines) == 3 and RST_LINE.match(lines[0]) and RST_LINE.match(lines[2]):
            c.heading(lines[1]); continue
        if len(lines) == 1 and RST_LINE.match(lines[0]):
            continue
        s = " ".join(re.sub(r"^\s*([-*+]|\d+\.|#\.)\s+", "", l) for l in lines)
        if s.startswith(":"):
            continue
        c.para(rst_inline(s))
    url = "https://docs.python.org/3/" + rel.removeprefix("Doc/").removesuffix(".rst") + ".html"
    return c.done(), url


GENERIC = {"Description", "Parameters", "Notes", "Examples", "Example", "Compatibility",
           "See Also", "Synopsis", "Outputs", "Usage", "Options", "Environment", "Diagnostics"}


def sgml_text(s):
    s = s.replace("&postgres;", "PostgreSQL")
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    return re.sub(r"&\w+;", "", s)


def parse_sgml(text, rel):
    c = Collector(Path(rel).stem, strip_html=False)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    idm = re.search(r'<(?:chapter|appendix|refentry|sect1)\b[^>]*?\b(?:xml:)?id="([^"]+)"', text)
    url = (f"https://www.postgresql.org/docs/current/{idm.group(1)}.html"
           if idm else "https://www.postgresql.org/docs/current/")
    main = Path(rel).stem
    pat = r"<title>(.*?)</title>|<refname>(.*?)</refname>|<para>(.*?)</para>"
    for m in re.finditer(pat, text, re.S):
        if m.group(3) is None:
            h = sgml_text(m.group(1) or m.group(2)).strip()
            if h in GENERIC:
                h = f"{main} - {h}"
            else:
                main = h
            c.heading(h)
        else:
            p = re.sub(r"<(programlisting|screen|synopsis|literallayout|table|informaltable)\b[^>]*>.*?</\1>",
                       " ", m.group(3), flags=re.S)
            c.para(sgml_text(p))
    return c.done(), url


def adoc_inline(t):
    t = re.sub(r"(?:link:|https?://)\S*?\[([^\]]*)\]", r"\1", t)
    t = re.sub(r"<<[^,>]*,([^>]*)>>", r"\1", t)
    return re.sub(r"<<[^>]*>>", "", t)


def parse_adoc(text, rel):
    c = Collector(Path(rel).stem, strip_html=False)
    kept, in_block = [], False
    for line in text.splitlines():
        s = line.strip()
        if s in ("----", "...."):                        # blok kode / literal
            in_block = not in_block
            continue
        if in_block:
            continue
        if (s.startswith(("//", "include::", "image::", "[[", ":"))
                or (s.startswith("[") and s.endswith("]"))
                or (s.startswith(".") and not s.startswith(".."))):
            kept.append("")
            continue
        kept.append(line)
    for block in re.split(r"\n\s*\n", "\n".join(kept)):
        buf = []
        for line in block.splitlines():
            if re.match(r"^=+\s+\S", line):
                if buf:
                    c.para(adoc_inline(" ".join(buf)))
                    buf = []
                c.heading(line.lstrip("= "))
            elif line.strip() in ("====", "____", "****", "--", "++++"):
                continue
            elif re.match(r"^(NOTE|TIP|WARNING|IMPORTANT|CAUTION):\s", line):
                buf.append(line.split(":", 1)[1])
            else:
                buf.append(re.sub(r"^\s*(\*+|\d+\.)\s+", "", line))
        if buf:
            c.para(adoc_inline(" ".join(buf)))
    return c.done(), "https://git-scm.com/book/en/v2"


PARSERS = {
    "rst": parse_rst,
    "sgml": parse_sgml,
    "adoc": parse_adoc,
    "mdn": lambda t, r: parse_md(t, r, "mdn"),
    "ghmd": lambda t, r: parse_md(t, r, "gh"),
}


# ---------- pemotongan passage ----------
def split_long(p):
    if len(p.split()) <= MAX_WORDS:
        return [p]
    out, cur, n = [], [], 0
    for s in re.split(r"(?<=[.!?])\s+", p):
        w = len(s.split())
        if cur and n + w > MAX_WORDS:
            out.append(" ".join(cur)); cur, n = [], 0
        cur.append(s); n += w
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_section(paras):
    chunks, cur, n = [], [], 0
    for p in paras:
        for piece in split_long(p):
            w = len(piece.split())
            if cur and n + w > MAX_WORDS:
                chunks.append(" ".join(cur)); cur, n = [], 0
            cur.append(piece); n += w
            if n >= MIN_WORDS:
                chunks.append(" ".join(cur)); cur, n = [], 0
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def commit_of(d):
    try:
        return subprocess.check_output(["git", "-C", str(d), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def main():
    rng = random.Random(SEED)
    seen, final, report = set(), [], []

    for src in SOURCES:
        base = RAW / src["dir"]
        if not base.exists():
            print(f"[SKIP] {src['name']}: folder {base} tidak ditemukan")
            continue
        commit = commit_of(base)
        files = sorted({p for g in src["globs"] for p in base.glob(g)})
        pool, errors = [], 0
        for path in files:
            rel = path.relative_to(base).as_posix()
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
                sections, url = PARSERS[src["fmt"]](text, rel)
            except Exception:
                errors += 1
                continue
            for title, paras in sections:
                for chunk in chunk_section(paras):
                    if len(chunk.split()) < DROP_BELOW:
                        continue
                    h = hashlib.md5(chunk.lower().encode()).hexdigest()
                    if h in seen:
                        continue
                    seen.add(h)
                    pool.append(dict(domain=src["domain"], source=src["name"], title=title,
                                     url=url, license=src["license"], file=rel,
                                     retrieved=TODAY, commit=commit, text=chunk))
        avail = len(pool)
        if avail > src["quota"]:
            idx = sorted(rng.sample(range(avail), src["quota"]))
            pool = [pool[i] for i in idx]
        elif avail < src["quota"]:
            print(f"[WARN] {src['name']}: hanya {avail} passage tersedia (target {src['quota']})")
        for i, rec in enumerate(pool, 1):
            final.append({"id": f"{src['key']}_{i:05d}", **rec})
        report.append((src, commit, len(files), errors, avail, len(pool)))

    with open(OUT_DIR / "corpus.jsonl", "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by = defaultdict(list)
    for r in final:
        by[r["domain"]].append(len(r["text"].split()))
    print(f"\n{'domain':<14}{'passages':>9}{'avg':>7}{'min':>6}{'max':>6}")
    for d, ws in by.items():
        print(f"{d:<14}{len(ws):>9}{sum(ws)/len(ws):>7.0f}{min(ws):>6}{max(ws):>6}")
    print(f"{'TOTAL':<14}{len(final):>9}")

    with open("dataset/SOURCES.md", "w", encoding="utf-8") as f:
        f.write(f"# Sumber dataset\n\nDiambil pada: {TODAY}\n\n")
        f.write("| Sumber | Domain | Lisensi | Commit | File | Error | Tersedia | Dipakai |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for src, commit, nfiles, errs, avail, used in report:
            f.write(f"| {src['name']} | {src['domain']} | {src['license']} | {commit} "
                    f"| {nfiles} | {errs} | {avail} | {used} |\n")
    print("\nSelesai: dataset/processed/corpus.jsonl dan dataset/SOURCES.md")


if __name__ == "__main__":
    main()
