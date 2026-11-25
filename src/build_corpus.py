"""Bangun corpus dataset primer dari repo dokumentasi open-license (v2)."""
import hashlib
import html
import json
import random
import re
import subprocess
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

RAW = Path("dataset/raw")
OUT_DIR = Path("dataset/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_WORDS, MAX_WORDS, DROP_BELOW = 100, 300, 40
DOMAIN_TARGET = 800
SEED = 42
TODAY = date.today().isoformat()
CODE_MARK = "@@CODE@@"

SOURCES = [
    dict(key="py", domain="python", name="Python 3 Documentation", dir="cpython", fmt="rst",
         globs=["Doc/tutorial/**/*.rst", "Doc/howto/**/*.rst", "Doc/faq/**/*.rst"],
         license="PSF License", quota=800, exclude=[]),
    dict(key="pg", domain="database", name="PostgreSQL Documentation", dir="postgres", fmt="sgml",
         globs=["doc/src/sgml/*.sgml", "doc/src/sgml/ref/*.sgml"],
         license="PostgreSQL License", quota=800,
         exclude=["release", "catalogs.sgml", "views.sgml", "errcodes", "keywords",
                  "docguide", "sourcerepo", "acronyms", "glossary"]),
    dict(key="mdn", domain="webdev", name="MDN Web Docs", dir="mdn-content", fmt="mdn",
         globs=["files/en-us/**/*.md"], license="CC BY-SA 2.5+", quota=800, exclude=[]),
    dict(key="pgit", domain="software_eng", name="Pro Git (2nd ed.)", dir="progit2", fmt="adoc",
         globs=["book/**/*.asc"], license="CC BY-NC-SA 3.0", quota=400, exclude=[]),
    dict(key="ghd", domain="software_eng", name="GitHub Docs", dir="github-docs", fmt="ghmd",
         globs=["content/**/*.md"], license="CC BY 4.0", quota=400, exclude=["README.md"]),
]

# ---------- pengganti makro / variabel ----------
GH_VARS = {
    "prodname_dotcom": "GitHub", "prodname_github": "GitHub",
    "prodname_ghe_cloud": "GitHub Enterprise Cloud",
    "prodname_ghe_server": "GitHub Enterprise Server",
    "prodname_enterprise": "GitHub Enterprise",
    "prodname_free_user": "GitHub Free", "prodname_pro": "GitHub Pro",
    "prodname_team": "GitHub Team", "prodname_copilot": "GitHub Copilot",
    "prodname_actions": "GitHub Actions", "prodname_pages": "GitHub Pages",
    "prodname_codespaces": "GitHub Codespaces", "prodname_cli": "GitHub CLI",
    "prodname_github_cli": "GitHub CLI", "prodname_desktop": "GitHub Desktop",
    "prodname_mobile": "GitHub Mobile", "prodname_dependabot": "Dependabot",
    "prodname_vscode": "Visual Studio Code", "prodname_vs": "Visual Studio",
}

XREF_MACROS = {"domxref", "jsxref", "cssxref", "htmlelement", "htmlattrxref", "glossary",
               "httpheader", "httpmethod", "httpstatus", "svgelement", "svgattr",
               "mathmlelement", "event"}

MACRO = re.compile(r"\{\{\s*([A-Za-z_][\w-]*)\s*(?:\((.*?)\))?\s*\}\}", re.S)


def _macro(m):
    name = m.group(1).lower()
    if name not in XREF_MACROS or not m.group(2):
        return ""
    args = [a or b for a, b in re.findall(r'"([^"]*)"|\'([^\']*)\'', m.group(2))]
    if not args:
        return ""
    if name == "htmlelement":
        return f"`<{args[0]}>`"
    return args[1] if len(args) > 1 and args[1] else args[0]


def _liquid_data(m):
    return GH_VARS.get(m.group(1).split(".")[-1], "")


def _autotitle(m):
    seg = m.group(1).rstrip("/").split("/")[-1].split("#")[0]
    seg = seg.replace("-", " ").replace("_", " ").strip()
    return f'"{seg.capitalize()}"' if seg else ""


# ---------- pembersih teks ----------
def clean(t, strip_html=True):
    t = MACRO.sub(_macro, t)
    t = re.sub(r"\{%-?\s*data\s+variables\.([\w.]+)\s*-?%\}", _liquid_data, t)
    t = re.sub(r"\{%.*?%\}", "", t, flags=re.S)
    t = re.sub(r"\[AUTOTITLE\]\(([^)]*)\)", _autotitle, t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    if strip_html:
        parts = t.split("`")
        for i in range(0, len(parts), 2):
            parts[i] = re.sub(r"<[^>]+>", "", parts[i])
        t = "`".join(parts)
    t = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", t)
    t = re.sub(r"(?<!\w)_([^_\n]+?)_(?!\w)", r"\1", t)
    t = t.replace("`", "")
    t = html.unescape(t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"(?<=\s)\(\s*(?:see|refer to)?\s*[:.]?\s*\)", "", t)
    return re.sub(r"\s+", " ", t).strip()


class Collector:
    """Menampung (judul_bagian, [paragraf atau None]) dari satu dokumen.
    None = tanda bahwa di titik itu ada blok kode yang dibuang."""

    def __init__(self, title, strip_html=True):
        self.strip_html = strip_html
        self.cur = clean(title, strip_html) or "Untitled"
        self.sections, self.paras = [], []

    def _flush(self):
        if any(self.paras):
            self.sections.append((self.cur, self.paras))
        self.paras = []

    def heading(self, h):
        self._flush()
        h = clean(h, self.strip_html)
        if len(h) >= 3 and re.search(r"[A-Za-z]", h):
            self.cur = h

    def para(self, p):
        p = clean(p, self.strip_html)
        if len(p.split()) >= 5:
            self.paras.append(p)

    def brk(self):
        if self.paras and self.paras[-1] is not None:
            self.paras.append(None)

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


FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?^[ \t]*\1[ \t]*$", re.S | re.M)


def parse_md(text, rel, kind):
    meta, body = front_matter(text)
    c = Collector(meta.get("title", Path(rel).stem))
    body = FENCE.sub(f"\n\n{CODE_MARK}\n\n", body)
    for block in re.split(r"\n\s*\n", body):
        if block.strip() == CODE_MARK:
            c.brk()
            continue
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
        if not lines:
            continue
        if lines[0].startswith(".. ") or lines[0].strip() == "..":
            c.brk()
            continue
        if all(l[:1].isspace() for l in lines) or lines[0].lstrip().startswith(">>>"):
            c.brk()
            continue
        if len(lines) == 2 and RST_LINE.match(lines[1]):
            c.heading(lines[0])
            continue
        if len(lines) == 3 and RST_LINE.match(lines[0]) and RST_LINE.match(lines[2]):
            c.heading(lines[1])
            continue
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


def _pg_xref(m):
    lid = m.group(1)
    if lid.startswith("sql-"):
        return lid[4:].replace("-", " ").upper()
    if lid.startswith("guc-"):
        return lid[4:].replace("-", "_")
    return ""


def sgml_text(s):
    s = re.sub(r'<xref\s+linkend="([^"]+)"\s*/?>', _pg_xref, s)
    s = s.replace("&postgres;", "PostgreSQL")
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    return re.sub(r"&\w+;", "", s)


def parse_sgml(text, rel):
    c = Collector(Path(rel).stem, strip_html=False)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    idm = re.search(r'<(?:chapter|appendix|refentry|sect1)\b[^>]*?\b(?:xml:)?id="([^"]+)"', text)
    url = (f"https://www.postgresql.org/docs/current/{idm.group(1)}.html"
           if idm else "https://www.postgresql.org/docs/current/")
    head = Path(rel).stem
    pending = ""
    pat = (r"<title>(.*?)</title>|<refname>(.*?)</refname>|"
           r"<term>(.*?)</term>|<para(?:\s[^>]*)?>(.*?)</para>")
    for m in re.finditer(pat, text, re.S):
        if m.group(4) is not None:
            raw = re.sub(r"<(programlisting|screen|synopsis|literallayout|table|informaltable)\b[^>]*>.*?</\1>",
                         f" {CODE_MARK} ", m.group(4), flags=re.S)
            parts = raw.split(CODE_MARK)
            for i, part in enumerate(parts):
                txt = sgml_text(part)
                if i == 0 and pending:
                    txt = f"{pending}: {txt}"
                    pending = ""
                c.para(txt)
                if i < len(parts) - 1:
                    c.brk()
        elif m.group(3) is not None:
            pending = re.sub(r"\s+", " ", sgml_text(m.group(3))).strip()
            if len(pending.split()) > 12:
                pending = ""
        else:
            h = re.sub(r"\s+", " ", sgml_text(m.group(1) or m.group(2))).strip()
            pending = ""
            if h in GENERIC:
                h = f"{head} - {h}"
            else:
                head = h
            c.heading(h)
    return c.done(), url


def _adoc_xref(m):
    inner = m.group(1)
    if "," in inner:
        return inner.split(",", 1)[1].strip()
    a = inner.split("#")[-1]
    a = re.sub(r"^_*(?:ch\d+[-_])?", "", a)
    words = re.sub(r"[_-]+", " ", a).strip()
    return f'"{words.title()}"' if words else ""


def adoc_inline(t):
    t = re.sub(r"<<([^>]*)>>", _adoc_xref, t)
    return re.sub(r"(?:link:|https?://)\S*?\[([^\]]*)\]", r"\1", t)


def parse_adoc(text, rel):
    c = Collector(Path(rel).stem, strip_html=False)
    kept, in_block = [], False
    for line in text.splitlines():
        s = line.strip()
        if s in ("----", "...."):
            if in_block:
                kept.extend(["", CODE_MARK, ""])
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
        if block.strip() == CODE_MARK:
            c.brk()
            continue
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
    return c.done(), ""


PARSERS = {
    "rst": parse_rst,
    "sgml": parse_sgml,
    "adoc": parse_adoc,
    "mdn": lambda t, r: parse_md(t, r, "mdn"),
    "ghmd": lambda t, r: parse_md(t, r, "gh"),
}


# ---------- pemotongan passage ----------
def strip_trailing_colon(text):
    sents = re.split(r"(?<=[.!?])\s+", text)
    if sents and sents[-1].endswith(":"):
        sents = sents[:-1]
    return " ".join(sents)


def prune_breaks(paras):
    """Di sekitar blok kode yang dibuang: buang kalimat pengantar berakhiran ':'
    dan paragraf lanjutan yang diawali huruf kecil."""
    out, after = [], False
    for p in paras:
        if p is None:
            if out:
                out[-1] = strip_trailing_colon(out[-1])
                if not out[-1]:
                    out.pop()
            after = True
            continue
        if after:
            after = False
            if p[:1].islower():
                continue
        out.append(p)
    return out


def split_long(p):
    if len(p.split()) <= MAX_WORDS:
        return [p]
    out, cur, n = [], [], 0
    for s in re.split(r"(?<=[.!?])\s+", p):
        w = len(s.split())
        if cur and n + w > MAX_WORDS:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += w
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_section(paras):
    chunks, cur, n = [], [], 0
    for p in paras:
        for piece in split_long(p):
            w = len(piece.split())
            if cur and n + w > MAX_WORDS:
                chunks.append(" ".join(cur))
                cur, n = [], 0
            cur.append(piece)
            n += w
            if n >= MIN_WORDS:
                chunks.append(" ".join(cur))
                cur, n = [], 0
    if cur:
        chunks.append(" ".join(cur))
    return chunks


# ---------- filter kualitas ----------
DANGLING = re.compile(
    r"\b(?:in|on|at|to|from|of|using|with|by|see|and|or|the|an?|is|are)\s+[.,;:)]"
    r"|\(\s*[,;.]|\bsee\s*\)|:\s+[.,;]"
)


def reject_reason(t):
    if re.search(r"</\w+>|/>|<\w+\s[^>]*=", t):
        return "html"
    sym = sum(t.count(ch) for ch in "{}<>;=|[]")
    if sym / max(len(t), 1) > 0.05:
        return "code"
    if DANGLING.search(t):
        return "dangling"
    if sum(ch.isalpha() for ch in t) / max(len(t), 1) < 0.6:
        return "low_alpha"
    return None


def commit_of(d):
    try:
        return subprocess.check_output(["git", "-C", str(d), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def main():
    rng = random.Random(SEED)
    seen = set()
    pools, meta = {}, {}

    for src in SOURCES:
        base = RAW / src["dir"]
        if not base.exists():
            print(f"[SKIP] {src['name']}: folder {base} tidak ditemukan")
            continue
        commit = commit_of(base)
        files = sorted({p for g in src["globs"] for p in base.glob(g)})
        files = [p for p in files
                 if not any(x in p.relative_to(base).as_posix() for x in src["exclude"])]
        pool, errors, rejects = [], 0, Counter()
        for path in files:
            rel = path.relative_to(base).as_posix()
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
                sections, url = PARSERS[src["fmt"]](text, rel)
            except Exception:
                errors += 1
                continue
            if src["fmt"] == "adoc":
                url = f"https://github.com/progit/progit2/blob/{commit}/{rel}"
            for title, paras in sections:
                for chunk in chunk_section(prune_breaks(paras)):
                    if len(chunk.split()) < DROP_BELOW:
                        continue
                    why = reject_reason(chunk)
                    if why:
                        rejects[why] += 1
                        continue
                    h = hashlib.md5(chunk.lower().encode()).hexdigest()
                    if h in seen:
                        continue
                    seen.add(h)
                    pool.append(dict(domain=src["domain"], source=src["name"], title=title,
                                     url=url, license=src["license"], file=rel,
                                     retrieved=TODAY, commit=commit, text=chunk))
        pools[src["key"]] = pool
        meta[src["key"]] = (commit, len(files), errors, rejects)

    # jatah per sumber, kekurangan ditambal dari sumber lain di domain yang sama
    takes = {k: min(len(p), s["quota"]) for s in SOURCES if (k := s["key"]) in pools
             for p in [pools[k]]}
    for domain in sorted({s["domain"] for s in SOURCES}):
        members = [s for s in SOURCES if s["domain"] == domain and s["key"] in pools]
        short = DOMAIN_TARGET - sum(takes[s["key"]] for s in members)
        for s in members:
            if short <= 0:
                break
            add = min(len(pools[s["key"]]) - takes[s["key"]], short)
            takes[s["key"]] += add
            short -= add
        if short > 0:
            print(f"[WARN] domain {domain}: kurang {short} passage dari target {DOMAIN_TARGET}")

    final = []
    for src in SOURCES:
        k = src["key"]
        if k not in pools:
            continue
        idx = list(range(len(pools[k])))
        rng.shuffle(idx)
        for i, j in enumerate(sorted(idx[:takes[k]]), 1):
            final.append({"id": f"{k}_{i:05d}", **pools[k][j]})

    with open(OUT_DIR / "corpus.jsonl", "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{'sumber':<26}{'file':>6}{'lolos':>7}{'dipakai':>9}  ditolak")
    for src in SOURCES:
        k = src["key"]
        if k in pools:
            commit, nf, errs, rej = meta[k]
            print(f"{src['name']:<26}{nf:>6}{len(pools[k]):>7}{takes[k]:>9}  {dict(rej)}"
                  + (f"  error={errs}" if errs else ""))

    by = defaultdict(list)
    for r in final:
        by[r["domain"]].append(len(r["text"].split()))
    print(f"\n{'domain':<14}{'passages':>9}{'avg':>7}{'min':>6}{'max':>6}")
    for d, ws in by.items():
        print(f"{d:<14}{len(ws):>9}{sum(ws)/len(ws):>7.0f}{min(ws):>6}{max(ws):>6}")
    print(f"{'TOTAL':<14}{len(final):>9}")

    with open("dataset/SOURCES.md", "w", encoding="utf-8") as f:
        f.write(f"# Sumber dataset\n\nDiambil pada: {TODAY}\n\n")
        f.write("| Sumber | Domain | Lisensi | Commit | File | Error | Lolos filter | Dipakai | Ditolak filter |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for src in SOURCES:
            k = src["key"]
            if k in pools:
                commit, nf, errs, rej = meta[k]
                f.write(f"| {src['name']} | {src['domain']} | {src['license']} | {commit} | {nf} "
                        f"| {errs} | {len(pools[k])} | {takes[k]} | {dict(rej)} |\n")
    print("\nSelesai: dataset/processed/corpus.jsonl dan dataset/SOURCES.md")


if __name__ == "__main__":
    main()
