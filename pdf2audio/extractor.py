"""PDF text extraction and cleaning for audio narration."""

import re
from dataclasses import dataclass, field

import pymupdf
import pymupdf4llm

from pdf2audio import equations, fallback


@dataclass
class TextSegment:
    text: str
    segment_type: str  # 'heading' or 'paragraph'
    heading_level: int = 0


TABLE_OMITTED = "Table omitted."


def _blank_missed_tables(page):
    """Replace tables the layout model misses with the words "Table omitted.", in the
    in-memory document. find_tables also fires on boxed banners and diagrams, so a hit
    counts only with two or more rows and columns, mostly filled cells, and some numbers."""
    rects = []
    for table in page.find_tables().tables:
        cells = [str(c).strip() for row in table.extract() for c in row if c is not None]
        filled = [c for c in cells if c]
        numbers = re.findall(r"\d+(?:\.\d+)?", " ".join(filled))
        if table.row_count >= 2 and table.col_count >= 2 and len(filled) >= 0.5 * len(cells) and len(numbers) >= 3:
            rects.append(pymupdf.Rect(table.bbox))
    if not rects:
        return
    for r in rects:
        page.add_redact_annot(r)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
    for r in rects:
        page.insert_text((r.x0, r.y0 + 10), TABLE_OMITTED, fontsize=9)


def extract_pdf(pdf_path, start_page=None, end_page=None):
    """Return the document as markdown, with a marker where each display equation
    stood and "Table omitted." for each table, and the list of equations marked."""
    doc = pymupdf.open(pdf_path)
    start = (start_page or 1) - 1
    end = end_page or len(doc)
    for page_no in range(start, end):
        _blank_missed_tables(doc[page_no])

    parts, numbers, found, page_definitions = [], [], [], {}
    for chunk in pymupdf4llm.to_markdown(doc, page_chunks=True, pages=list(range(start, end))):
        page = doc[chunk["metadata"]["page_number"] - 1]
        if fallback.layout_failed(chunk):
            chunk = fallback.rebuild(chunk, page)
        tables = [
            (*box["pos"], f"\n\n{TABLE_OMITTED}\n\n")
            for box in chunk.get("page_boxes", [])
            if box["class"] == "table"
        ]
        page_definitions[page.number] = equations.definitions(chunk["text"])
        text, page_eqs = equations.mark_page(chunk, page, next_id=len(found), extra_edits=tables)
        parts.append(text)
        numbers.append(page.number)
        found += page_eqs
    doc.close()
    equations.attach_glossaries(found, page_definitions)
    return join_pages(drop_running_heads(parts, numbers)), found


# A page label in a header or footer: "Page 3", "Page 3 of 12".
_PAGE_LABEL = r"Page\s+\d+(?:\s+of\s+\d+)?"
# Markup that can surround or split a running head's words in the markdown.
_MARKUP = r"(?:\s|[#*_`>|]|<[^>]+>)"
# A running head is short; a longer line that repeats is body text (a repeated paragraph).
_MAX_HEAD_WORDS = 25
_MIN_HEAD_PAGES = 3


def _norm_line(line):
    """A line without markup, in lower case, with every number written as #."""
    s = re.sub(r"<[^>]+>", " ", line)
    s = re.sub(r"[#*_`>|]", " ", s)
    s = re.sub(r"\d+", "#", s)
    return " ".join(s.split()).lower()


def _head_candidate(norm):
    return (
        re.search(r"[a-z]", norm)
        and len(norm.split()) <= _MAX_HEAD_WORDS
        and norm != TABLE_OMITTED.lower()
        and "[[eq" not in norm
    )


def _lines(text):
    """The page's non-empty lines that could be a header or footer (not a table row or
    a picture-text marker)."""
    return [
        l for l in text.split("\n")
        if l.strip() and not l.lstrip().startswith("|") and "<!--" not in l and "-->" not in l
    ]


def _find_running_heads(parts):
    """Normalised lines, or pairs of consecutive lines (a title split over two lines), that
    recur on at least a third of the pages and on at least three."""
    pages_with = {}
    for text in parts:
        norms = [_norm_line(l) for l in _lines(text)]
        seen = set(norms) | {f"{a} {b}" for a, b in zip(norms, norms[1:])}
        for n in seen:
            if _head_candidate(n):
                pages_with[n] = pages_with.get(n, 0) + 1
    need = max(_MIN_HEAD_PAGES, -(-len(parts) // 3))
    return {n for n, count in pages_with.items() if count >= need}


def _head_regex(norm):
    """A pattern for a normalised head in the markdown: its words in any case, with
    markup or spaces between them and any number where the head has #."""
    words = [re.escape(w).replace(r"\#", r"\d+") for w in norm.split()]
    return f"{_MARKUP}+".join(words)


def drop_running_heads(parts, page_numbers):
    """Drop running headers and footers from each page's markdown: a "Page N" line on every
    page, and on every page but the document's first, a line (or pair of lines) that recurs
    on at least a third of the pages. A head glued to "Table omitted." or to a body line in
    the same block is cut from it, if the head is three words or more."""
    heads = sorted(_find_running_heads(parts), key=len, reverse=True)
    page_only = re.compile(rf"{_MARKUP}*(?:{_PAGE_LABEL}){_MARKUP}*", re.IGNORECASE)
    if heads:
        any_head = "|".join([_head_regex(h) for h in heads] + [_PAGE_LABEL])
        only_heads = re.compile(rf"{_MARKUP}*(?:{any_head})(?:{_MARKUP}+(?:{any_head}))*{_MARKUP}*", re.IGNORECASE)
        long_head = "|".join(_head_regex(h) for h in heads if len(h.split()) >= 3) or r"(?!)"
        lead = re.compile(rf"^{_MARKUP}*(?:{long_head}){_MARKUP}+(?=\S)", re.IGNORECASE)
        trail = re.compile(rf"(?<=\S){_MARKUP}+(?:{long_head}){_MARKUP}*$", re.IGNORECASE)

    out = []
    for text, number in zip(parts, page_numbers):
        lines = text.split("\n")
        keep = []
        i = 0
        while i < len(lines):
            line = lines[i]
            if page_only.fullmatch(line) and line.strip():
                i += 1
                continue
            if heads and number > 0 and line.strip():
                if only_heads.fullmatch(line):
                    i += 1
                    continue
                # The second line of a two-line head, after blank lines.
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j < len(lines) and only_heads.fullmatch(f"{line} {lines[j]}"):
                    i = j + 1
                    continue
                line = trail.sub("", lead.sub("", line))
            keep.append(line)
            i += 1
        out.append("\n".join(keep))
    return out


# A paragraph that stops mid-sentence: it ends in a letter, digit or comma.
_OPEN_END = re.compile(r"[A-Za-z0-9,;]\s*$")


def _ends_open(para):
    p = para.strip()
    return (
        bool(_OPEN_END.search(p))
        and not re.match(r"#|\||<!--|\[\[EQ", p)
        and p != TABLE_OMITTED
    )


def join_pages(parts):
    """Join the pages' markdown. Where a page's last paragraph stops mid-sentence and the
    next page starts in lower case, the page break split a paragraph: join the two with a
    space. A heading mark the layout model put on the continuation is dropped."""
    out = ""
    for text in parts:
        # A bare page number at the foot of one page or the head of the next sits between
        # the two halves of the paragraph.
        before = re.sub(r"(?:\n\s*(?:\*\*)?\d{1,4}(?:\*\*)?\s*)+$", "", out.rstrip())
        rest = re.sub(r"^(?:\s*(?:\*\*)?\d{1,4}(?:\*\*)?[ \t]*\n)+", "", text.lstrip()).lstrip()
        cont = re.match(r"(?:#{1,6}\s+)?(?=(?:\*\*|_)?[a-z])", rest)
        last = before.rsplit("\n\n", 1)[-1]
        if before.strip() and cont and _ends_open(last):
            out = before.rstrip() + " " + rest[cont.end():]
        else:
            out += text
    return out


_REFERENCE_WORDS = r"(?:References|Bibliography|Works\s+Cited|Literature\s+Cited)"

# An appendix heading, as a markdown heading ("# A. Proofs", "## Appendix B") or, where
# the layout model has run it into the text, in capitals ("A STATE REPRESENTATIONS AND").
_APPENDIX = re.compile(
    r"^#{1,6}\s*(?:\*\*)?(?:Appendix\b|[A-H](?:\.\d+)*\.?\s)"
    r"|(?<![\w,])(?:Appendix\s+)?[A-H]\.?\s+[A-Z][A-Z-]{2,}(?:\s+[A-Z&][A-Z-]*)+\b",
    re.MULTILINE,
)


# No appendix starts this early; a title set in capitals ("... A CONTINUAL LEARNING
# PROBLEM ...") looks like an appendix heading and must not end the paper.
_MIN_WORDS_BEFORE_APPENDIX = 1000


def cut_appendices(text):
    """The text up to its first appendix heading after the first 1,000 words. A match after a
    section number on the same line ("2 A FORMAL MODEL") is a numbered section, not an appendix."""
    for m in _APPENDIX.finditer(text):
        before = text[: m.start()]
        if re.search(r"\d+(?:\.\d+)*\.?[ \t]+$", before):
            continue
        if len(before.split()) >= _MIN_WORDS_BEFORE_APPENDIX:
            return before
    return text


# A table or figure caption; manuscripts often put these after the references.
_CAPTION = re.compile(r"^(?:\*\*)?(?:Table|Figure|Fig\.)\s*\d+", re.MULTILINE)


# An optional section number before the reference words: "13. References", "**7** **Bibliography**".
_SECTION_NUMBER = r"(?:\*\*)?(?:\d+(?:\.\d+)*\.?\s*(?:\*\*)?\s*(?:\*\*)?)?"


def _strip_references(md):
    """Remove the references section, keeping any appendices, tables and figure
    captions that follow it."""
    m = re.search(
        rf"^(#{{1,6}})\s*{_SECTION_NUMBER}{_REFERENCE_WORDS}(?:\*\*)?\s*$", md, re.MULTILINE | re.IGNORECASE
    )
    if m:
        level = len(m.group(1))
        ends = [
            e.start()
            for e in (
                re.compile(rf"^#{{1,{level}}}\s+\S", re.MULTILINE).search(md, m.end()),
                _CAPTION.search(md, m.end()),
            )
            if e
        ]
        return md[: m.start()] + ("\n\n" + md[min(ends) :] if ends else "")

    # A bold or plain line, or, where the layout model has merged the page into one
    # block, "REFERENCES" mid-paragraph followed by entries with years.
    m = re.search(rf"^{_SECTION_NUMBER}{_REFERENCE_WORDS}(?:\*\*)?\s*$", md, re.MULTILINE | re.IGNORECASE)
    if not m:
        for m in re.finditer(r"\b(?:REFERENCES|BIBLIOGRAPHY)\b", md):
            if len(re.findall(r"\b(?:19|20)\d{2}\b", md[m.end() : m.end() + 800])) >= 3:
                break
        else:
            return md
    ends = [e.start() for e in (_APPENDIX.search(md, m.end()), _CAPTION.search(md, m.end())) if e]
    return md[: m.start()] + ("\n\n" + md[min(ends) :] if ends else "")


# Review-draft margin numbers (ICLR/NeurIPS style), which pymupdf4llm emits in
# bold: "**076**", "**079 080 081 082**", "**1002 1003**".
_NUM = r"\d{3,4}"
_LINE_NUMBER_RUN = re.compile(rf"\*\*({_NUM}(?:\s+{_NUM})*)\*\*")
_PICTURE_TEXT = re.compile(
    r"<!-- Start of picture text -->(.*?)<!-- End of picture text -->", re.DOTALL
)


def _has_line_numbers(md):
    """True when bold three- or four-digit numbers form a mostly ascending sequence."""
    nums = [int(n) for run in _LINE_NUMBER_RUN.findall(md) for n in run.split()]
    if len(nums) < 20:
        return False
    ascending = sum(b > a for a, b in zip(nums, nums[1:]))
    return ascending >= 0.8 * (len(nums) - 1)


def _rejoin(m, md):
    """Join a word split by line-break hyphenation. Keep the hyphen only if the
    paper spells the compound that way elsewhere ("per-run", not "coop-eration")."""
    left, right = m.group(1), m.group(2)
    hyphenated = f"{left}-{right}"
    if re.search(rf"\b{re.escape(hyphenated)}\b", md, re.IGNORECASE) and not re.search(
        rf"\b{re.escape(left + right)}\b", md, re.IGNORECASE
    ):
        return hyphenated
    return left + right


def _drop_figure_debris(md):
    """Drop axis ticks and labels that precede a caption in the same paragraph."""

    def clean(para):
        cap = re.search(r"\b(?:Figure|Fig\.|Table)\s*\d+[.:]", para)
        if cap and cap.start() > 0 and re.search(r"(?:-?\d+(?:\.\d+)?\s+){3,}", para[: cap.start()]):
            return para[cap.start() :]
        return para

    return "\n\n".join(clean(p) for p in re.split(r"\n\n+", md))


def _strip_line_numbers(md):
    """Remove margin line numbers and rejoin words they split across a line break."""

    md = re.sub(
        rf"(\w+)-\s*\*\*{_NUM}(?:\s+{_NUM})*\*\*\s*(\w+)", lambda m: _rejoin(m, md), md
    )
    md = _LINE_NUMBER_RUN.sub(" ", md)
    # Numbers merged into a neighbouring bold span: "**090 091 Contributions.**"
    md = re.sub(rf"\*\*(?:{_NUM}\s+)+(?=\S)", "**", md)
    md = re.sub(rf"(?:\s+{_NUM})+\*\*", "**", md)
    return re.sub(r"[ \t]{2,}", " ", md)


def _is_prose(line):
    words = line.split()
    alpha = sum(bool(re.fullmatch(r"[A-Za-z][A-Za-z'’,.;:()-]*", w)) for w in words)
    return len(words) >= 6 and alpha >= 0.7 * len(words)


def _clean_picture_text(md, line_numbers):
    """Drop axis ticks and labels from figure text, keeping any prose or caption
    pymupdf4llm swept into the figure block."""

    def keep_prose(m):
        lines = [l.strip() for l in m.group(1).split("<br>")]
        if line_numbers:
            lines = [re.sub(rf"^(?:{_NUM}\s+)+", "", l) for l in lines]
        # A line repeated within the block is a panel label, not prose.
        kept = [l for l in lines if _is_prose(l) and lines.count(l) == 1]
        return "\n\n" + " ".join(kept) + "\n\n"

    return _PICTURE_TEXT.sub(keep_prose, md)


_YEAR = r"(?:(?:19|20)\d{2}[a-z]?|in\s+press|forthcoming|n\.\s?d\.)"
# An author list: surnames of one or more capitalised words (with particles such as "van der"), joined
# by commas, "and" or "&", or followed by "et al.".
_PARTICLE = r"(?:(?:van|von|de|der|den|del|da|di|le|la|du)\s+)"
_NAME = rf"{_PARTICLE}*[A-Z][\w'’\-]+(?:\s+{_PARTICLE}*[A-Z][\w'’\-]+)*"
_AUTHORS = rf"{_NAME}(?:\s+et\s+al\.?|(?:,\s*|\s+)(?:and|&)\s+{_NAME}|,\s*{_NAME})*"
# One work in a bracketed citation: "e.g., Smith et al., 2020a, p. 4" or "Lee and Park 2019, 2021".
_WORK = (rf"(?:(?:e\.\s?g\.|i\.\s?e\.|see(?:\s+also)?|cf\.|also|for\s+example|for\s+instance)[,:]?\s+)*"
         rf"{_AUTHORS},?\s+(?:#{{1,6}}\s+)?{_YEAR}(?:\s*,\s*{_YEAR})*"  # a year the extraction put under a heading mark
         rf"(?:,?\s+(?:p|pp|ch|sec|Sec|Section|Chapter|Thm|Theorem)\.?\s*[\w.–\-]+)?")
_BRACKETED = re.compile(rf"\s*[(\[]\s*{_WORK}(?:\s*[;,]\s*{_WORK})*\s*[)\]]")
# The year after authors named in the sentence: "Smith et al. (2020) showed".
_NARRATIVE = re.compile(rf"({_AUTHORS})\s*[(\[]\s*{_YEAR}(?:\s*[;,]\s*{_YEAR})*(?:,?\s+(?:p|pp)\.\s*[\d–\-]+)?\s*[)\]]")
_NUMERIC = re.compile(r"\s*\[\s*[1-9]\d*[a-z]?(?:\s*[,–\-]\s*\d+[a-z]?)*\s*\]")


def strip_citations(md):
    """The text without in-text citations: a bracketed citation goes whole, numeric ("[3]", "[3–5]") or
    author-year ("(Smith et al., 2020; Lee 2021)", "(see Smith 2019)"); a citation that is part of the
    sentence keeps its names and loses the bracketed year ("Smith et al. (2020) showed" becomes "Smith et
    al. showed"). A bracket holding anything else, such as "(the 2012 challenge)" or "[0, 1]", is kept."""
    md = _BRACKETED.sub("", md)
    md = _NARRATIVE.sub(r"\1", md)
    md = _NUMERIC.sub("", md)
    return md


def clean_text(
    md,
    skip_references=True,
    skip_equations=False,
    skip_captions=False,
    keep_footnotes=False,
    keep_citations=False,
):
    # The table placeholder can pick up heading markup from the text around it; it must
    # not end a section or be read as a heading.
    md = re.sub(rf"(?m)^#*\s*(?:\*\*|<u>)*{re.escape(TABLE_OMITTED)}(?:\*\*|</u>)*", TABLE_OMITTED, md)

    line_numbers = _has_line_numbers(md)
    if line_numbers:
        md = _strip_line_numbers(md)
    md = _clean_picture_text(md, line_numbers)
    md = _drop_figure_debris(md)

    # A hyphenated word split across a paragraph break: "Bayes- \n\n> adaptive"
    md = re.sub(r"(\w+)-\s*\n\s*\n?\s*>?\s*([a-z]\w*)", lambda m: _rejoin(m, md), md)
    # Strikethrough markers
    md = md.replace("~~", "")

    # pymupdf4llm italicises single symbols inside numbers: "0 _._ 15", "2 _×_ 2"
    md = re.sub(r"(\d)\s*_\._\s*(\d)", r"\1.\2", md)
    md = re.sub(r"\s*_([×±])_\s*", r" \1 ", md)

    # Image references
    md = re.sub(r"!\[.*?\]\(.*?\)", "", md)

    # Blockquote markers, which pymupdf4llm puts on some paragraphs
    md = re.sub(r"^[ \t]*>[ \t]?", "", md, flags=re.MULTILINE)

    # Page separator rules
    md = re.sub(r"^-{3,}$", "", md, flags=re.MULTILINE)
    md = re.sub(r"^\*{3,}$", "", md, flags=re.MULTILINE)

    # Equations
    if skip_equations:
        md = re.sub(r"\$\$.*?\$\$", "", md, flags=re.DOTALL)
        md = re.sub(r"(?<!\$)\$(?!\$)[^$]+\$(?!\$)", "", md)
    else:
        md = re.sub(r"\$\$.*?\$\$", " [equation] ", md, flags=re.DOTALL)
        md = re.sub(r"(?<!\$)\$(?!\$)[^$]+\$(?!\$)", " [equation] ", md)

    # Figure/table captions
    if skip_captions:
        md = re.sub(
            r"^(?:Figure|Fig\.|Table|Tab\.)\s*\d+[.:].+$",
            "",
            md,
            flags=re.MULTILINE | re.IGNORECASE,
        )

    # Footnotes and numeric citations: [3], [30, 31], [3–5]
    if not keep_footnotes:
        md = re.sub(r"\[[1-9]\d*(?:\s*[,–-]\s*\d+)*\]", "", md)  # never [0, 1], an interval
        md = re.sub(r"^\s*\[\d+\][.:].+$", "", md, flags=re.MULTILINE)
        # Footnote markers: a superscript number after punctuation, "direction.<sup>5</sup>"
        md = re.sub(r"(?<=[.,;:])<sup>\d+</sup>", "", md)

    # Superscript, subscript and underline tags are read aloud ("sup 2 slash sup"): keep
    # only their content. The script ell is spelt out by its code point ("letter 2113").
    md = re.sub(r"</?(?:sup|sub|u)>", "", md)
    md = md.replace("ℓ", "l")

    # References section
    if skip_references:
        md = _strip_references(md)

    # Standalone page numbers
    md = re.sub(r"^\s*\d{1,4}\s*$", "", md, flags=re.MULTILINE)

    # URLs
    md = re.sub(r"https?://\S+", "", md)

    # Markdown links -> keep text only
    md = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", md)

    # Bold/italic markers
    md = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", md)
    md = re.sub(r"_{1,3}([^_]+)_{1,3}", r"\1", md)

    # In-text citations, after links and emphasis have been reduced to their text
    if not keep_citations:
        md = strip_citations(md)

    # Markdown table formatting -> just keep cell text
    md = re.sub(r"^\|[-:| ]+\|$", "", md, flags=re.MULTILINE)  # separator rows
    md = re.sub(r"\|", " ", md)  # cell dividers

    # Collapse whitespace
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


# Signs that a reference list is being read: a surname with initials ("Botha, P."), and a
# volume, issue and page range ("14(1), 33–47").
_NAME_INITIALS = re.compile(r"\b[A-Z][\w'’-]+,\s+(?:[A-Z]\.\s?){1,3}")
_VOLUME_PAGES = re.compile(r"\b\d+\s?\(\d+\)\s?[,:]\s?\d+\s?[–-]\s?\d+")


def narration_counts(text):
    """Counts from the narrated text alone, for the run's summary: paragraphs that end
    mid-sentence before one starting in lower case (a sentence broken by a page or column
    break, or by an equation left out), and signs of a reference list (names with initials
    plus volume and page ranges; a clean paper has close to none)."""
    paras = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
    split = sum(
        not a.startswith("#") and bool(_OPEN_END.search(a)) and bool(re.match(r"[a-z]", b))
        for a, b in zip(paras, paras[1:])
    )
    refs = len(_NAME_INITIALS.findall(text)) + len(_VOLUME_PAGES.findall(text))
    return {"split_sentences": split, "reference_signs": refs}


def parse_segments(text):
    segments = []
    for block in re.split(r"\n\n+", text):
        block = block.strip()
        if not block:
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.+)$", block, re.MULTILINE)
        if heading_match:
            level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()
            if heading_text:
                segments.append(
                    TextSegment(
                        text=heading_text,
                        segment_type="heading",
                        heading_level=level,
                    )
                )
        else:
            clean = " ".join(block.split())
            if len(clean) > 2:
                segments.append(TextSegment(text=clean, segment_type="paragraph"))

    return segments


def extract_and_clean(
    pdf_path,
    start_page=None,
    end_page=None,
    skip_references=True,
    skip_equations=False,
    skip_captions=False,
    keep_footnotes=False,
    explain_equations=False,
    llm_model=equations.DEFAULT_MODEL,
    on_equation_page=None,
    skip_appendices=False,
    check_equations=False,
    keep_citations=False,
):
    """Extract and clean a PDF for narration.

    Display equations are replaced by their number ("Equation 3.6."), or with
    explain_equations by a spoken explanation from a local model; check_equations adds
    a second pass in which the model checks each explanation against the equation and
    corrects it. on_equation_page, if given, is called as
    on_equation_page(pages_done, pages_total, explained, total, corrected, unchecked)
    while explanations are generated, unchecked counting pages the check could not finish.
    """
    md, eqs = extract_pdf(pdf_path, start_page, end_page)
    cleaned = clean_text(
        md, skip_references, skip_equations, skip_captions, keep_footnotes, keep_citations
    )
    if skip_appendices:
        # Before explaining equations, so none is spent on the appendices.
        cleaned = cut_appendices(cleaned)

    explanations = {}
    if explain_equations and not skip_equations:
        live = {int(i) for i in equations.MARKER_RE.findall(cleaned)}
        by_page = {}
        for eq in eqs:
            if eq.id in live:
                by_page.setdefault(eq.page, []).append(eq)
        if by_page:
            equations.check_model(llm_model)
            doc = pymupdf.open(pdf_path)
            corrected = unchecked = 0
            for done, (page_no, page_eqs) in enumerate(sorted(by_page.items()), 1):
                got = equations.explain_page(doc, page_no, page_eqs, llm_model)
                if check_equations and got:
                    got, fixed, completed = equations.check_page(doc, page_no, page_eqs, got, llm_model)
                    corrected += len(fixed)
                    unchecked += not completed
                explanations.update(got)
                if on_equation_page:
                    on_equation_page(done, len(by_page), len(explanations), len(live), corrected, unchecked)
            doc.close()

    cleaned = equations.substitute(cleaned, eqs, explanations, skip=skip_equations)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    segments = parse_segments(cleaned)
    return segments, cleaned
