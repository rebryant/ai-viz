#!/usr/bin/env python3
"""
Turn doc/usage.txt into one usage-notes page per demo: apps/notes/<demo>.html.

Run from the repo's top folder after editing doc/usage.txt:
    python3 doc/make_notes.py

Format of usage.txt (plain text, as you'd write it anyway):
  STORYTELLER            a line in ALL CAPITALS starts a new demo (STORYTELLER, ANALOGIES, ...)
  Some text...           ordinary lines form paragraphs (a blank line ends a paragraph)
  Basic Operation:       a short line right before a list becomes a heading
     * item              lines starting with * or - are list items;
       - sub-item        deeper indentation makes a nested list;
         more text       an indented line that isn't an item continues the item above
  *word*                 between single asterisks: italics
"""
import html, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "doc" / "usage.txt"
OUT = ROOT / "apps" / "notes"

DEMOS = {   # section name in usage.txt -> (page title, demo file in apps/, number on the index page)
    "STORYTELLER": ("StoryTeller", "storyteller.html", 1),
    "ANALOGIES": ("Analogies", "analogies.html", 2),
    "CONTEXT": ("Context", "context.html", 3),
    "CLASSIFIER": ("Classifier", "classifier.html", 4),
    "DIFFUSION": ("Diffusion", "diffusion.html", 5),
}
BULLET = re.compile(r"^(\s*)([*-])\s+(.*)$")


def inline(text):
    t = html.escape(text.strip(), quote=False)
    t = re.sub(r"(?<![\w*])\*([^*\s][^*]*?)\*(?![\w*])", r"<em>\1</em>", t)     # *word* -> italics
    return t


def split_sections(lines):
    sections, cur = [], None
    for ln in lines:
        s = ln.rstrip()
        if re.fullmatch(r"[A-Z][A-Z ]+", s) and s.strip() in DEMOS:
            cur = (s.strip(), []); sections.append(cur)
        elif cur is not None:
            cur[1].append(s)
    return sections


def render_body(lines):
    """Paragraphs, headings and nested lists -> HTML."""
    out, para = [], []
    stack = []            # indents of open <ul> levels
    item_open = []        # whether an <li> is open at each level

    def close_para():
        if para:
            out.append("<p>" + inline(" ".join(para)) + "</p>"); para.clear()

    def close_lists(to_indent=-1):
        while stack and stack[-1] > to_indent:
            if item_open[-1]: out.append("</li>")
            out.append("</ul>"); stack.pop(); item_open.pop()

    def next_nonblank(i):
        for j in range(i + 1, len(lines)):
            if lines[j].strip(): return lines[j]
        return ""

    for i, ln in enumerate(lines):
        if not ln.strip():
            close_para(); continue
        m = BULLET.match(ln)
        indent = len(ln) - len(ln.lstrip())
        if m:
            close_para()
            ind, text = len(m.group(1)), m.group(3)
            if not stack or ind > stack[-1]:
                out.append("<ul>"); stack.append(ind); item_open.append(False)
            else:
                close_lists(ind)
                if not stack or ind > stack[-1]:      # dedented to a level that was never opened
                    out.append("<ul>"); stack.append(ind); item_open.append(False)
            if item_open[-1]: out.append("</li>")
            out.append("<li>" + inline(text)); item_open[-1] = True
            continue
        if stack and indent > 0:                     # continuation of the list item above
            out[-1] += " " + inline(ln)
            continue
        # a plain line: heading if it is short and a list (or blank line) follows it
        short = len(ln.strip()) <= 48 and len(ln.split()) <= 6
        if short and not para and BULLET.match(next_nonblank(i)):
            close_lists(); close_para()
            out.append("<h2>" + inline(ln.strip().rstrip(":.")) + "</h2>")
            continue
        close_lists()
        para.append(ln.strip())
    close_para(); close_lists()
    return "\n".join(out)


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — usage notes</title>
<!-- Generated from doc/usage.txt by doc/make_notes.py. Edit usage.txt and rerun the script rather than editing this file. -->
<style>
:root {{ --bg:#f6f4ef; --panel:#fffefb; --ink:#1e1d1b; --muted:#77726a; --line:#e3ded5; --accent:#0072B2;
  --shadow: 0 1px 2px rgba(40,30,10,.06), 0 4px 16px rgba(40,30,10,.05); }}
@media (prefers-color-scheme: dark) {{
  :root {{ --bg:#171716; --panel:#20201e; --ink:#ecebe7; --muted:#a29e96; --line:#36342f; --accent:#56B4E9; --shadow:none; }}
}}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; background: var(--bg); color: var(--ink); }}
body {{ font: 17px/1.6 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }}
main {{ max-width: 760px; margin: 0 auto; padding: 28px 24px 48px; }}
nav {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; font-size: 14px; margin-bottom: 22px; }}
nav a {{ color: var(--accent); text-decoration: none; }}
nav a:hover {{ text-decoration: underline; }}
.kicker {{ font-size: 12px; letter-spacing: .8px; text-transform: uppercase; color: var(--muted); }}
h1 {{ margin: 4px 0 6px; font: 600 clamp(30px, 5vw, 40px)/1.1 Georgia, "Iowan Old Style", "Palatino Linotype", serif; }}
.open {{ display: inline-block; margin: 10px 0 20px; padding: 10px 18px; border-radius: 10px; background: var(--accent); color: var(--panel);
  font-weight: 600; text-decoration: none; }}
.open:hover {{ filter: brightness(1.08); }}
article {{ background: var(--panel); border: 1px solid var(--line); border-radius: 16px; box-shadow: var(--shadow); padding: 8px 28px 20px; }}
article > p:first-child {{ font-size: 19px; }}
h2 {{ font: 600 22px/1.25 Georgia, serif; margin: 26px 0 8px; }}
p {{ margin: 12px 0; }}
ul {{ margin: 6px 0; padding-left: 22px; }}
li {{ margin: 4px 0; }}
li > ul {{ margin: 2px 0 4px; }}
em {{ font-style: italic; }}
footer {{ margin-top: 26px; font-size: 13px; color: var(--muted); }}
@media (max-width: 600px) {{ main {{ padding: 20px 16px 40px; }} article {{ padding: 4px 18px 16px; }} }}
</style>
</head>
<body>
<main>
  <nav><a href="../../index.html">← All demos</a>{others}</nav>
  <div class="kicker">Demo {num} · usage notes</div>
  <h1>{title}</h1>
  <a class="open" href="../{file}">Open {title} →</a>
  <article>
{body}
  </article>
  <footer>Created by <a href="https://www.cs.cmu.edu/~bryant" style="color:inherit">Randal E. Bryant</a>.</footer>
</main>
</body>
</html>
"""


def main():
    if not SRC.exists():
        sys.exit(f"not found: {SRC}")
    sections = split_sections(SRC.read_text(encoding="utf-8").splitlines())
    if not sections:
        sys.exit("no demo sections found (expected lines such as STORYTELLER, ANALOGIES, ...)")
    OUT.mkdir(parents=True, exist_ok=True)
    names = [n for n, _ in sections]
    for name, lines in sections:
        title, file, num = DEMOS[name]
        others = "".join(f' · <a href="{DEMOS[o][1].replace(".html", "")}.html">{DEMOS[o][0]}</a>'
                         for o in names if o != name)
        body = render_body(lines)
        (OUT / file).write_text(PAGE.format(title=title, file=file, num=num, body=body, others=others), encoding="utf-8")
        print(f"wrote {(OUT / file).relative_to(ROOT)}")
    missing = [n for n in DEMOS if n not in names]
    if missing:
        print("no notes yet for:", ", ".join(missing))


if __name__ == "__main__":
    main()
