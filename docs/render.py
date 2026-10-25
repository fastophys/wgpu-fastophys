"""Render docs/pipeline.md into a standalone HTML page: Markdown with mistune, code with Pygments, math with KaTeX and
diagrams with Mermaid (both loaded from jsDelivr when the page is opened)."""

import html
import re
import sys
from pathlib import Path

import mistune
from mistune.toc import add_toc_hook
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

source, target = Path(sys.argv[1]), Path(sys.argv[2])


def get_slug(text: str, seen: dict) -> str:
    """GitHub's heading anchors: lowercase, punctuation removed, spaces as hyphens, -1, -2 for repeated headings"""
    slug = re.sub(r"[^a-z0-9 _-]", "", text.lower().replace("`", "").replace("$", "")).strip().replace(" ", "-")
    count = seen.get(slug, 0)
    seen[slug] = count + 1
    return slug if count == 0 else f"{slug}-{count}"


class Renderer(mistune.HTMLRenderer):
    def block_code(self, code: str, info: str | None = None) -> str:
        language = (info or "").split()[0] if info else ""
        if language == "mermaid":
            return f'<div class="diagram"><pre class="mermaid">{html.escape(code)}</pre></div>\n'
        if language == "math":
            return f'<div class="math display">{html.escape(code.strip())}</div>\n'
        if language in ("python", "wgsl"):
            return highlight(code, get_lexer_by_name(language), HtmlFormatter(cssclass="highlight")) + "\n"
        return f'<pre class="plain"><code>{html.escape(code)}</code></pre>\n'

    def inline_math(self, text: str) -> str:
        return f'<span class="math inline">{html.escape(text)}</span>'

    def block_math(self, text: str) -> str:
        return f'<div class="math display">{html.escape(text.strip())}</div>\n'

    def table(self, text: str) -> str:
        return f'<div class="table-wrap"><table>\n{text}</table></div>\n'


seen = {}
markdown = mistune.create_markdown(renderer=Renderer(escape=False), plugins=["table", "math"])
add_toc_hook(markdown, min_level=1, max_level=3, heading_id=lambda token, index: get_slug(token["text"], seen))
body, state = markdown.parse(source.read_text())

# the sidebar: sections and subsections, headings as plain text
items = []
for level, anchor, text in state.env["toc_items"]:
    if level < 2:
        continue
    label = html.escape(re.sub(r"\$([^$]*)\$", r"\1", text).replace("`", ""))
    items.append(f'<li class="level-{level}"><a href="#{anchor}">{label}</a></li>')
toc = "\n".join(items)

title = re.search(r"^# (.+)$", source.read_text(), re.M).group(1)


def get_pygments_css(style: str) -> str:
    """the token colors of a Pygments style, without its rules for pre and line numbers"""
    lines = HtmlFormatter(style=style).get_style_defs(".highlight").splitlines()
    return "\n".join(line for line in lines if line.startswith(".highlight ."))


page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<style>
:root {{
  --bg: #ffffff; --fg: #1f2328; --muted: #59636e; --border: #d1d9e0; --code-bg: #f6f8fa; --link: #0969da;
  color-scheme: light dark;
}}
@media (prefers-color-scheme: dark) {{
  :root {{ --bg: #0d1117; --fg: #e6edf3; --muted: #9198a1; --border: #3d444d; --code-bg: #151b23; --link: #4493f8; }}
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: var(--bg); color: var(--fg);
  font: 16px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}}
.layout {{
  display: grid; grid-template-columns: 250px minmax(0, 1fr); gap: 40px;
  max-width: 1300px; margin: 0 auto; padding: 32px 24px 64px;
}}
nav.toc {{
  position: sticky; top: 24px; align-self: start; max-height: calc(100vh - 48px); overflow-y: auto;
  font-size: 13px; line-height: 1.45;
}}
nav.toc ul {{ list-style: none; margin: 0; padding: 0; }}
nav.toc li {{ margin: 3px 0; }}
nav.toc li.level-2 {{ margin-top: 10px; font-weight: 600; }}
nav.toc li.level-3 {{ padding-left: 14px; }}
nav.toc a {{ color: var(--muted); text-decoration: none; }}
nav.toc a:hover {{ color: var(--link); }}
main {{ min-width: 0; max-width: 980px; }}
h1, h2, h3 {{ line-height: 1.25; margin: 1.6em 0 0.6em; }}
h1 {{ font-size: 2em; margin-top: 0; }}
h2 {{ font-size: 1.5em; padding-bottom: 0.3em; border-bottom: 1px solid var(--border); }}
h3 {{ font-size: 1.2em; }}
a {{ color: var(--link); }}
hr {{ border: 0; border-top: 1px solid var(--border); margin: 2em 0; }}
code, pre {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.85em; }}
:not(pre) > code {{ background: var(--code-bg); padding: 0.15em 0.35em; border-radius: 5px; }}
pre {{ background: var(--code-bg); padding: 14px 16px; border-radius: 6px; overflow-x: auto; line-height: 1.45; }}
pre code {{ font-size: 1em; }}
.highlight {{ background: var(--code-bg); border-radius: 6px; }}
.highlight pre {{ margin: 0; background: transparent; }}
.table-wrap {{ overflow-x: auto; margin: 1em 0; }}
table {{ border-collapse: collapse; font-size: 0.92em; }}
th, td {{ border: 1px solid var(--border); padding: 6px 12px; vertical-align: top; text-align: left; }}
th {{ background: var(--code-bg); }}
.math.display {{ overflow-x: auto; overflow-y: hidden; margin: 1em 0; }}
.diagram {{ overflow-x: auto; margin: 1em 0; }}
pre.mermaid {{ background: transparent; text-align: center; }}
{get_pygments_css("default")}
@media (prefers-color-scheme: dark) {{
{get_pygments_css("github-dark")}
}}
@media (max-width: 1000px) {{
  .layout {{ grid-template-columns: minmax(0, 1fr); padding: 20px 16px 48px; }}
  nav.toc {{ display: none; }}
}}
</style>
</head>
<body>
<div class="layout">
<nav class="toc"><ul>
{toc}
</ul></nav>
<main>
{body}
</main>
</div>
<script>
document.addEventListener("DOMContentLoaded", () => {{
  if (!window.katex) return;
  for (const element of document.querySelectorAll(".math")) {{
    katex.render(element.textContent, element, {{
      displayMode: element.classList.contains("display"),
      throwOnError: false,
    }});
  }}
}});
</script>
<script type="module">
import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
mermaid.initialize({{ startOnLoad: false, theme: dark ? "dark" : "default" }});
await mermaid.run({{ querySelector: "pre.mermaid" }});
</script>
</body>
</html>
"""
target.write_text(page)
print(f"{target}: {len(page)} characters")
