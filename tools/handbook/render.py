"""Build the two-language, self-contained local handbook. No trainer imports required."""

from __future__ import annotations

from collections import Counter
from html import escape
import json
from pathlib import Path
import re
from urllib.parse import quote, unquote, urlsplit

from lxml import html
from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CANVAS = ROOT / "LP-Canvas"
TRAINER = ROOT / "LP-Trainer"
GUIDES = CANVAS / "docs"
DOCS = TRAINER / "docs"
RENDERER = MarkdownIt("commonmark", {"html": True}).enable("table").enable("strikethrough")

# Prefixes before '--' are public links. Preserve the original Chinese identifiers.
PAGES = [
    ("guide", GUIDES / "功能与使用指南.md", "User-Guide", "功能与使用指南", "User guide"),
    ("nodes", GUIDES / "用户节点手册.md", "Node-Reference", "用户节点手册", "Node reference"),
    ("windows", ROOT / "docs/Windows安装.md", "Windows", "Windows 安装与更新", "Windows setup"),
    ("linux", ROOT / "docs/Linux安装.md", "Linux", "Linux 安装", "Linux setup"),
    ("moss", DOCS / "05-MOSS训练指南.md", "MOSS", "MOSS 训练", "MOSS training"),
    ("anima", DOCS / "17-Anima.md", "Anima", "Anima 训练", "Anima training"),
    ("krea", DOCS / "18-Krea2.md", "Krea2", "Krea 2 训练", "Krea 2 training"),
    ("slider", DOCS / "20-Slider-LoRA.md", "Slider-LoRA", "Slider LoRA", "Slider LoRA"),
    ("adapters", DOCS / "21-微调算法与底模精度.md", "Adapters", "微调算法与底模精度", "Adapters and base storage"),
    ("lokr", DOCS / "08-LoKr训练.md", "LoKr", "LoKr 训练", "LoKr training"),
    ("advanced", DOCS / "15-精细化训练与验证.md", "Advanced", "分层训练与验证", "Layers and validation"),
    ("trainer", TRAINER / "README.md", "Trainer", "引擎与命令行", "Engine and CLI"),
    ("agent", DOCS / "19-Agent接入.md", "Agent", "Agent 与 MCP", "Agents and MCP"),
]
KEYS = {page: name for name, page, *_ in PAGES}
KEYS.update({GUIDES / f"{slug}.en.md": "en-" + name for name, _, slug, *_ in PAGES})

ICONS = {
    "globe": '<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/>',
    'menu':'<path d="M3 6h18M3 12h18M3 18h18"/>',
    'toc':'<path d="M9 6h12M9 12h12M9 18h12M3 6h1M3 12h1M3 18h1"/>',
    'close':'<path d="m6 6 12 12M18 6 6 18"/>',
    'search':'<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/>',
    'sun':'<circle cx="12" cy="12" r="4"/><path d="M12 1v2M12 21v2M1 12h2M21 12h2M4 4l1.5 1.5M18.5 18.5 20 20M4 20l1.5-1.5M18.5 5.5 20 4"/>',
    'moon':'<path d="M21 13a9 9 0 1 1-10-10A7 7 0 0 0 21 13Z"/>',
    'print':'<path d="M6 9V3h12v6M6 18H3V9h18v9h-3M6 14h12v7H6zM17 11h1"/>',
    'book':'<path d="M12 6Q6 3 2 5v15q4-2 10 0 6-2 10 0V5q-4-2-10 1v14"/>'
}

BLOCKS = [
    ("底模组件", "Base model", "violet"),
    ("数据集", "Dataset", "blue"),
    ("微调算法", "Adapter", "violet"),
    ("数据集处理", "Dataset processing", "blue"),
    ("训练任务", "Training task", "blue"),
    ("权重输出", "Weight export", "ochre"),
    ("续训检查点", "Resume checkpoints", "cyan"),
    ("采样出图", "Image sampling", "pink"),
]
CANVAS_LAYOUT = [(95, 26, 138, 44), (95, 112, 138, 44), (289, 26, 138, 44), (289, 112, 138, 44),
                 (508, 53, 144, 76), (732.5, 13, 143, 42), (732.5, 70, 143, 42), (732.5, 127, 143, 42)]
PHONE_LAYOUT = [(94, 14, 135, 38), (274, 14, 135, 38), (94, 74, 135, 38), (274, 74, 135, 38),
                (184, 139, 148, 42), (64, 203, 107, 37), (184, 203, 112, 37), (304, 203, 107, 37)]
CANVAS_LINKS = [(164, 48, 220, 48), (164, 134, 220, 134), (358, 48, 436, 74), (358, 134, 436, 108),
                (580, 69, 661, 34), (580, 91, 661, 91), (580, 113, 661, 148)]
PHONE_LINKS = [(94, 52, 94, 74), (274, 52, 274, 74), (94, 112, 145, 139), (274, 112, 223, 139),
               (139, 181, 64, 203), (184, 181, 184, 203), (229, 181, 304, 203)]


def slugify(text: str) -> str:
    return re.sub(r"[^\w\-\s]", "", text.strip().lower()).replace(" ", "-")


def diagram(en: bool, narrow: bool) -> str:
    title = "Interactive training workflow" if en else "可点击的训练工作流"
    prefix = "en-nodes" if en else "nodes"
    size = "368 252" if narrow else "830 182"
    layout = PHONE_LAYOUT if narrow else CANVAS_LAYOUT
    links = PHONE_LINKS if narrow else CANVAS_LINKS
    parts = [f'<svg viewBox="0 0 {size}" role="group" aria-label="{title}">']
    ports = []
    for (x, y, end_x, end_y), i in zip(links, (0, 1, 2, 3, 5, 6, 7), strict=True):
        color = BLOCKS[i][-1]
        mid_x, mid_y = (x + end_x) / 2, (y + end_y) / 2
        controls = f"{x} {mid_y} {end_x} {mid_y}" if narrow else f"{mid_x} {y} {mid_x} {end_y}"
        parts.append(f'<path d="M{x} {y} C{controls} {end_x} {end_y}" stroke="var(--{color})"/>')
        for cx, cy in ((x, y), (end_x, end_y)):
            ports.append(f'<rect class="port" x="{cx-4}" y="{cy-4}" width="8" height="8" fill="var(--{color})"/>')
    for i, ((x, y, w, h), (zh, english, color)) in enumerate(zip(layout, BLOCKS, strict=True)):
        label = english if en else zh
        text = "Checkpoints" if i == 6 and en else label
        kind = "task" if i == 4 else "part"
        action = f"View {label}" if en else f"查看{zh}节点"
        parts.append(
            f'<a class="{kind}" href="#{prefix}--{slugify(label)}" style="color:var(--{color})" '
            f'aria-label="{action}"><rect x="{x-w/2}" y="{y}" width="{w}" height="{h}" rx="3"/>'
            f'<text x="{x}" y="{y+h/2+5}" text-anchor="middle">{text}</text></a>'
        )
    return "".join(parts + ports) + "</svg>"


def board(en: bool) -> str:
    link = "en-nodes--wiring-examples" if en else "nodes--接线示例"
    label = "Wiring examples" if en else "查看接线示例"
    hint = "Select a node to see its ports and settings" if en else "点击节点查看接线和参数"
    return (f'<div class="jump"><a href="#{link}">{label} →</a><span>{hint}</span></div>'
            f'<div class="board">{diagram(en, False)}{diagram(en, True)}</div>')


def localize_links(el, path: Path, en: bool):
    for a in el.xpath(".//a[@href]"):
        url = urlsplit(a.get("href"))
        if not url.scheme and not url.netloc:
            dst = (path.parent / unquote(url.path)).resolve() if url.path else path
            if dst in KEYS:
                anchor = "--" + unquote(url.fragment) if url.fragment else ""
                a.set("href", "#" + KEYS[dst] + anchor)
                continue
            if not dst.is_relative_to(ROOT) or dst.suffix not in (".md", ".txt", ".json", ".toml") or not dst.is_file():
                a.tag = "span"
                a.attrib.pop("href", None)
                continue
            rel = dst.relative_to(ROOT).as_posix()
            a.set("title", ("View in project files · " if en else "在项目源码目录查看 ") + rel)
            a.set("href", "../" + quote(rel) + ("#" + url.fragment if url.fragment else ""))
        elif url.scheme in ("http", "https"):
            a.set("title", ("Open website · " if en else "打开外部网站 ") + url.netloc)
        else:
            raise ValueError(f"Unsupported link in {path.name}: {a.get('href')}")
        a.attrib.update({"target": "_blank", "rel": "noreferrer noopener", "class": "rel"})


def article(path: Path, key: str, name: str, en: bool, versions: str):
    identifier = KEYS[path]
    el = html.fragment_fromstring(RENDERER.render(path.read_text("utf-8-sig")), create_parent="article")
    el.attrib.update({"id": identifier, "lang": "en" if en else "zh-CN", "data-book": key, "data-title": name})
    if identifier != "guide":
        el.set("hidden", "hidden")
    # The toolbar already contains language and book navigation.
    for p in el.xpath("./p")[:4]:
        if any(a.text_content() in {"简体中文", "English"} for a in p.xpath("./a")):
            el.remove(p)
    if key in ("guide", "nodes"):
        el.find("h1").text = name
    if key == "guide":
        version = el.xpath("./p")[1]
        version.clear()
        version.set("class", "small")
        version.text = versions + (" · Single GPU" if en else " · 单卡训练")
        el.find("h2").addprevious(html.fragment_fromstring('<div class="diagram-slot"></div>'))
    for x in el.xpath(".//*[@id]"):
        x.set("id", identifier + "--" + x.get("id"))
    counter = Counter()
    for heading in el.xpath(".//h1|.//h2|.//h3|.//h4|.//h5"):
        token = slugify(heading.text_content())
        suffix = "-" + str(counter[token]) if counter[token] else ""
        counter[token] += 1
        heading.set("id", identifier + "--" + token + suffix)
    for i, x in enumerate(el.xpath(".//p|.//tbody/tr|.//li")):
        if not x.get("id"):
            x.set("id", f"{identifier}-line-{i}")
    for i, table in enumerate(el.xpath(".//table")):
        labels = [th.text_content().strip() for th in table.xpath(".//thead/tr/th")]
        primary = key == "guide" and i == 0
        for row in table.xpath(".//tbody/tr"):
            for col, cell in enumerate(row.xpath("./td")):
                if col and len(labels) > 2 and not primary:
                    cell.set("data-column", labels[col])
            if key == "nodes" and len(labels) == 5 and labels[1] in ("原生字段", "Native field"):
                row.set("data-field", row[1].text_content().strip())
        wrapper = html.Element("div", {"class": "scroll"})
        if primary:
            table.set("class", "lookup")
        if len(labels) >= 5:
            table.set("class", "wide")
        table.getparent().replace(table, wrapper)
        wrapper.append(table)
    localize_links(el, path, en)
    return el


def pair(a, b):
    a.set("data-alt", b.get("id"))
    b.set("data-alt", a.get("id"))


def pair_sections(zh, en):
    pair(zh, en)
    headings = ".//h1|.//h2|.//h3|.//h4|.//h5"
    for a, b in zip(zh.xpath(headings), en.xpath(headings), strict=True):
        if a.tag != b.tag:
            raise ValueError(f"Heading level mismatch at {a.get('id')} and {b.get('id')}")
        pair(a, b)
    rows = ".//tr[@data-field]"
    fields = {tr.get("data-field"): tr for tr in en.xpath(rows)}
    if zh.get("id") == "nodes" and not fields:
        raise ValueError("Missing native field tables")
    if len(fields) != len(zh.xpath(rows)) or len(fields) != len(en.xpath(rows)):
        raise ValueError("Field lists differ between languages")
    for tr in zh.xpath(rows):
        pair(tr, fields[tr.get("data-field")])


def render() -> tuple[str, str]:
    version = json.loads((CANVAS / "package.json").read_text("utf-8"))["version"]
    source = (TRAINER / "src/lp_trainer/__init__.py").read_text("utf-8")
    engine = re.search(r'^__version__ = "([^"]+)"', source, re.M)[1]
    versions = f"LP-Canvas {version} · LP-Trainer {engine}"
    template = (HERE / "reader.html").read_text("utf-8")
    template = template.replace("@@style@@", (HERE / "reader.css").read_text("utf-8"))
    template = template.replace("@@script@@", (HERE / "reader.js").read_text("utf-8"))
    template = template.replace("@@canvas@@", escape(version)).replace("@@engine@@", escape(engine))
    for name, paths in ICONS.items():
        svg = ('<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" stroke="currentColor" '
               f'fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{paths}</svg>')
        template = template.replace(f"%%{name}%%", svg)
    mark = (CANVAS / "public/mark.svg").read_text("utf-8").strip()
    template = template.replace("@@mark@@", mark.replace("<svg ", '<svg aria-hidden="true" '))
    pages = []
    for name, source, english, title, title_en in PAGES:
        zh = article(source, name, title, False, versions)
        en = article(GUIDES / f"{english}.en.md", name, title_en, True, versions)
        pair_sections(zh, en)
        for element in (zh, en):
            page = html.tostring(element, encoding="unicode", method="html")
            if name == "guide":
                page = page.replace('<div class="diagram-slot"></div>', board(element.get("lang") == "en"))
            pages.append(page)
    output = template.replace("@@articles@@", "".join(pages))
    validate(output)
    return engine, output


def validate(output: str):
    doc = html.document_fromstring(output)
    refs = doc.xpath("//*[@id]/@id")
    ids = set(refs)
    broken = [s for s in doc.xpath('//a[starts-with(@href,"#")]/@href') if unquote(s[1:]) not in ids]
    if broken or len(refs) != len(ids):
        raise ValueError(f"Duplicate IDs or missing links: {broken[:8]}")
    if len(doc.xpath("//script")) != 2 or doc.xpath("//img|//iframe|//object|//embed|//*[@src]|//form|//article//style"):
        raise ValueError("Unexpected active content or external resource")
    if re.search(r"@@\w+@@|%%[a-z]+%%", output):
        raise ValueError("Unresolved reader template placeholder")


if __name__ == "__main__":
    engine, content = render()
    target = ROOT / "local" / f"LP-LatentPilot-{engine}-使用手册.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="\n")
    print(f"{target.name} · {len(PAGES)} bilingual sections · {target.stat().st_size:,} bytes")
