"""Bilingual installer text. Uses the standard library and light path helpers only."""

import argparse
import os
import sys

from lp_service.paths import installation_language
from lp_trainer.files import plain_path, write_json

from .english import ENGLISH

LANGUAGES = ("zh-CN", "en")
current = "zh-CN"


def default(project=None):
    if project is not None:
        saved = installation_language(project)
        if saved:
            return saved
        if not (project / "suite.json").is_file() and not (project / "local/runtime/lp-runtime.json").is_file():
            return "zh-CN"  # Preserve the source checkout default.
    if sys.platform == "win32":
        import ctypes

        return "zh-CN" if ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3ff == 4 else "en"
    locale = os.getenv("LC_ALL") or os.getenv("LC_MESSAGES") or os.getenv("LANG", "")
    return "zh-CN" if locale.lower().startswith("zh") else "en"


def select(value):
    global current
    if value not in LANGUAGES:
        raise ValueError("Unsupported language")
    current = value


def parser(argv, *, project=None, **kwargs):
    # Resolve the display language before argparse builds help and validation text.
    option = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    option.add_argument("--lang", choices=LANGUAGES, help="简体中文 / English")
    select(option.parse_known_args(argv)[0].lang or default(project))
    if "description" in kwargs:
        kwargs["description"] = show(kwargs["description"])
    return argparse.ArgumentParser(parents=[option], allow_abbrev=False, **kwargs)


def remember(project):
    """Store only the install default, independently from each user's editor settings."""
    file = plain_path(project / "local/setup-language.json")
    if file.exists() and installation_language(project) in (None, current):
        return
    write_json(file, {"locale": current})


class Text(str):
    """Keep a Chinese fallback for existing callbacks. Interpolated user values are opaque."""

    def __new__(cls, template, *values):
        result = super().__new__(cls, template.format(*values))
        args = (x.en if isinstance(x, Text) else x for x in values)
        result.en = ENGLISH.get(template, template).format(*args)
        return result


def english(value):
    if isinstance(value, Text):
        return value.en
    source = str(value)
    return ENGLISH.get(source, source)


def show(value):
    return english(value) if current == "en" else str(value)


def diagnostic(value):
    """Translate only messages from known validators, never words inside a path or a file name."""
    if isinstance(value, BaseException) and len(value.args) == 1 and isinstance(value.args[0], Text):
        return value.args[0]
    if isinstance(value, Text):
        return value
    raw = str(value)
    if raw in ENGLISH and "{" not in raw:
        return Text(raw)
    if len(raw) > 4096 or raw in ENGLISH:
        return raw
    for key, parts in ERRORS:
        if not raw.startswith(parts[0]) or not raw.endswith(parts[-1]):
            continue
        values = []
        start = len(parts[0])
        for i, part in enumerate(parts[1:], 1):
            end = len(raw) - len(part) if i == len(parts) - 1 else raw.find(part, start)
            if end <= start:
                break
            values.append(raw[start:end])
            start = end + len(part)
        else:
            return Text(key, *values)
    return raw


def _patterns():
    import re

    for key in sorted(ENGLISH, key=len, reverse=True):
        if "{0}" not in key or "{1}" in key and key not in (
                "{0} {1} 不满足 {2}", "服务启动失败，请检查端口 {0} 和服务依赖。\n{1}\n日志 {2}"):
            continue
        yield key, re.split(r"\{\d+\}", key)


ERRORS = tuple(_patterns())
