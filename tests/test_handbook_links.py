"""Verify language links using source lists, without creating either distribution."""

import posixpath
import re
import sys
import unittest
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

import build_linux
import build_portable
from provision.release import application
from suite_files import README_IMAGES, collect, local_record, validate_bytes, validate_path


def links(page, files):
    text = files[page].decode("utf-8-sig")
    for path in re.findall(r"\]\(([^#\)]+\.md)(?:#[^\)]*)?\)", text):
        if "://" not in path:
            yield posixpath.normpath(posixpath.join(posixpath.dirname(page), unquote(path)))


class HandbookLinks(unittest.TestCase):
    def test_local_records_stay_out_of_new_distributions_and_old_windows_manifests_still_load(self):
        source = collect()
        self.assertFalse(any(local_record(name) for name in source))
        self.assertIn("LP-Trainer/experiments/moss_base_style/README.md", source)
        for page in source:
            if page.endswith(".md"):
                self.assertEqual(set(links(page, source)) - source.keys(), set(), page)
        records = {"LP-Canvas/docs/联调与复查.md", "LP-Canvas/docs/交互性能-1.2.3.md",
                   "LP-Trainer/docs/13-双项目开发与验收.md", "LP-Trainer/experiments/private.md"}
        # Simulate a supplied source table that still contains old reports.
        linux = build_linux.application({**source, **dict.fromkeys(records, b"local")})
        for path in records:
            self.assertTrue(application(path), path)
            self.assertFalse(build_portable.include(path), path)
            self.assertNotIn(path, linux)

    def test_project_readmes_link_localized_screenshots_and_guides(self):
        source = collect()
        for page, language, other in [("README.md", "zh", "README.en.md"), ("README.en.md", "en", "README.md")]:
            with self.subTest(page=page):
                text = source[page].decode("utf-8-sig")
                banner = "docs/assets/readme-header" + (".en" if language == "en" else "") + ".svg"
                self.assertIn(banner, source)
                self.assertRegex(text, rf"^# !\[LP-LatentPilot[^\]]*\]\({re.escape(banner)}\)")
                self.assertIn(other, links(page, source))
                self.assertEqual(set(links(page, source)) - source.keys(), set())
                images = set(re.findall(r"!\[[^\]]+\]\(([^)]+\.png)\)", text))
                self.assertEqual(images, {p for p in README_IMAGES if p.endswith("-" + language + ".png")})
                for path in images:
                    self.assertIn(path, source)
                    self.assertIn(f"]({path})]({path})", text)
                    with self.assertRaises(ValueError):
                        validate_bytes(path, b"not a screenshot")
        with self.assertRaises(ValueError):
            validate_path("docs/assets/readme/private.png")

    def test_guides_are_paired_and_reachable_from_both_readmes(self):
        source = collect()
        windows = {k: v for k, v in source.items() if k.endswith((".md", ".toml")) and build_portable.include(k)}
        build_portable.handbook_links(source, windows)
        self.assertTrue(all(application(name) for name in windows))
        linux = build_linux.application(source)
        self.assertIn("README.md", links("README.en.md", linux))
        self.assertEqual(set(links("README.en.md", linux)) - linux.keys(), set())
        self.assertNotIn(b"docs/assets/readme", linux["README.en.md"])
        for method in ("loha", "boft"):
            example = f"LP-Trainer/examples/config.{method}.toml"
            self.assertIn(example, source)
            self.assertEqual(linux[example], source[example])
            self.assertTrue(build_portable.include(example) and application(example))
            page = f"LP-Trainer/docs/config.{method}.toml.md"
            self.assertNotIn(example, windows)
            self.assertIn(b"\n\x60\x60\x60toml\n" + source[example].rstrip(b"\r\n") + b"\n\x60\x60\x60\n", windows[page])
            for guide in ("LP-Canvas/docs/Adapters.en.md", "LP-Trainer/docs/21-微调算法与底模精度.md"):
                self.assertIn(page, links(guide, windows))
                self.assertNotIn((example + ")").encode(), windows[guide])
        guides = [name for name in source if name.startswith("LP-Canvas/docs/") and name.endswith(".en.md")]
        self.assertIn("LP-Canvas/docs/Node-Reference.en.md", guides)
        self.assertIn("LP-Canvas/docs/User-Guide.en.md", guides)

        for platform, files, start in [
            ("Windows", windows, "LP-Canvas/docs/Windows.en.md"),
            ("Linux", linux, "LP-Canvas/docs/Linux.en.md"),
        ]:
            with self.subTest(platform=platform):
                self.assertTrue(README_IMAGES.isdisjoint(files))
                self.assertIn(start, links("README.md", files))
                for name in guides:
                    self.assertIn(name, files)
                    destinations = list(links(name, files))
                    self.assertTrue(destinations)
                    self.assertEqual(set(destinations) - files.keys(), set(), name)
                    self.assertIn(name, links(destinations[0], files))
                for name in files:
                    if name.endswith(".md"):
                        self.assertEqual(set(links(name, files)) - files.keys(), set(), name)
