import base64
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

try:
    import httpx

    from lp_service.api import create_app
    from lp_service.dataset_gallery import scan
    from lp_trainer.data.samples import count_pairs
    from lp_trainer.files import UserError
except ImportError:
    raise unittest.SkipTest("gallery HTTP tests need service and httpx") from None


class DatasetGalleryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.data = root / "图片"
        self.data.mkdir()
        self.app = create_app(root / "service")
        self.roots = self.app.state.roots
        self.ref = self.roots.add("data", self.data)
        self.api = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://127.0.0.1:7357")
        )
        session = await self.api.get("/api/v1/session", headers={"X-LP-Canvas": "1"})
        self.auth = {"X-LP-Session": session.json()["token"]}
        self.path = "/api/v1/library/gallery"

    async def test_relative_pairs_missing_conflicts_and_authorized_images(self):
        for relative in ("cool/test/1.png", "warm/test/1.jpg", "cool/2.png", "warm/3.png", "warm/3.jpg"):
            target = self.data / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 64), "red").save(target)
        path = "/api/v1/library/paired"
        body = {"negative": self.ref + "/cool", "positive": self.ref + "/warm"}
        page = (await self.api.post(path, json=body, headers=self.auth)).json()
        self.assertEqual((page["pairs"], page["missing"], page["conflicts"]), (1, 1, 1))
        self.assertEqual(page["items"][-1]["name"], "test/1")
        for key, item in zip(page["keys"], page["items"][-1]["sides"], strict=True):
            image = await self.api.get(f"{self.path}/{key}/{item}/thumb", headers=self.auth)
            self.assertEqual(image.json()["width"], 32)
            large = await self.api.get(f"{self.path}/{key}/{item}/large", headers=self.auth)
            self.assertEqual(Image.open(BytesIO(large.content)).size, (32, 64))
        result = await self.api.get(path + "/" + "/".join(page["keys"]) + "?issues=true", headers=self.auth)
        self.assertEqual(result.json()["total"], 2)
        swapped = await self.api.get(path + "/" + "/".join(reversed(page["keys"])), headers=self.auth)
        self.assertEqual(swapped.status_code, 410)
        listing = path + "/" + "/".join(page["keys"])
        found = (await self.api.get(listing, params={"q": "TEST/"}, headers=self.auth)).json()
        self.assertEqual(found["items"], page["items"][-1:])
        for _ in range(3):
            await self.gallery()
        self.assertEqual((await self.api.get(listing, headers=self.auth)).status_code, 410)
        unsafe = await self.api.post(path, json={**body, "negative": self.ref + "/../"}, headers=self.auth)
        self.assertGreaterEqual(unsafe.status_code, 400)

    async def gallery(self, payload=None, expected=200):
        params = {"data.directory": self.ref, **(payload or {})}
        reply = await self.api.post(self.path, json={"payload": params}, headers=self.auth)
        self.assertEqual(reply.status_code, expected, reply.text[:200])
        return reply.json()

    async def test_cover_matches_first_gallery_image_without_evicting_gallery_sessions(self):
        path = self.path + "/cover"
        params = {"data.directory": self.ref}

        async def cover(recursive=False):
            response = await self.api.post(path, headers=self.auth,
                                           json={"payload": {**params, "data.recursive": recursive}})
            self.assertEqual(response.status_code, 200)
            return response.json()

        self.assertIsNone(await cover())
        for name, size in (("b.png", (600, 300)), ("A/a.jpg", (300, 700)), ("A/a.PNG", (90, 90)),
                           ("zz/nested.png", (50, 50))):
            file = self.data / name
            file.parent.mkdir(exist_ok=True)
            Image.new("RGB", size, "blue").save(file)
        (self.data / "b.txt").write_text("private label")
        page = await self.gallery({"data.recursive": True})
        for _ in range(3):
            await self.gallery()
        with patch("PIL.Image.open", wraps=Image.open) as decode:
            first = await cover()
            self.assertEqual(decode.call_count, 1)
        self.assertEqual(set(first), {"name", "url", "width", "height"})
        self.assertEqual((first["name"], first["width"], first["height"]), ("b.png", 600, 300))
        thumb = Image.open(BytesIO(base64.b64decode(first["url"].split(",", 1)[1])))
        self.assertEqual(thumb.size, (320, 160))
        recursive = await cover(True)
        self.assertEqual(recursive["name"], Path(page["items"][0]["name"]).name)
        original = await self.api.get(self.path + "/" + page["key"] + "/0/thumb", headers=self.auth)
        self.assertEqual(original.status_code, 200)
        self.assertEqual(recursive["url"], original.json()["url"])
        for payload in ({"data.directory": self.ref + "/../"}, {**params, "data.recursive": "no"}):
            result = await self.api.post(path, headers=self.auth, json={"payload": payload})
            self.assertTrue(400 <= result.status_code < 500)

    async def test_shared_gallery_contract(self):
        contract = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["dataset_gallery"]
        capabilities = (await self.api.get("/api/v1/capabilities")).json()
        self.assertIn("dataset_gallery", capabilities["features"])
        payload = {**contract["payload"], "data.directory": self.ref}
        listing = await self.gallery(payload)
        self.assertEqual(list(listing["counts"]), contract["states"])
        self.assertEqual(listing["limit"], contract["limit"])

    async def test_pairing_matches_training_without_loading_contents(self):
        sub = self.data / "分组"
        sub.mkdir()
        for name in ("海岸.jpg", "海岸.TXT", "分组/海岸.webp", "分组/海岸.txt",
                     "分组/天空.jpeg", "分组/天空.CAPTION", "海岸.txt.bak", "skip.gif"):
            (self.data / name).touch()
        with patch("PIL.Image.open", side_effect=AssertionError("listing decoded a file")):
            self.assertEqual((await self.gallery())["total"], 1)
            listing = await self.gallery({"data.recursive": True})
            self.assertEqual(listing["counts"], {"all": 3, "missing": 1, "paired": 2, "conflict": 0, "fixed": 0})
            by_name = {entry["name"]: entry["state"] for entry in listing["items"]}
            self.assertEqual(by_name["分组/海岸.webp"], "paired")
            self.assertEqual(by_name["分组/天空.jpeg"], "missing")
            other = await self.gallery({"data.recursive": True, "data.caption_extension": ".caption"})
            self.assertEqual(other["counts"]["paired"], 1)
            (self.data / "海岸.BMP").touch()
            self.assertEqual((await self.gallery())["counts"]["conflict"], 2)
            with self.assertRaises(UserError):
                count_pairs({"directory": str(self.data), "caption_format": "text",
                             "caption_extension": ".txt", "recursive": True})

    async def test_original_dimensions_rotation_transparency_and_label(self):
        exif = Image.Exif()
        exif[274] = 6
        exif[270] = "private camera note"
        Image.new("RGB", (2400, 1200), "navy").save(self.data / "A.jpg", exif=exif)
        Image.new("RGBA", (90, 80), (1, 2, 3, 0)).save(self.data / "B.png")
        (self.data / "a.TXT").write_text("\ufeff海岸, sky\n", encoding="utf-8")
        before = {p: p.read_bytes() for p in self.data.iterdir()}
        listing = await self.gallery()
        base = self.path + "/" + listing["key"]
        preview = (await self.api.get(base + "/0/thumb")).json()
        self.assertEqual((preview["width"], preview["height"]), (1200, 2400))
        thumb = Image.open(BytesIO(base64.b64decode(preview["url"].split(",", 1)[1])))
        self.assertEqual(thumb.size, (160, 320))
        self.assertFalse(thumb.getexif())
        full = await self.api.get(base + "/0/large")
        self.assertEqual(full.headers["cache-control"], "no-store")
        self.assertEqual(full.headers["content-type"], "image/jpeg")
        self.assertNotIn(b"private camera note", full.content)
        self.assertEqual(Image.open(BytesIO(full.content)).size, (1024, 2048))
        rgba = await self.api.get(base + "/1/large")
        self.assertEqual(Image.open(BytesIO(rgba.content)).getpixel((3, 3))[3], 0)
        self.assertEqual((await self.api.get(base + "/0/caption")).json(), {"name": "a.TXT", "text": "海岸, sky"})
        self.assertEqual((await self.api.get(base + "/1/caption")).status_code, 404)
        self.assertEqual(before, {p: p.read_bytes() for p in self.data.iterdir()})

    async def test_reject_animated_and_oversized_media_without_blocking_neighbors(self):
        one = Image.new("RGB", (12, 8), "navy")
        one.save(self.data / "animation.png", save_all=True, append_images=[Image.new("RGB", one.size, "red")])
        one.save(self.data / "normal.webp")
        listing = await self.gallery()
        path = self.path + "/" + listing["key"]
        animated = await self.api.get(path + "/0/thumb")
        self.assertEqual(animated.status_code, 422)
        self.assertIn("动图", animated.json()["error"]["message"])
        # Exercise the guard without actually allocating a very large image.
        with patch("lp_service.dataset_media.Image.open") as opening:
            source = opening.return_value.__enter__.return_value
            source.size = (8000, 6100)
            too_large = await self.api.get(path + "/1/large")
            self.assertEqual(too_large.status_code, 422)
            self.assertIn("4800", too_large.json()["error"]["message"])
            source.thumbnail.assert_not_called()
        self.assertEqual((await self.api.get(path + "/1/thumb")).status_code, 200)

    async def test_filter_page_ids_tolerate_bad_files_and_dropped_index(self):
        for i in range(55):
            (self.data / f"frame{i:03}.png").touch()
        (self.data / "frame054.txt").write_text("last", encoding="utf8")
        listing = await self.gallery()
        self.assertEqual(len(listing["items"]), 48)
        path = self.path + "/" + listing["key"]
        page = (await self.api.get(path, params={"offset": 48})).json()
        self.assertEqual([row["id"] for row in page["items"]], list(range(48, 55)))
        filtered = (await self.api.get(path, params={"state": "paired", "q": "FRAME05"})).json()
        self.assertEqual(filtered["total"], 1)
        self.assertEqual(filtered["counts"]["missing"], 4)
        self.assertEqual(filtered["items"][0]["id"], 54)
        self.assertEqual((await self.api.get(path + "/0/thumb")).status_code, 422)
        self.assertEqual((await self.api.get(path + "/54/caption")).json()["text"], "last")
        for _ in range(4):
            await self.gallery()
        self.assertEqual((await self.api.get(path)).status_code, 410)

    async def test_session_and_role_restrictions_and_file_changes(self):
        (self.data / "a.png").touch()
        for wrong in ("", str(self.data), self.ref + "/../outside", self.roots.add("models", self.data)):
            await self.gallery({"data.directory": wrong}, 422)
        await self.gallery({"data.caption_extension": ".ini"}, 422)
        await self.gallery({"data.recursive": "true"}, 422)
        listing = await self.gallery()
        path = self.path + "/" + listing["key"]
        for suffix in ("/-1/thumb", "/1/large", "/0/original"):
            self.assertEqual((await self.api.get(path + suffix)).status_code, 404)
        self.assertEqual((await self.api.get(path, params={"state": "other"})).status_code, 422)
        self.assertEqual((await self.api.post(self.path, json={})).status_code, 403)
        (self.data / "a.png").unlink()
        self.assertEqual((await self.api.get(path + "/0/large")).status_code, 404)
        self.api.cookies.clear()
        self.assertEqual((await self.api.get(path + "/0/large")).status_code, 403)
        self.assertEqual((await self.api.get(path)).status_code, 403)

    async def test_caption_limits_and_fixed_never_reads_sidecar(self):
        self.assertEqual((await self.gallery())["items"], [])
        (self.data / "one.bmp").touch()
        caption = self.data / "one.txt"
        caption.touch()
        path = self.path + "/" + (await self.gallery())["key"] + "/0/caption"
        for bad in (b"", b"hi\x00", b"\xff", b"0" * (1024 * 1024 + 1)):
            caption.write_bytes(bad)
            self.assertEqual((await self.api.get(path)).status_code, 422)
        fixed = await self.gallery({"data.caption_format": "fixed"})
        self.assertEqual(fixed["counts"]["fixed"], 1)
        self.assertEqual((await self.api.get(self.path + "/" + fixed["key"] + "/0/caption")).status_code, 404)

    async def test_quality_chunks_filter_across_pages_and_do_not_write(self):
        from lp_service.dataset_quality import FILTERS
        contract = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["dataset_quality"]
        self.assertEqual(list(FILTERS), contract["filters"])
        self.assertIn("dataset_quality", (await self.api.get("/api/v1/capabilities")).json()["features"])
        for i in range(51):
            Image.new("RGB", (15, 4), (0, 0, i % 50)).save(self.data / f"row-{i:02d}.png")
            (self.data / f"row-{i:02d}.txt").write_bytes(b"sea, Blue_Sky, blue sky" if i else b"\xff")
        (self.data / "bad.jpg").write_bytes(b"not a jpeg")
        before = {p: p.read_bytes() for p in self.data.iterdir()}
        page = await self.gallery({"data.caption_format": "tags"})
        key = self.path + "/" + page["key"]
        self.assertNotIn("quality", page)
        self.assertEqual((await self.api.post(key + "/quality", json={})).status_code, 403)
        self.assertEqual((await self.api.get(key + "?state=duplicate")).status_code, 422)
        scanned = 0
        while True:
            reply = await self.api.post(key + "/quality", headers=self.auth, json={})
            self.assertEqual(reply.status_code, 200)
            progress = reply.json()
            self.assertGreater(progress["scanned"], scanned)
            self.assertLessEqual(progress["scanned"] - scanned, 24)
            scanned = progress["scanned"]
            if progress["done"]:
                break
            self.assertNotIn("quality", (await self.api.get(key)).json())
        self.assertEqual(scanned, 52)
        review = (await self.api.get(key + "?state=review&offset=48")).json()
        self.assertEqual(len(review["items"]), 4)
        counts = review["counts"]
        self.assertEqual([counts[k] for k in FILTERS], [52, 1, 1, 2, 51, 51])
        self.assertEqual(review["quality"]["sizes"], [51, 0, 0])
        self.assertEqual(dict(review["quality"]["tags"]), {"blue sky": 50, "sea": 50})
        dup = (await self.api.get(key + "?state=duplicate&q=row-50")).json()
        self.assertEqual(dup["total"], 1)
        self.assertEqual(dup["items"][0]["peer"], {"count": 2, "name": "row-00.png"})
        self.assertEqual(before, {p: p.read_bytes() for p in self.data.iterdir()})

    async def test_mixed_captions_use_the_same_priority_and_preview_as_training(self):
        for i, text in enumerate(['1girl, light_blue, blue eyes', 'Is it blue, or green?',
                                  '{"caption":{"long":"blue", "medium":"red", "short":"blue"}}',
                                  '{"summary": {}, "items":[]}', '{"unknown": "value"}']):
            Image.new("RGB", (16, 16), (0, 0, i)).save(self.data / f"{i}.png")
            (self.data / f"{i}.txt").write_text(text, encoding="utf-8-sig")
        (self.data / "2.json").write_text('{"short":"wrong"}', encoding="utf8")
        page = await self.gallery({"data.caption_format": "auto"})
        key = self.path + "/" + page["key"]
        views = [(await self.api.get(f"{key}/{i}/caption", headers=self.auth)).json() for i in range(5)]
        self.assertEqual([r["mode"] for r in views[:4]], ["tags", "text", "variants", "layout_json"])
        self.assertEqual(views[2]["name"], "2.txt")
        self.assertEqual(views[2]["variants"], ["blue", "red"])
        self.assertIn("warning", views[4])
        while not (await self.api.post(key + "/quality", headers=self.auth, json={})).json()["done"]:
            pass
        result = (await self.api.get(key + "?state=bad_caption", headers=self.auth)).json()
        self.assertEqual([p["id"] for p in result["items"]], [4])

    async def test_quality_layout_integrity_and_multiline_tags(self):
        for i, text in enumerate(['{"summary":{}}', '{"summary":{},"items":[1]}',
                                  '{"summary":{},"summary":{}}', 'sky, sun\nsky. on the left "other, text"']):
            Image.new("RGB", (8, 8), (0, 0, i)).save(self.data / f"img-{i}.png")
            (self.data / f"img-{i}.txt").write_text(text, encoding="utf8")
        for mode in ("layout_json", "tags"):
            page = await self.gallery({"data.caption_format": mode})
            key = self.path + "/" + page["key"]
            while not (await self.api.post(key + "/quality", headers=self.auth, json={})).json()["done"]:
                pass
            result = (await self.api.get(key + "?state=bad_caption")).json()
            if mode == "layout_json":
                self.assertEqual([p["id"] for p in result["items"]], [1, 2])
            else:
                self.assertEqual(dict(result["quality"]["tags"]), {"sky": 1, "sun": 1})

    async def test_quality_fixed_ignores_labels_and_handles_missing_files(self):
        Image.new("RGB", (1024, 512)).save(self.data / "ok.png")
        (self.data / "ok.txt").touch()
        (self.data / "old.png").touch()
        page = await self.gallery({"data.caption_format": "fixed"})
        key = self.path + "/" + page["key"]
        (self.data / "old.png").unlink()
        with patch("lp_service.dataset_quality.caption_text", side_effect=AssertionError("read a label")):
            self.assertTrue((await self.api.post(key + "/quality", headers=self.auth, json={})).json()["done"])
        data = (await self.api.get(key + "?state=review")).json()
        self.assertEqual(data["counts"]["review"], 1)
        self.assertEqual(data["items"][0]["issues"], ["unreadable"])
        self.assertEqual(data["quality"]["sizes"], [0, 1, 0])

    async def test_replaced_subfolder_cannot_redirect_preview(self):
        sub = self.data / "part"
        sub.mkdir()
        (sub / "one.jpg").touch()
        (sub / "one.txt").touch()
        index = scan(self.roots, {"data.directory": self.ref, "data.recursive": True})
        other = self.data.parent / "other"
        sub.rename(other)
        try:
            sub.symlink_to(other, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"cannot make a symlink here: {exc}")
        with self.assertRaises(UserError):
            index.file(self.roots, 0)
        with self.assertRaises(UserError):
            index.file(self.roots, 0, caption=True)
        self.assertEqual((await self.gallery({"data.recursive": True}))["items"], [])
