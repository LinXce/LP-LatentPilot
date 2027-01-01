"""Review background conversion from a real isolated desktop, without training."""

from pathlib import Path

from check import endpoint
from check_close import control
from check_close_idle import alt_f4
from check_desktop import Desktop, send, text, wait
from check_tray import prepare


def check():
    desk = Desktop()
    try:
        prepare(desk)
        process = desk.launch()
        hwnd = desk.window(process)
        wait(lambda: "LP Canvas" in text(hwnd), 30)
        token = desk.prove()

        def api(path, body=None):
            return endpoint(desk.port, path, token, body)

        def ui(label, *, invoke=True):
            control(desk, process, hwnd, label, invoke=invoke)

        ui("关闭窗口", invoke=False)
        root = next(x["ref"] for x in api("resources")["roots"] if x["role"] == "models")
        model = api("library/save", dict(name="测试模型", kind="model",
                    payload={"components.base_model": "moss_image_base", "model.root": root}))

        def convert(mode):
            review = api("models/preview-quantize", dict(id=model["id"], revision=model["revision"],
                                                         mode=mode, folder=root))
            destination = Path(review["path"])
            assert destination.resolve().is_relative_to(desk.home.resolve()) and not destination.exists()
            api("models/quantize", dict(review["request"], proof=review["proof"]))
            operation = wait(lambda: api("monitor?counts=true").get("operation"))
            assert operation["name"] == "创建量化副本"
            return destination

        first = convert("int8")
        send(hwnd, 0x10)  # One title-bar close while the worker owns the CPU conversion.
        ui("停止并退出", invoke=False)
        ui("取消")
        assert not api("monitor?counts=true")["closing"]
        wait(lambda: api("models/quantize")["status"] != "running", 45)
        assert first.is_file() and api("models/quantize")["status"] == "complete"
        assert "operation" not in api("monitor?counts=true")
        print("PASS one close, operation prompt, cancel and finish CPU conversion", flush=True)

        second = convert("fp8")
        alt_f4(hwnd)
        ui("停止并退出")
        desk.exited(process)
        # The operation may have finished naturally during confirmation.
        assert first.is_file()
        assert not second.exists() or second.is_file() and second.stat().st_size > 0
        assert not list((desk.home / "tiny" / "model").glob(".lp-quant-*"))
        print("PASS Alt+F4, confirm, release service and preserve finished copy", flush=True)
    finally:
        desk.close()


if __name__ == "__main__":
    check()
