"""Check both UI languages on a private desktop. Never resume the test queue."""

from check import endpoint
from check_close import control
from check_close_idle import alt_f4
from check_desktop import Desktop, send, text, user, wait
from check_tray import prepare, submit


def check():
    desk = Desktop()
    print(desk.home, flush=True)
    settings = desk.home / "desktop-webview" / "lp-monitor.ini"

    def api(path, body=None):
        return endpoint(desk.port, path, key, body)

    def ui(label, **options):
        control(desk, process, window, label, **options)

    def monitor_labels(title, back, refresh):
        wait(lambda: title in text(window))
        wait(lambda: user.GetDlgItem(window, 100))
        for button, label in ((100, back), (101, refresh)):
            actual = text(user.GetDlgItem(window, button))
            assert actual == label, (actual, label)

    def on_canvas():
        wait(lambda: "LP Canvas" in text(window), 30)

    def confirm(button):
        def dialog():
            return next(
                (h for h in desk.windows(process.pid)
                 if text(h, classname=True) == "#32770" and user.IsWindowVisible(h)
                 and text(h) == "Quit app and service · LP-LatentPilot"),
                None,
            )

        alt_f4(window)
        send(wait(dialog), 0x400 + 102, button)  # TDM_CLICK_BUTTON
        wait(lambda: process.poll() is not None or not dialog())

    try:
        native = prepare(desk)
        process = desk.launch()
        window = desk.window(process)
        key = desk.prove()
        on_canvas()
        ui("设置")
        ui("English")
        wait(lambda: settings.exists() and b"english=1" in settings.read_bytes())
        ui("Close window")
        desk.exited(process)
        print("PASS Chinese default, live switch and English close", flush=True)

        process = desk.launch("--monitor")
        window = desk.window(process)
        key = desk.prove()
        monitor_labels("Compact monitor", "Back to canvas", "Refresh")
        api("queue", {"paused": True})
        assert api("monitor?counts=true")["paused"]
        job = submit(api, native)["id"]
        confirm(2)  # Cancel in the native prompt.
        assert process.poll() is None and api("runs/" + job)["status"] == "queued"
        confirm(1402)
        desk.exited(process)
        print("PASS cached English monitor, cancel and confirm with a paused queue", flush=True)

        process = desk.launch()
        window = desk.window(process)
        key = desk.prove()
        on_canvas()
        ui("Close window")
        ui("Stop and quit", invoke=False)
        ui("Cancel")
        assert api("runs/" + job)["status"] == "queued"
        api("runs/" + job + "/control", {"action": "cancel"})
        ui("Settings")
        ui("简体中文")
        wait(lambda: b"english=0" in settings.read_bytes())
        ui("关闭窗口")
        desk.exited(process)
        print("PASS persisted editor language, English exit dialog and switch back", flush=True)

        process = desk.launch("--monitor")
        window = desk.window(process)
        monitor_labels("轻量监视", "返回画布", "刷新")
        send(window, 0x10)
        desk.exited(process)
        print("PASS Chinese monitor after relaunch", flush=True)
    finally:
        try:
            if desk.instance and (desk.home / "canvas-instance.json").is_file():
                key = desk.prove()
                for row in api("runs")["runs"]:
                    if row["status"] == "queued":
                        api("runs/" + row["id"] + "/control", {"action": "cancel"})
        finally:
            desk.close()


if __name__ == "__main__":
    check()
