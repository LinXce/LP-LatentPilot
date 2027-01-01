"""Close interactions against the production EXE on a private Windows desktop."""
import os
from pathlib import Path

from check import endpoint
from check_desktop import Desktop, Process, choose_native, kernel, restore_canvas, send, text, user, wait
from check_tray import finish_jobs, prepare, submit

# Run UI Automation on the same private desktop as our WebView. No browser
# diagnostics, global input, system-wide keyboard hooks or user windows.
INVOKE = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
try {
    Add-Type -AssemblyName UIAutomationClient
    Add-Type -AssemblyName UIAutomationTypes
    $handle = [System.IntPtr]::new([long]$env:LP_TEST_HWND)
    $match = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::NameProperty,$env:LP_TEST_BUTTON)
    $until = [DateTime]::UtcNow.AddSeconds(7)
    do {
        $window = [System.Windows.Automation.AutomationElement]::FromHandle($handle)
        $button = $window.FindFirst([System.Windows.Automation.TreeScope]::Descendants,$match)
        if ($button) { break }
        Start-Sleep -Milliseconds 100
    } while ([DateTime]::UtcNow -lt $until)
    if (!$button) { throw ('未找到按钮 ' + $env:LP_TEST_BUTTON) }
    $action = $button.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern)
    if ($env:LP_TEST_INVOKE -eq '1') { $action.Invoke() }
} catch {
    [System.IO.File]::WriteAllText($env:LP_TEST_ERROR, $_.ToString())
    exit 1
}
"""


def button(desk, process, hwnd, label, *, invoke=True):
    assert process.poll() is None and hwnd == desk.window(process)
    program = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    error = desk.home / "automation-error.txt"
    args = ["-NoProfile", "-NonInteractive", "-Command", INVOKE]
    env = dict(os.environ, LP_TEST_HWND=str(hwnd), LP_TEST_BUTTON=label,
               LP_TEST_ERROR=str(error), LP_TEST_INVOKE="1" if invoke else "0")
    helper = Process(desk.name, args, desk.home, env, executable=program)
    try:
        assert helper.wait(20) == 0, error.read_text(encoding="utf8") if error.exists() else label
    finally:
        kernel.CloseHandle(helper.handle)


def check():
    desk = Desktop()
    print(desk.home)
    try:
        # Leave time for UI Automation and WebView shutdown before the last update.
        steps = 2048
        native = prepare(desk).replace("max_steps = 512", f"max_steps = {steps}")
        p = desk.launch()
        h = desk.window(p)
        wait(lambda: "LP Canvas" in text(h), 30)
        key = desk.prove()

        def api(path, body=None):
            return endpoint(desk.port, path, key, body)

        def counts():
            return api("monitor?counts=true")

        def job():
            return api("runs/" + queued["id"])

        api("queue", {"paused": True})
        queued = submit(api, native)
        expected = counts()
        assert expected["paused"] and expected["active"] == expected["queued"] == 1
        # Close before Canvas has necessarily refreshed its queue indicator.
        button(desk, p, h, "关闭窗口")
        button(desk, p, h, "取消")
        assert counts() == expected and not user.IsIconic(h)
        send(h, 0x104, 0x73, 0x203E0001)  # Alt+F4
        send(h, 0x10)  # cannot open a second confirmation
        button(desk, p, h, "最小化到托盘")
        wait(lambda: user.IsIconic(h))
        send(h, 0x10)
        choose_native(desk, p, 2)
        assert user.IsIconic(h) and counts() == expected
        restore_canvas(h)
        wait(lambda: "LP Canvas" in text(h))
        button(desk, p, h, "关闭窗口")
        button(desk, p, h, "仅关闭窗口")
        assert p.wait(10) == 0
        assert counts() == expected and job()["status"] == "queued"
        print("PASS live editor X, Alt+F4, duplicate, tray, cancel and window-only close on paused queue")

        monitor = desk.launch("--monitor")
        h = desk.window(monitor)
        wait(lambda: user.GetDlgItem(h, 104))
        send(user.GetDlgItem(h, 104), 0xF5)
        choose_native(desk, monitor, 2)
        assert monitor.poll() is None and counts() == expected
        send(h, 0x104, 0x73, 0x203E0001)
        choose_native(desk, monitor, 1401)
        wait(lambda: user.IsIconic(h))
        send(h, 0x10)
        choose_native(desk, monitor, 1402)
        assert monitor.wait(10) == 0 and counts() == expected
        print("PASS native monitor and minimized close preserve service and paused queue")

        p = desk.launch()
        h = desk.window(p)
        wait(lambda: "LP Canvas" in text(h), 30)
        assert desk.prove() == key
        send(h, 0x10)
        button(desk, p, h, "仅关闭窗口", invoke=False)
        send(h, 0x8003, 1)  # Simulate the EditorFailed notification during a visible prompt.
        wait(lambda: user.GetDlgItem(h, 100))
        send(h, 0x10)
        choose_native(desk, p, 2)
        assert counts() == expected
        send(user.GetDlgItem(h, 100), 0xF5)
        wait(lambda: "LP Canvas" in text(h), 30)
        print("PASS recovery from renderer failure while confirmation is open")

        api("queue", {"paused": False})
        wait(lambda: (job().get("progress") or {}).get("step", 0) >= 1, 150)
        first = job()["progress"]["step"]
        send(h, 0x104, 0x73, 0x203E0001)
        button(desk, p, h, "取消")
        wait(lambda: job()["progress"]["step"] > first, 60)
        send(h, 0x10)
        button(desk, p, h, "最小化到托盘")
        wait(lambda: user.IsIconic(h) and user.GetDlgItem(h, 100), 25)
        restore_canvas(h)
        wait(lambda: "LP Canvas" in text(h), 30)
        assert h == desk.window(p) and job()["status"] == "running"
        print("PASS active prompt to lightweight monitor and back to the same canvas")
        button(desk, p, h, "关闭窗口")
        button(desk, p, h, "仅关闭窗口")
        assert p.wait(10) == 0
        after_close = job()
        step = after_close["progress"]["step"]
        assert after_close["status"] == "running" and first < step < steps
        wait(lambda: job()["progress"]["step"] > step, 60)
        print("PASS cancel and UI-only close at step", step, "with updates continuing after exit")
        wait(lambda: not counts()["active"], 240)
        result = job()
        assert result["status"] == "succeeded" and result["result"]["integrity"] == "verified"
        metrics = "runs/" + queued["id"] + "/events?metrics=true&limit=1000&after="
        cursor = 0
        progress = []
        while events := api(metrics + str(cursor))["events"]:
            assert events[-1]["seq"] > cursor
            cursor = events[-1]["seq"]
            progress.extend(e["step"] for e in events)
        assert progress == list(range(1, steps + 1))
        assert api("runs")["total"] == 1
        print("PASS original service, one uninterrupted job, verified result, steps", len(progress))

        p = desk.launch()
        h = desk.window(p)
        wait(lambda: "LP Canvas" in text(h), 30)
        button(desk, p, h, "关闭窗口")
        assert p.wait(10) == 0 and desk.prove() == key
        assert api("runs")["total"] == 1 and not counts()["active"]
        print("PASS completed history alone never triggers a task warning")
    finally:
        finish_jobs(desk)


if __name__ == "__main__":
    check()
