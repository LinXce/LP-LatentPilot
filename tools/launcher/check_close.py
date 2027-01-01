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
    $pattern = if ($env:LP_TEST_VALUE) {
        [System.Windows.Automation.ValuePattern]::Pattern
    } else {
        [System.Windows.Automation.InvokePattern]::Pattern
    }
    $action = $null
    $expand = $false
    $toggle = $false
    $select = $false
    do {
        $window = [System.Windows.Automation.AutomationElement]::FromHandle($handle)
        $matchesByName = $window.FindAll([System.Windows.Automation.TreeScope]::Descendants,$match)
        foreach ($item in $matchesByName) {
            if (!$item.Current.IsEnabled) { continue }
            if ($item.TryGetCurrentPattern($pattern,[ref]$action)) { break }
            if (!$env:LP_TEST_VALUE -and $item.TryGetCurrentPattern(
                [System.Windows.Automation.SelectionItemPattern]::Pattern,[ref]$action)) {
                $select = $true
                break
            }
            if (!$env:LP_TEST_VALUE -and $item.TryGetCurrentPattern(
                [System.Windows.Automation.TogglePattern]::Pattern,[ref]$action)) {
                $toggle = $true
                break
            }
            if (!$env:LP_TEST_VALUE -and $item.TryGetCurrentPattern(
                [System.Windows.Automation.ExpandCollapsePattern]::Pattern,[ref]$action)) {
                $expand = $true
                break
            }
        }
        if ($action) { break }
        Start-Sleep -Milliseconds 100
    } while ([DateTime]::UtcNow -lt $until)
    if (!$action) {
        $available = foreach ($item in $matchesByName) {
            $item.Current.ControlType.ProgrammaticName
            $item.GetSupportedPatterns() | ForEach-Object { $_.ProgrammaticName }
        }
        throw ('未找到可操作控件 ' + $env:LP_TEST_BUTTON + ' ' + ($available -join ', '))
    }
    if ($env:LP_TEST_VALUE) {
        if ($env:LP_TEST_INVOKE -eq '1') { $action.SetValue($env:LP_TEST_VALUE) }
        elseif ($action.Current.Value -ne $env:LP_TEST_VALUE) { throw '未保存的工作流名称已改变' }
    } elseif ($env:LP_TEST_INVOKE -eq '1') {
        if ($toggle) { $action.Toggle() } elseif ($expand) { $action.Expand() }
        elseif ($select) { $action.Select() } else { $action.Invoke() }
    }
} catch {
    [System.IO.File]::WriteAllText($env:LP_TEST_ERROR, $_.ToString())
    exit 1
}
"""


def control(desk, process, hwnd, label, *, invoke=True, value=""):
    assert process.poll() is None and hwnd == desk.window(process)
    program = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    error = desk.home / "automation-error.txt"
    args = ["-NoProfile", "-NonInteractive", "-Command", INVOKE]
    env = dict(os.environ, LP_TEST_HWND=str(hwnd), LP_TEST_BUTTON=label,
               LP_TEST_ERROR=str(error), LP_TEST_INVOKE="1" if invoke else "0", LP_TEST_VALUE=value)
    helper = Process(desk.name, args, desk.home, env, executable=program)
    try:
        assert helper.wait(20) == 0, error.read_text(encoding="utf8") if error.exists() else label
    finally:
        kernel.CloseHandle(helper.handle)


def acknowledge_warning(desk, process):
    def notice():
        return next((h for h in desk.windows(process.pid)
                     if text(h, classname=True) == "#32770" and user.IsWindowVisible(h)
                     and text(h) == "尚未退出 · LP-LatentPilot"), None)

    dialog = wait(notice)
    send(dialog, 0x10)  # Acknowledge the single-action message box.
    wait(lambda: not notice())


def draft_warning(desk, process):
    return wait(lambda: next((h for h in desk.windows(process.pid)
                              if text(h, classname=True) == "#32770" and user.IsWindowVisible(h)
                              and text(h) == "LP-LatentPilot"), None))


def check():
    desk = Desktop()
    print(desk.home)
    try:
        # Leave time for UI Automation while a real CPU worker is running.
        steps = 2048
        native = prepare(desk).replace("max_steps = 512", f"max_steps = {steps}")

        def open_canvas():
            process = desk.launch()
            hwnd = desk.window(process)
            wait(lambda: "LP Canvas" in text(hwnd), 30)
            return process, hwnd, desk.prove()

        p, h, key = open_canvas()
        control(desk, p, h, "最小化到任务栏")
        wait(lambda: user.IsIconic(h))
        assert user.IsWindowVisible(h)
        assert desk.prove() == key
        restore_canvas(h)
        # Exercise the actual WebView controls and the fixed-message monitor bridge.
        palette = desk.home / "desktop-webview" / "lp-monitor.ini"
        control(desk, p, h, "设置")
        for choice, expected in (("简约", 2), ("深色主题", 3), ("经典", 1), ("浅色主题", 0)):
            control(desk, p, h, choice)
            wait(lambda: palette.exists() and f"palette={expected}".encode() in palette.read_bytes())
        print("PASS both monitor designs and light/dark palette changes")
        control(desk, p, h, "关闭窗口")
        desk.exited(p)
        p, h, new_key = open_canvas()
        assert key != new_key
        key = new_key
        print("PASS idle minimize keeps service, editor X exits and relaunch obtains a fresh session")

        def api(path, body=None):
            return endpoint(desk.port, path, key, body)

        def counts():
            return api("monitor?counts=true")

        def job():
            return api("runs/" + queued["id"])

        control(desk, p, h, "新建工作流")
        draft_name = "尚未保存的退出测试"
        control(desk, p, h, "新工作流名称", value=draft_name)
        send(h, 0x104, 0x73, 0x203E0001)
        dialog = draft_warning(desk, p)
        assert not counts()["closing"]
        send(dialog, 0x111, 7)  # WM_COMMAND, IDNO
        wait(lambda: not user.IsWindowVisible(dialog))
        control(desk, p, h, "新工作流名称", invoke=False, value=draft_name)
        assert desk.prove() == key and not counts()["closing"]
        # A task appears while the unsaved dialog is open. Confirming discard
        # must not authorize stopping an unseen new job, or lose this edit.
        send(h, 0x10)
        dialog = draft_warning(desk, p)
        api("queue", {"paused": True})
        queued = submit(api, native)
        send(dialog, 0x111, 6)  # WM_COMMAND, IDYES
        acknowledge_warning(desk, p)
        assert desk.prove() == key and not counts()["closing"]
        control(desk, p, h, "新工作流名称", invoke=False, value=draft_name)
        control(desk, p, h, "取消")
        print("PASS draft cancellation and late submission while idle, service and pending edit preserved")
        expected = counts()
        assert expected["paused"] and expected["active"] == expected["queued"] == 1
        # Close before Canvas has necessarily refreshed its queue indicator.
        control(desk, p, h, "关闭窗口")
        control(desk, p, h, "取消")
        assert counts() == expected and not user.IsIconic(h)
        send(h, 0x104, 0x73, 0x203E0001)  # Alt+F4
        send(h, 0x10)  # cannot open a second confirmation
        control(desk, p, h, "最小化到托盘")
        wait(lambda: user.IsIconic(h))
        send(h, 0x10)
        choose_native(desk, p, 2)
        assert user.IsIconic(h) and counts() == expected
        restore_canvas(h)
        wait(lambda: "LP Canvas" in text(h))
        control(desk, p, h, "关闭窗口")
        control(desk, p, h, "停止并退出", invoke=False)
        # Same name, same counts, different job. Only the atomic ID check can
        # tell that the previous confirmation no longer covers this queue.
        previous = queued["id"]
        api("runs/" + previous + "/control", {"action": "cancel"})
        queued = submit(api, native)
        assert queued["id"] != previous and counts() == expected
        control(desk, p, h, "停止并退出")
        acknowledge_warning(desk, p)
        assert p.poll() is None and desk.prove() == key and job()["status"] == "queued"
        print("PASS same-name replacement rejected and original window recovered")
        send(h, 0x104, 0x73, 0x203E0001)
        control(desk, p, h, "停止并退出")
        desk.exited(p)
        print("PASS editor X, Alt+F4, duplicate, tray, cancel, stale same-count consent and paused exit")
        monitor = desk.launch("--monitor")
        h = desk.window(monitor)
        wait(lambda: user.GetDlgItem(h, 104))
        key = desk.prove()
        assert counts() == expected and job()["status"] == "queued"
        send(user.GetDlgItem(h, 104), 0xF5)
        choose_native(desk, monitor, 2)
        assert monitor.poll() is None and counts() == expected
        send(h, 0x104, 0x73, 0x203E0001)
        choose_native(desk, monitor, 1401)
        wait(lambda: user.IsIconic(h))
        send(h, 0x10)
        choose_native(desk, monitor, 1402)
        desk.exited(monitor)
        p, h, key = open_canvas()
        assert counts() == expected and job()["status"] == "queued"
        print("PASS native monitor and minimized exit stop the service and preserve the paused queue")

        send(h, 0x10)
        control(desk, p, h, "停止并退出", invoke=False)
        send(h, 0x8003, 1)  # Simulate the EditorFailed notification during a visible prompt.
        wait(lambda: user.GetDlgItem(h, 100))
        send(h, 0x10)
        choose_native(desk, p, 2)
        assert counts() == expected
        send(user.GetDlgItem(h, 100), 0xF5)
        wait(lambda: "LP Canvas" in text(h), 30)
        print("PASS recovery from renderer failure while confirmation is open")

        later = submit(api, native.replace(f"max_steps = {steps}", "max_steps = 4"))
        # The IDs do not change when another client resumes the paused queue.
        # Consent given for waiting jobs must not stop one that has since started.
        send(h, 0x10)
        control(desk, p, h, "停止并退出", invoke=False)
        api("queue", {"paused": False})
        wait(lambda: (job().get("progress") or {}).get("step", 0) >= 1, 150)
        first = job()["progress"]["step"]
        control(desk, p, h, "停止并退出")
        acknowledge_warning(desk, p)
        assert desk.prove() == key and job()["status"] == "running"
        wait(lambda: job()["progress"]["step"] > first, 60)
        print("PASS stale queued-only confirmation cannot stop a newly running job")
        first = job()["progress"]["step"]
        send(h, 0x104, 0x73, 0x203E0001)
        control(desk, p, h, "取消")
        wait(lambda: job()["progress"]["step"] > first, 60)
        send(h, 0x10)
        control(desk, p, h, "最小化到托盘")
        wait(lambda: user.IsIconic(h) and user.GetDlgItem(h, 100), 25)
        before = job()["progress"]["step"]
        wait(lambda: job()["progress"]["step"] > before, 60)
        assert counts()["queued"] == 1 and desk.prove() == key
        restore_canvas(h)
        wait(lambda: "LP Canvas" in text(h), 30)
        assert h == desk.window(p) and job()["status"] == "running"
        print("PASS active prompt to lightweight monitor and back to the same canvas")
        control(desk, p, h, "关闭窗口")
        control(desk, p, h, "停止并退出")
        desk.exited(p, 100)

        p, h, key = open_canvas()
        stopped = job()
        assert stopped["status"] == "stopped", stopped.get("error")
        record = stopped["result"]
        assert record["integrity"] == "verified" and before < record["step"] < steps
        checkpoint = record["checkpoints"][-1]
        assert checkpoint["step"] == record["step"]
        assert (Path(stopped["directory"]) / checkpoint["path"]).is_dir()
        assert counts() == expected and api("runs/" + later["id"])["status"] == "queued"
        print("PASS live editor X exits after verified checkpoint at step", record["step"], "queue retained")

        api("queue", {"paused": False})
        wait(lambda: not counts()["active"], 150)
        completed = api("runs/" + later["id"])
        assert completed["status"] == "succeeded" and completed["result"]["integrity"] == "verified"
        assert stopped["directory"] != completed["directory"]
        assert api("runs")["total"] == 3
        control(desk, p, h, "关闭窗口")
        desk.exited(p)
        print("PASS manual queue resume, verified output and silent exit with only finished history")

        p, h, key = open_canvas()
        queued = submit(api, native)
        wait(lambda: (job().get("progress") or {}).get("step", 0) >= 1, 150)
        api("runs/" + queued["id"] + "/live", {"action": "pause", "revision": 0})
        wait(lambda: job().get("live", {}).get("paused"), 60)
        frozen = job()["live"]["step"]
        send(h, 0x104, 0x73, 0x203E0001)
        control(desk, p, h, "取消")
        assert job()["live"]["paused"] and job()["live"]["step"] == frozen
        send(h, 0x104, 0x73, 0x203E0001)
        control(desk, p, h, "停止并退出")
        desk.exited(p, 100)
        p, h, key = open_canvas()
        result = job()
        assert result["status"] == "stopped" and result["result"]["integrity"] == "verified"
        checkpoint = result["result"]["checkpoints"][-1]
        assert 0 < checkpoint["step"] == result["result"]["step"] == frozen < steps
        assert (Path(result["directory"]) / checkpoint["path"]).is_dir()
        assert not counts()["active"]
        print("PASS paused Alt+F4 cancel retains pause, exit verifies checkpoint at the paused step", frozen)
        control(desk, p, h, "引擎已连接")
        control(desk, p, h, "退出应用和服务")
        desk.exited(p)
        print("PASS settings exit uses the same desktop shutdown path")
    finally:
        finish_jobs(desk)


if __name__ == "__main__":
    check()
