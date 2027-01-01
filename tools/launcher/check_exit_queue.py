"""Exit a real, already running service with a paginated queue on an isolated desktop."""

from uuid import uuid4

from check import endpoint
from check_close import acknowledge_warning
from check_desktop import Desktop, choose_native, send, text, user, wait
from check_tray import prepare, submission


def check():
    desk = Desktop()
    print(desk.home)
    descriptor = desk.home / "canvas-instance.json"

    def standalone():
        assert desk.launch("--no-open").wait(30) == 0
        return desk.prove()

    def shutdown():
        # Only ever operate on the freshly proved private test home.
        token = desk.prove()
        rows = []
        while True:
            page = endpoint(desk.port, f"runs?active=true&limit=100&offset={len(rows)}", token)
            assert page["paused"] or not page["active"]
            assert all(job["status"] == "queued" for job in page["runs"])
            rows.extend(job["id"] for job in page["runs"])
            if len(rows) == page["active"]:
                break
            assert page["runs"]
        endpoint(desk.port, "service/shutdown", token, {"confirm": True, "ids": rows})
        wait(lambda: not descriptor.exists())
        desk.instance = None
        return rows

    try:
        native = prepare(desk)
        key = standalone()

        def api(path, body=None):
            return endpoint(desk.port, path, key, body)

        api("queue", {"paused": True})
        body = submission(api, native)
        jobs = {api("runs", {**body, "request_id": str(uuid4())})["id"] for _ in range(103)}
        assert len(jobs) == 103 and api("monitor?counts=true")["queued"] == 103

        old = desk.launch("--monitor")
        hwnd = desk.window(old)
        assert desk.prove() == key
        send(wait(lambda: user.GetDlgItem(hwnd, 104)), 0xF5)
        wait(lambda: any(user.IsWindowVisible(h) and text(h) == "退出应用和服务 · LP Training Suite"
                         for h in desk.windows(old.pid)))
        # Replace the service *after* the warning is shown. The new service
        # has the exact same port, directory, job IDs and paused state.
        assert set(shutdown()) == jobs
        previous = key
        key = standalone()
        assert key != previous
        choose_native(desk, old, 1402)
        acknowledge_warning(desk, old)
        assert not api("monitor?counts=true")["closing"] and desk.prove() == key
        send(hwnd, 0x10)
        choose_native(desk, old, 1402)  # Detach the obsolete window.
        assert old.wait(12) == 0 and desk.prove() == key
        print("PASS same port, home and job IDs, replacement during confirmation never receives shutdown")

        current = desk.launch("--monitor")
        hwnd = desk.window(current)
        wait(lambda: user.GetDlgItem(hwnd, 104))
        assert desk.prove() == key
        send(hwnd, 0x104, 0x73, 0x203E0001)
        choose_native(desk, current, 1402)
        desk.exited(current)
        key = standalone()
        assert api("monitor?counts=true")["queued"] == len(jobs)
        assert set(shutdown()) == jobs
        print("PASS attached desktop stops the verified service, all 103 queued jobs survive restart")
    finally:
        try:
            if descriptor.exists():
                shutdown()
        finally:
            desk.close()


if __name__ == "__main__":
    check()
