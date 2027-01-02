"""On-demand native directory picker. Never launched from an imported graph."""

import json
import os
import shutil
import subprocess
import sys

from .resources import LABELS


def available():
    if sys.platform == "win32":
        return True
    if sys.platform != "linux" or not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        return False
    if shutil.which("zenity"):
        return True
    if not os.getenv("DISPLAY"):
        return False
    try:
        import _tkinter  # noqa: F401
    except ImportError:
        return False
    return True


def _linux_picker(program, role):
    if role == "confirm_models":
        paths = json.load(sys.stdin)
        prompt = "允许读取以下来自 ComfyUI 路径配置的目录及其子目录吗？\n\n" + "\n\n".join(paths)
        result = subprocess.run([program, "--text-info", "--title=LP-LatentPilot · 确认外部模型目录",
                                 "--ok-label=允许读取", "--cancel-label=取消", "--width=690", "--height=370"],
                                input=prompt, capture_output=True, encoding="utf8")
        print("yes" if result.returncode == 0 else "no")
        return
    many = role == "models_many"
    title = "选择本地模型目录" if many else _title(role)
    args = [program, "--file-selection", "--directory", f"--title=LP-LatentPilot · {title}"]
    if many:
        args.extend(["--multiple", "--separator=\x1f"])
    result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf8")
    if result.returncode not in (0, 1):
        raise OSError("无法打开 Zenity 目录选择器")
    value = result.stdout.removesuffix("\n") if result.returncode == 0 else ""
    if many:
        print(json.dumps(value.split("\x1f") if value else []))
    else:
        print(value)


def _confirm(window):
    import tkinter as tk
    from tkinter import ttk

    paths = json.load(sys.stdin)
    window.title("LP-LatentPilot · 确认外部模型目录")
    window.geometry("690x370")
    window.minsize(440, 270)
    window.deiconify()
    ttk.Label(window, text="允许读取以下来自 ComfyUI 路径配置的目录及其子目录吗？").pack(
        anchor="w", padx=16, pady=12)
    area = tk.Text(window, wrap="char", height=8, padx=8, pady=6, font=("Microsoft YaHei UI", 10))
    area.insert("end", "\n\n".join(paths))
    area.config(state="disabled")
    area.pack(fill="both", expand=True, padx=16)
    approved = False

    def accept():
        nonlocal approved
        approved = True
        window.quit()

    window.protocol("WM_DELETE_WINDOW", window.quit)
    window.bind("<Escape>", lambda _: window.quit())
    ttk.Button(window, text="允许读取", command=accept).pack(side="right", padx=16, pady=12)
    ttk.Button(window, text="取消", command=window.quit).pack(side="right")
    window.mainloop()
    print("yes" if approved else "no")


def _title(role):
    return "选择工作流存储目录" if role == "workflows" else f"授权{LABELS[role]}目录"


def main():
    role = sys.argv[1]
    if sys.platform == "linux" and (program := shutil.which("zenity")):
        return _linux_picker(program, role)

    if sys.platform == "win32" and len(sys.argv) == 3 and role != "confirm_models":
        from .winfolders import choose, foreground_owner

        # A hidden Tk root can float above the app without receiving keyboard
        # focus. Own the native dialog with the editor that initiated the pick.
        owner = foreground_owner(sys.argv[2])
        if owner:
            try:
                if role == "models_many":
                    print(json.dumps(choose(owner)))
                else:
                    paths = choose(owner, multiple=False, title=f"LP Canvas · {_title(role)}")
                    print(paths[0] if paths else "")
                return
            except OSError:
                pass  # Keep the original Tk fallback if the native dialog is unavailable.

    import tkinter as tk
    from tkinter.filedialog import askdirectory

    window = tk.Tk()
    window.withdraw()
    try:
        window.attributes("-topmost", True)
        if role == "confirm_models":
            return _confirm(window)
        if role == "models_many":
            if sys.platform == "win32":
                from .winfolders import choose

                try:
                    print(json.dumps(choose(window.winfo_id())))
                    return
                except OSError:
                    pass  # The Tk single-folder fallback still supports repeated addition.
            path = askdirectory(parent=window, title="选择本地模型目录", mustexist=True)
            print(json.dumps([path] if path else []))
            return
        print(askdirectory(parent=window, title=f"LP Canvas · {_title(role)}", mustexist=True))
    finally:
        window.destroy()


if __name__ == "__main__":
    main()
