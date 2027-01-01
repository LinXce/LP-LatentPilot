"""Small, independent Tk shell. The worker never calls Tcl, including for progress events."""

import queue
import re
import threading
import tkinter as tk
from tkinter import filedialog, ttk

from . import language
from .language import Text, diagnostic, show
from .online import DownloadProgress

INK, MUTED, LINE = "#132443", "#495d7e", "#c9d7ed"
BLUE, SOFT, PAPER = "#1646c7", "#edf3ff", "#ffffff"
GOOD, ALERT = "#006b50", "#a2381e"
FONT = "Microsoft YaHei UI"


class _Paused(Exception):
    pass


def caption(widget, source):
    # Only labels are rebound. Entries, paths, radio values and callbacks
    # remain in place when the user changes language, even after a scan.
    widget.lp_caption = source
    widget.configure(text=show(source))
    return widget


def label(parent, text, *, color=INK, size=14, bold=False, wrap=690):
    return caption(tk.Label(parent, bg=parent["bg"], fg=color, justify="left", anchor="w",
                            font=(FONT, -size, "bold" if bold else "normal"), wraplength=wrap), text)


def button(parent, text, action, *, primary=False):
    normal, hover = (BLUE, "#10359b") if primary else (SOFT, "#dfe9ff")
    item = tk.Button(parent, bg=normal, fg=PAPER if primary else BLUE, cursor="hand2",
                     command=action, relief="flat", padx=12, pady=8, bd=0, highlightthickness=1,
                     font=(FONT, -14, "bold" if primary else "normal"),
                     activeforeground=PAPER if primary else BLUE, activebackground=hover)
    item.bind("<Enter>", lambda _: item.configure(bg=hover))
    item.bind("<Leave>", lambda _: item.configure(bg=normal))
    item.bind("<Return>", lambda _: item.invoke())
    return caption(item, text)


def panel(parent):
    row = tk.Frame(parent, bg=SOFT, padx=15, pady=10, highlightbackground=LINE, highlightthickness=1)
    row.pack(fill="x", pady=(8, 10))
    return row


def line(parent, text, **kwargs):
    item = label(parent, text, **kwargs)
    item.pack(fill="x", pady=2)
    return item


def folder(parent, title, variable, clear=None):
    row = tk.Frame(parent, bg=PAPER)
    row.pack(fill="x", pady=(8, 0))
    label(row, title, size=13, bold=True).pack(anchor="w")

    def choose():
        name = filedialog.askdirectory(parent=parent, title=show(title), mustexist=True)
        if name:
            variable.set(name)
            if clear:
                clear()

    button(row, "选择目录", choose).pack(side="right", pady=3)
    edit = tk.Entry(row, textvariable=variable, font=(FONT, -14), border=0, bg="#f6f9ff",
                    fg=INK, highlightcolor=BLUE, highlightbackground=LINE, highlightthickness=1)
    edit.pack(side="left", fill="x", expand=True, ipady=7, pady=3, padx=(0, 8))
    if clear:
        edit.bind("<KeyRelease>", lambda _: clear())
        edit.bind("<<Paste>>", lambda _: clear())


class Window:
    def __init__(self, root, *, steps=("环境", "存储", "底模", "完成")):
        self.root = root
        self.busy = False
        root.title(show("LP-LatentPilot · 安装与修复"))
        root.configure(bg=PAPER)
        width = min(816, root.winfo_screenwidth() - 28)
        height = min(652, root.winfo_screenheight() - 88)
        root.geometry(f"{width}x{height}+{(root.winfo_screenwidth()-width)//2}"
                      f"+{max(0,(root.winfo_screenheight()-height)//2-22)}")
        root.minsize(min(764, width), min(492, height))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self._callback_error
        top = tk.Frame(root, bg="#102858", padx=24, pady=14)
        top.pack(fill="x")
        label(top, "LP-LatentPilot", color=PAPER, size=20, bold=True).pack(side="left")
        self.language_button = button(top, "English", self.toggle_language)
        self.language_button.configure(padx=10, pady=5)
        self.language_button.pack(side="right", padx=(18, 0))
        self.steps = []
        for index, title in reversed(list(enumerate(steps))):
            item = label(top, Text("{0}   {1}", f"{index + 1:02}", Text(title)), size=13, bold=True)
            item.pack(side="right", padx=(16, 0))
            self.steps.insert(0, item)
        self.bar = tk.Frame(root, bg=PAPER, padx=30, pady=15)
        self.bar.pack(side="bottom", fill="x")
        tk.Frame(root, bg=LINE, height=1).pack(side="bottom", fill="x")
        self.status = label(root, "", color=ALERT, size=13)
        self.status.pack(side="bottom", fill="x", padx=30, pady=(0, 4))
        self.canvas = tk.Canvas(root, bg=PAPER, bd=0, highlightthickness=0)
        self.scroll = ttk.Scrollbar(root, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self._scrollbar)
        self.body = tk.Frame(self.canvas, bg=PAPER, padx=30, pady=19)
        self.sheet = self.canvas.create_window(0, 0, anchor="nw", window=self.body)
        self.body.bind("<Configure>", lambda _: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda ev: self.canvas.itemconfigure(self.sheet, width=ev.width))
        self.canvas.pack(side="left", fill="both", expand=True)
        root.bind_all("<MouseWheel>", self._roll)
        root.bind("<Escape>", self.close)

    def toggle_language(self):
        if self.busy:
            return
        language.select("en" if language.current == "zh-CN" else "zh-CN")
        self.root.title(show("LP-LatentPilot · 安装与修复"))
        pending = [self.root]
        while pending:
            widget = pending.pop()
            pending.extend(widget.winfo_children())
            if hasattr(widget, "lp_caption"):
                widget.configure(text=show(widget.lp_caption))

    def _callback_error(self, kind, exc, traceback):
        if self.busy:
            self.warn(Text("正在执行安装操作，请等待完成。{0}", diagnostic(exc)))
            return
        self.show(getattr(self, "step", 0), "安装界面遇到问题", "请核对存储设备和目录权限后重新打开向导。")
        line(panel(self.body), diagnostic(str(exc)[:400]), color=ALERT)
        self.back("关闭", self.close)

    def _scrollbar(self, lo, hi):
        if float(lo) <= 0 and float(hi) >= 1:
            self.scroll.pack_forget()
        elif not self.scroll.winfo_manager():
            self.scroll.pack(side="right", fill="y", before=self.canvas)
        self.scroll.set(lo, hi)

    def _roll(self, ev):
        if self.body.winfo_height() > self.canvas.winfo_height():
            self.canvas.yview_scroll(-1 if ev.delta > 0 else 1, "units")

    def close(self, *_):
        if self.busy:
            self.warn("请等待当前操作完成，安装中的文件不能直接关闭。")
        else:
            self.root.destroy()

    def show(self, step, title, note):
        self.step = step
        self.warn("")
        for i, indicator in enumerate(self.steps):
            indicator.configure(fg=PAPER if i == step else "#a2b3d5")
        for box in (self.bar, self.body):
            for item in box.winfo_children():
                item.destroy()
        self.canvas.yview_moveto(0)
        line(self.body, title, size=23, bold=True)
        line(self.body, note, color=MUTED)

    def warn(self, message):
        caption(self.status, message if isinstance(message, Text) else diagnostic(str(message)[:320]))

    def next(self, text, action):
        button(self.bar, text, action, primary=True).pack(side="right", padx=(8, 0))

    def back(self, text, action):
        button(self.bar, text, action).pack(side="left", padx=(0, 8))

    def work(self, message, fn, done, retry, *, pause_downloads=False):
        if self.busy:
            return
        self.busy = True
        self.language_button.configure(state="disabled")
        self.show(getattr(self, "step", 0), message, "请稍候，处理完成后会自动继续。")
        progress = ttk.Progressbar(self.body, mode="indeterminate", maximum=100)
        progress.pack(fill="x", pady=(26, 12))
        progress.start(18)
        detail = line(self.body, "", color=BLUE)
        events = queue.Queue()
        paused = threading.Event()
        offer = None

        def pause():
            paused.set()
            offer.configure(state="disabled")
            caption(offer, "正在暂停…")
            self.warn("正在保存下载进度。当前分段结束后可以关闭窗口。")

        def notice(text):
            if paused.is_set():
                raise _Paused
            events.put(("progress", text))

        def worker():
            try:
                result = fn(notice)
            except _Paused:
                events.put(("paused", None))
            except Exception as exc:
                events.put(("error", diagnostic(exc) or "操作未完成，请检查安装包或本地目录。"))
            else:
                events.put(("done", result))

        determinate = False

        def receive():
            nonlocal determinate, offer
            while True:
                try:
                    kind, value = events.get_nowait()
                except queue.Empty:
                    self.root.after(65, receive)
                    return
                if kind == "progress":
                    caption(detail, value if isinstance(value, Text) else diagnostic(value))
                    if pause_downloads and isinstance(value, DownloadProgress):
                        if offer is None:
                            offer = button(self.bar, "暂停下载", pause)
                            offer.pack(side="right")
                    elif offer is not None:
                        offer.destroy()
                        offer = None
                    if found := re.search(r"(\d+)%$", value):
                        progress.stop()
                        progress.configure(mode="determinate", value=int(found[1]))
                        determinate = True
                    elif determinate:
                        progress.configure(mode="indeterminate", value=0)
                        progress.start(18)
                        determinate = False
                    continue
                progress.stop()
                self.busy = False
                self.language_button.configure(state="normal")
                if kind == "done":
                    done(value)
                elif kind == "paused":
                    self.show(self.step, "已暂停下载", "已保留下载进度。也可以关闭窗口，稍后双击训练器继续安装。")
                    self.back("关闭", self.close)
                    self.next("继续下载", lambda: self.work(message, fn, done, retry, pause_downloads=True))
                else:
                    self.show(self.step, "尚未完成", "核对下方原因后可以返回重试。")
                    line(panel(self.body), value if isinstance(value, Text) else value[:500], color=ALERT)
                    self.back("关闭", self.close)
                    self.next("返回", retry)
                return

        threading.Thread(target=worker, name="lp-setup").start()
        self.root.after(30, receive)
