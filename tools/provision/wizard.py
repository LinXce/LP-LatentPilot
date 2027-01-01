"""Local first-run UI. The normal editor and training service do not import Tk."""

import subprocess
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

from lp_service.paths import workspace
from lp_trainer import __version__
from lp_trainer.files import plain_path

from . import actions, language
from .install import install
from .language import Text, diagnostic, show
from .window import BLUE, FONT, GOOD, INK, MUTED, PAPER, SOFT, Window, button, caption, folder, line, panel

_SOURCES = {"offline": "使用随包离线依赖", "local": "从项目 .venv 复制固定依赖",
            "online": "联网下载训练依赖（优先镜像，支持续传）",
            "archive": "使用已有的 Windows 离线整合包 ZIP"}
_PARTS = {"transformer": "主模型", "text_encoder": "文本编码器", "vae": "VAE", "tokenizer": "分词器"}


class Wizard(Window):
    def toggle_language(self):
        super().toggle_language()
        if self.busy or not (self.project / "suite.json").is_file():
            return
        if self.pending.is_file() or getattr(self, "step", 0) == 3:
            try:
                language.remember(self.project)
            except (ValueError, OSError):
                self.warn("当前语言已切换，未能保存。请检查项目目录的写入权限。")

    def __init__(self, root, project):
        super().__init__(root)
        self.project = project
        self.source = tk.StringVar(root)
        self.official = tk.BooleanVar(root, False)
        self.location = tk.StringVar(root)
        self.directory = tk.StringVar(root)
        self.encoder = tk.StringVar(root)
        self.pending = plain_path(project / "local/setup-pending")
        self.env, self.choices, self.imported = {}, {}, []
        self.previous = None
        self.root.after_idle(self.check)

    def check(self, *, cuda=False, files=False):
        self.work("正在检查运行环境",
                  lambda notice: actions.audit(self.project, cuda=cuda, files=files, notify=notice),
                  self.environment, self.check if not self.env else self.environment)

    def environment(self, result=None):
        if result is not None:
            self.env = result
        data = self.env
        ready = data["state"] == "ready"
        self.show(0, "运行环境已就绪" if ready else "配置训练环境",
                  Text("引擎 {0}    ·    Windows x64    ·    安装位置在项目内，不更改系统 Python。", __version__))
        info = panel(self.body)
        cards = "、".join(f"{g['name']}  {g['memory_mib']/1024:.1f} GiB" for g in data["gpus"])
        line(info, cards or "没有识别到 NVIDIA 显卡，仍可离线编辑工作流。", bold=True)
        browser = "WebView2 " + data["webview"] if data["webview"] else Text("未检测到 WebView2，请检查运行时")
        line(info, Text("内存 {0} GiB    ·    项目盘可用 {1} GiB    ·    {2}",
                        f"{data['ram_mib']/1024:.1f}", data["space_gib"], browser),
             color=MUTED, size=13)
        if env := data.get("environment"):
            lock = env.get("lock") or {}
            count, changes = lock.get("count", 0), len(lock.get("differences", []))
            text = Text("固定依赖已匹配 {0} / {1}", count-changes, count) if count else Text("未找到版本清单")
            line(info, Text("Python {0}    ·    运行引擎 {1}    ·    {2}",
                            env["python"], env["engine_version"], text), color=MUTED)
            if data.get("files"):
                line(info, Text("已核验 {0} 个运行环境文件。", f"{data['files']['checked']:,}"), color=GOOD)
            if gpu := env.get("cuda"):
                line(info, "CUDA 可用" if gpu.get("available") else "CUDA 不可用，请检查显卡与驱动。", color=BLUE)
            if env.get("errors"):
                for error in env["errors"][:3]:
                    line(info, diagnostic(error), color=INK, size=13)
        if data["storage"] == "missing":
            line(self.body, "无法找到原工作区。请接回存储设备，或重新选择含原标识的目录。")
            self.next("重新定位", self.storage)
        elif data["busy"]:
            line(self.body, "检测到服务正在运行。请先正常关闭训练器，再安装或修复。")
            self.next("重新检测", self.check)
        else:
            line(self.body, "修复或重建独立环境" if ready else "选择安装来源", bold=True)
            sources = data["sources"]
            default = next((v for v in sources if v != "online"), "")
            if self.source.get() not in [*sources, "archive"]:
                self.source.set(default)
            official = tk.Checkbutton(self.body, variable=self.official, bg=PAPER, activebackground=SOFT,
                                      selectcolor=PAPER, fg=INK, font=(FONT, -13), cursor="hand2")
            caption(official, "仅使用官方源")

            def selected():
                official.configure(state="normal" if self.source.get() == "online" else "disabled")

            for key in [*sources, "archive"]:
                option = tk.Radiobutton(self.body, value=key, variable=self.source, command=selected,
                                        bg=PAPER, activebackground=SOFT, selectcolor=PAPER, fg=INK,
                                        font=(FONT, -14), cursor="hand2")
                caption(option, _SOURCES[key]).pack(anchor="w", pady=2)
                if key == "online":
                    official.pack(anchor="w", padx=22)
                    selected()
                    if usage := data.get("download"):
                        line(self.body, Text("{0} 项依赖共 {1} GiB，预计还需下载 {2} MiB。安装时重新校验缓存。",
                                             usage["count"], f"{usage['bytes']/2**30:.2f}",
                                             f"{usage['remaining']/2**20:,.1f}"), color=MUTED, size=13)
            if "online" not in sources:
                line(self.body, "下载清单或缓存异常，可使用离线包，或检查安装目录后重试。", color=MUTED, size=13)
            line(self.body, "安装依赖不会下载底模。修复保留原环境备份、模型、工作流和训练记录。", color=MUTED, size=13)
            if ready:
                self.next("继续", self.storage)
                button(self.bar, "重新安装", self.replace).pack(side="right")
            else:
                self.next("安装并继续", self.replace)
            if data.get("environment"):
                if "cuda" in data["environment"]:
                    self.back("常规检查", self.check)
                else:
                    self.back("检测 CUDA", lambda: self.check(cuda=True))
                if (data["environment"].get("lock") or {}).get("managed"):
                    self.back("校验文件", lambda: self.check(files=True))
        self.back("导出诊断", self.export)

    def export(self):
        target = filedialog.asksaveasfilename(
            parent=self.root, title=show("导出诊断 · 请使用新文件名"), defaultextension=".json",
            initialfile=time.strftime("LP-diagnostics-%Y%m%d-%H%M%S.json"), filetypes=[("JSON", "*.json")])
        if not target:
            return
        try:
            actions.export_report(Path(target), self.env)
        except FileExistsError:
            self.warn("诊断报告不会覆盖已有文件，请更换文件名。")
        except (ValueError, OSError) as exc:
            self.warn(exc)
        else:
            self.warn("")
            messagebox.showinfo(show("本机诊断"), show("已保存环境摘要，未包含用户名、路径、提示词或日志。"), parent=self.root)

    def replace(self):
        source = self.source.get()
        archive = None
        if not source:
            self.warn("请选择安装来源。联网安装需要手动勾选。")
            return
        mirrors = not self.official.get()
        if source == "online" and not messagebox.askokcancel(
                show("确认联网"), show("优先从阿里云、南大和清华镜像下载，失败时回退到 PyTorch 和 PyPI 官方源。"
                                  if mirrors else "仅从 PyTorch 和 PyPI 官方源下载。")
                + "\n" + show("安装前核对固定版本及 SHA-256，不下载底模。继续吗？"),
                parent=self.root, default="cancel"):
            return
        if source == "archive":
            name = filedialog.askopenfilename(parent=self.root, title=show("选择可信的 Windows 离线整合包"),
                                              filetypes=[(show("Windows 离线整合包"), "*.zip")])
            if not name:
                return
            archive = Path(name)
        if self.env["state"] == "ready" and not messagebox.askokcancel(
                show("确认重新安装"), show("将创建新的独立环境。已安装的独立环境改名备份，原开发环境保留。继续吗？"),
                parent=self.root, default="cancel"):
            return

        def apply(notice):
            if self.env["state"] == "missing":
                self.pending.parent.mkdir(exist_ok=True)
                self.pending.touch(exist_ok=True)
            if (self.project / "suite.json").is_file():
                language.remember(self.project)
            result = install(self.project, source, notice, archive=archive, use_mirrors=mirrors)
            return result["previous"], actions.inspect(self.project)

        def done(result):
            self.previous, self.env = result
            if self.env["state"] != "ready":
                self.environment()
                return
            self.storage()

        self.work("正在准备训练依赖", apply, done, self.environment, pause_downloads=source == "online")

    def storage(self):
        project = self.project
        try:
            home = workspace(project)
        except (ValueError, OSError):
            self.env["storage"] = "missing"
        lost = self.env["storage"] == "missing"
        used = self.env["storage"] == "custom" or any(
            (project / d).exists() for d in ("user", "workflows", "output", "cache"))
        self.show(1, "定位原存储目录" if lost else "存储位置", "工作流、设置、训练输出和缓存保存在本机。")
        if not lost:
            line(panel(self.body), str(home if self.env["storage"] == "custom" else project), color=BLUE, bold=True)
        if lost or not used:
            folder(self.body, "选择原工作区目录" if lost else "可选 · 自定义存储目录", self.location)
            if not lost:
                line(self.body, "留空使用项目目录，方便整套移动。自定义位置需要项目外的空目录。", color=MUTED)

            def select():
                directory = self.location.get()
                if not directory and not lost:
                    self.scan_page()
                    return

                def save(_):
                    actions.storage(project, directory)
                    return actions.inspect(project)

                def after(data):
                    self.env = data
                    self.environment() if lost else self.scan_page()

                self.work("正在确认工作区", save, after, self.storage)

            self.next("确认位置" if lost else "继续", select)
        else:
            line(self.body, "已保留当前工作区。修复时不会自动搬迁或合并已有记录。", color=MUTED)
            self.next("继续", self.scan_page)
        self.back("上一步", self.environment)

    def scan_page(self, result=None):
        self.show(2, "接入本地底模", "扫描文件和权重头。选中后登记模型路径，完整文件内容由训练预检核验。")
        self.choices = {}
        scanned = (self.directory.get(), self.encoder.get())

        def clear():
            if result and (self.directory.get(), self.encoder.get()) != scanned:
                for tick, _ in self.choices.values():
                    tick.set(False)
                self.warn("目录已变化，请重新扫描后再勾选。")

        folder(self.body, "ComfyUI 整合包、根目录或模型目录", self.directory, clear)
        folder(self.body, "可选 · Krea 2 的 Qwen3-VL-4B-Instruct 目录", self.encoder, clear)
        line(self.body, "可直接选择整合包最外层。需要读取外部路径配置、扫描多个目录或下载分件时，"
                        "请在安装后打开「模型管理」。", size=13, color=MUTED)

        def scan():
            paths = (self.directory.get(), self.encoder.get())
            if not paths[0]:
                self.warn("请先选择模型目录，或直接跳过。")
                return
            self.work("正在扫描本机文件", lambda _: actions.models(self.project, *paths),
                      self.scan_page, self.scan_page)

        if result:
            box = panel(self.body)
            for item in result["models"]:
                ready = bool(item.get("proof"))
                tick = tk.BooleanVar(self.root, False)
                if ready:
                    self.choices[item["id"]] = (tick, item["proof"])
                    detail = Text("已找到 {0} 个文件", item["files"])
                    if item.get("shared_weights"):
                        detail = Text("{0} · 与其他版本共用权重，请按实际版本选择", detail)
                elif item.get("error"):
                    detail = diagnostic(item["error"][:100])
                else:
                    items = [Text(_PARTS[k]) if k in _PARTS else k for k in item.get("parts", [])]
                    parts = items[0] if items else Text("模型组件")
                    for other in items[1:]:
                        parts = Text("{0}、{1}", parts, other)
                    detail = Text("缺少{0}（{1} 个文件）", parts, item["missing"])
                item_box = tk.Checkbutton(box, variable=tick,
                                          state="normal" if ready else "disabled", font=(FONT, -14), bg=SOFT,
                                          fg=GOOD, disabledforeground=MUTED, selectcolor=PAPER, activebackground=SOFT,
                                          justify="left", anchor="w", wraplength=654)
                caption(item_box, Text("{0}    ·    {1}", item["name"], detail)).pack(fill="x", pady=1)
            if self.choices:
                def confirm():
                    chosen = {k: digest for k, (tick, digest) in self.choices.items() if tick.get()}
                    if not chosen or scanned != (self.directory.get(), self.encoder.get()):
                        self.warn("请核对扫描目录并勾选要添加的底模。")
                        return
                    self.work("正在登记所选本地组件", lambda _: actions.models(self.project, *scanned, chosen),
                              self.finish, self.scan_page)

                self.next("添加所选底模", confirm)
                button(self.bar, "重新扫描", scan).pack(side="right")
            else:
                self.next("重新扫描", scan)
        else:
            self.next("扫描本地文件", scan)
        self.back("上一步", self.storage)
        self.back("跳过", self.finish)

    def finish(self, result=None):
        if result:
            self.imported = result["items"]
        try:
            home = workspace(self.project)
        except (ValueError, OSError):
            self.storage()
            return
        self.show(3, "可以开始训练了", "进入画布后新建工作流，按底模和训练用途选择模板，绑定数据集并预检。")
        info = panel(self.body)
        line(info, "LP-Trainer " + self.env.get("environment", {}).get("engine_version", __version__), bold=True)
        line(info, Text("存储位置    {0}", home if self.env["storage"] == "custom" else self.project))
        if self.previous:
            line(info, Text("原运行环境已备份到 local/{0}", self.previous), color=MUTED)
        for item in self.imported:
            line(info, Text("{0}    已添加" if item["created"] else "{0}    已登记，保留原记录", item["name"]), color=GOOD)
        if not self.imported:
            line(info, "可在「模型管理」中添加本地模型。", color=MUTED)
        self.back("关闭", self.close)
        if not self.env["canvas"]:
            self.warn("缺少画布构建文件。源码环境请执行 npm --prefix LP-Canvas run build。")
        elif not (self.project / "LP-LatentPilot.exe").is_file():
            self.warn("尚未构建 Windows 启动器，请使用源码启动方式。")
        else:
            try:
                if (self.project / "suite.json").is_file():
                    language.remember(self.project)
                self.pending.unlink(missing_ok=True)
            except (OSError, ValueError):
                self.warn("无法写入完成标记，请核对项目目录的写入权限。")
                self.back("重试", self.finish)
                return
            self.next("打开训练画布", self.launch)

    def launch(self):
        try:
            subprocess.Popen([self.project / "LP-LatentPilot.exe"], cwd=self.project,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            self.warn(exc)
        else:
            self.close()


def run(project):
    root = tk.Tk()
    Wizard(root, project)
    root.mainloop()
    return 0
