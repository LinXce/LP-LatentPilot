"""Entry points deliberately avoid importing the optional MCP and service dependencies."""

from pathlib import Path

from ..paths import default_home

VERSION = "0.1.0"
ACTIONS = ("about", "schema", "catalog", "roots", "browse", "list", "get", "check", "plan", "apply", "mcp")


def add_parser(sub):
    cmd = sub.add_parser("agent", help="本机 Agent 工作流和资源编辑器，支持 JSON 命令与 MCP")
    cmd.add_argument("action", choices=ACTIONS, nargs="?", default="about")
    cmd.add_argument("--home", type=Path, default=default_home(), help="已初始化的服务数据目录")
    cmd.add_argument("--input", help="UTF-8 JSON 文件，使用 - 从 stdin 读取")
    cmd.add_argument("--digest", help="apply 必须提供同一份输入的 plan 摘要")
    cmd.add_argument("--allow-write", action="store_true", help="仅供 mcp，开放应用已预览变更的工具")
