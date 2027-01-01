"""UTF-8 JSON, one response per invocation. No web server or launcher required."""

import json
import sys

from lp_trainer.runtime import offline


def _pairs(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("不支持重复 JSON 键")
    return result


def _read(source):
    if source is None:
        return {}
    limit = 2**21
    if source == "-":
        raw = sys.stdin.buffer.read(limit + 1)
    else:
        with open(source, "rb") as stream:
            raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("请求不能超过 2 MiB")
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_pairs)


def run(args):
    offline()
    try:
        if args.action == "mcp":
            if args.input or args.digest:
                raise ValueError("mcp 只接受 --home 和 --allow-write")
            from functools import partial

            from .gateway import call
            from .stdio import create_server

            create_server(partial(call, args.home), write=args.allow_write).run(transport="stdio")
            return 0
        if args.allow_write or (args.digest is not None and args.action != "apply"):
            raise ValueError("--allow-write 只用于 mcp，--digest 只用于 apply")
        from .contract import REQUESTS
        from .gateway import call

        data = REQUESTS[args.action].model_validate(_read(args.input))
        result = call(args.home, args.action, data, digest=args.digest)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as exc:
        if isinstance(exc, ImportError):
            message = "缺少依赖。CLI 使用引擎 service 环境，MCP 请安装 requirements-mcp.txt。"
        elif hasattr(exc, "errors") and type(exc).__name__ == "ValidationError":
            message = str(exc.errors(include_input=False, include_url=False)[:5])
        else:
            message = str(exc)
        error = getattr(exc, "info", {"code": "input", "message": message[:1024]})
        print(
            json.dumps({"error": error}, ensure_ascii=False),
            file=sys.stderr if args.action == "mcp" else sys.stdout,
        )
        return 2
