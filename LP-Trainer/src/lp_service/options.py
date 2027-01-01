"""Keep service libraries optional even when using the CLI's help system."""

import os
import socket

from lp_trainer.files import UserError, exclusive_lock, plain_path

from .instance import advertise
from .paths import check_ready


def serve(args):
    check_ready()
    try:
        import uvicorn

        from .api import create_app
        from .picker import available
        from .resources import ROLES
    except ImportError as exc:
        raise UserError("启动服务前请安装 lp-trainer[service] 的依赖") from exc
    if not 1 <= args.port <= 65535:
        raise UserError("本机端口无效")
    if args.dev_port is not None and not 1 <= args.dev_port <= 65535:
        raise UserError("开发代理端口无效")
    home = plain_path(args.home)
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    grants = [(role, path.absolute()) for role in ROLES for path in getattr(args, role)]
    with exclusive_lock(home / "service.lock"), socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        # Bind before entering the ASGI lifespan: a port conflict must never
        # activate the queue or open an unrelated application's browser tab.
        if os.name != "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", args.port))
        except OSError as exc:
            raise UserError(f"本机端口 {args.port} 不可用，请更换 --port") from exc
        app = create_app(
            home,
            args.port,
            canvas=args.canvas,
            grants=grants,
            picker=not args.no_picker and available(),
            dev_port=args.dev_port,
        )
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=args.port,
            proxy_headers=False,
            access_log=False,
            log_config=None,
            ws="none",
            timeout_graceful_shutdown=4,
        )
        server = uvicorn.Server(config)
        app.state.request_shutdown = lambda: setattr(server, "should_exit", True)
        if args.open:
            import threading
            import time
            import webbrowser

            def open_when_ready():
                for _ in range(400):
                    if server.started:
                        webbrowser.open(f"http://127.0.0.1:{args.port}/")
                        return
                    if server.should_exit:
                        return
                    time.sleep(0.05)

            threading.Thread(target=open_when_ready, daemon=True).start()
        with advertise(app, home, args.port, args.canvas):
            server.run(sockets=[sock])
    return 0
