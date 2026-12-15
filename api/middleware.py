
import logging

from time import perf_counter
from uuid import uuid4

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Scope, Receive, Send, Message


logger = logging.getLogger("api.requests")


# ========================================
# 请求日志中间件
# ========================================

class RequestLoggingMiddleware:

    def __init__(self, app: ASGIApp):

        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send
    ):

        # 仅处理 HTTP 请求
        if scope["type"] != "http":

            await self.app(scope, receive, send)

            return

        # 生成请求追踪编号
        request_id = uuid4().hex

        scope.setdefault("state", {})[
            "request_id"
        ] = request_id

        started_at = perf_counter()

        status_code = 500

        failed = False

        # 拦截响应头
        async def send_wrapper(message: Message):

            nonlocal status_code

            if message["type"] == "http.response.start":

                status_code = message["status"]

                headers = MutableHeaders(
                    scope=message
                )

                headers["X-Request-ID"] = request_id

            await send(message)

        try:

            await self.app(
                scope,
                receive,
                send_wrapper
            )

        except Exception:

            failed = True

            raise

        finally:

            elapsed = perf_counter() - started_at

            # 记录路由模板，而不是具体会话编号
            route = scope.get("route")

            route_path = getattr(
                route,
                "path",
                "<unmatched>"
            )

            logger.info(
                "request_id=%s | method=%s | "
                "route=%s | status=%d | "
                "elapsed=%.4fs | failed=%s",
                request_id,
                scope["method"],
                route_path,
                status_code,
                elapsed,
                failed
            )

