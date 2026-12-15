
import logging

from fastapi import FastAPI, Request

from fastapi.exceptions import RequestValidationError

from fastapi.responses import JSONResponse

from starlette.exceptions import HTTPException


logger = logging.getLogger(__name__)


# ========================================
# HTTP 业务异常
# ========================================

async def http_exception_handler(
    request: Request,
    exc: HTTPException
):

    detail = exc.detail

    if exc.status_code >= 500:

        detail = "服务器内部处理失败，请稍后重试。"

    elif detail == "Not Found":

        detail = "请求的资源不存在。"

    elif detail == "Method Not Allowed":

        detail = "不支持当前请求方法。"

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": detail
        },
        headers=exc.headers
    )


# ========================================
# 请求参数校验异常
# ========================================

async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):

    errors = []

    for error in exc.errors():

        errors.append({
            "field": ".".join(
                str(item)
                for item in error["loc"]
            ),
            "type": error["type"]
        })

    return JSONResponse(
        status_code=422,
        content={
            "detail": "请求参数校验失败，请检查输入内容。",
            "errors": errors
        }
    )


# ========================================
# 未捕获的服务端异常
# ========================================

async def internal_exception_handler(
    request: Request,
    exc: Exception
):

    request_id = getattr(
        request.state,
        "request_id",
        None
    )

    logger.error(
        "Unhandled exception | request_id=%s | type=%s",
        request_id,
        type(exc).__name__
    )

    headers = {}

    if request_id:
        headers["X-Request-ID"] = request_id

    return JSONResponse(
        status_code=500,
        content={
            "detail": "服务器内部处理失败，请稍后重试。"
        },
        headers=headers
    )


# ========================================
# 注册全局异常处理器
# ========================================


def register_exception_handlers(app: FastAPI):

    app.add_exception_handler(
        HTTPException,
        http_exception_handler
    )

    app.add_exception_handler(
        RequestValidationError,
        validation_exception_handler
    )

    app.add_exception_handler(
        Exception,
        internal_exception_handler
    )

