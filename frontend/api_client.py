import os

import httpx


BASE_URL = os.getenv(
    "DIAGNOSTIC_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

PUBLIC_API_URL = os.getenv(
    "DIAGNOSTIC_PUBLIC_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


class APIError(Exception):
    """后端接口调用异常。"""


def request_json(
    method,
    path,
    *,
    params=None,
    json=None,
    timeout=30.0
):

    try:

        with httpx.Client(
            base_url=BASE_URL,
            timeout=timeout,
            trust_env=False
        ) as client:

            response = client.request(
                method,
                path,
                params=params,
                json=json
            )

    except httpx.TimeoutException as exc:
        raise APIError("后端接口请求超时。") from exc

    except httpx.RequestError as exc:
        raise APIError(
            "无法连接后端服务，请检查 FastAPI 是否启动。"
        ) from exc

    try:
        data = response.json()

    except ValueError as exc:
        raise APIError("后端返回了无效的数据。") from exc

    if not response.is_success:

        detail = (
            data.get("detail")
            if isinstance(data, dict)
            else None
        )

        message = (
            detail
            if isinstance(detail, str)
            else "后端接口请求失败。"
        )

        raise APIError(
            f"HTTP {response.status_code}: {message}"
        )

    if not isinstance(data, dict):
        raise APIError("后端响应格式不正确。")

    return data


def get_health():

    return request_json(
        "GET",
        "/health"
    )


def get_battery_status(battery_id):

    return request_json(
        "GET",
        f"/api/batteries/{battery_id}/status"
    )


def get_battery_history(battery_id, limit=100):

    return request_json(
        "GET",
        f"/api/batteries/{battery_id}/history",
        params={"limit": limit}
    )


def get_soh_estimate(battery_id):

    return request_json(
        "GET",
        f"/api/batteries/{battery_id}/soh"
    )


def get_battery_anomalies(battery_id, limit=10):

    return request_json(
        "GET",
        f"/api/batteries/{battery_id}/anomalies",
        params={"limit": limit}
    )


def create_session():

    return request_json(
        "POST",
        "/api/agent/sessions"
    )


def send_chat_message(session_id, question):

    return request_json(
        "POST",
        f"/api/agent/sessions/{session_id}/chat",
        json={"question": question},
        timeout=180.0
    )
