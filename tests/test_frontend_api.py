import json

import httpx
import pytest

from frontend import api_client
from frontend.api_client import APIError


@pytest.fixture
def mock_http(monkeypatch):

    original_client = httpx.Client

    def install(handler):

        configurations = []

        def client_factory(**kwargs):

            configurations.append(kwargs.copy())

            return original_client(
                **kwargs,
                transport=httpx.MockTransport(handler)
            )

        monkeypatch.setattr(
            api_client.httpx,
            "Client",
            client_factory
        )

        return configurations

    return install


# 测试所有前端请求接口
@pytest.mark.parametrize(
    "function,args,method,path,params,body,timeout",
    [
        (
            "get_health",
            (),
            "GET",
            "/health",
            {},
            None,
            30.0
        ),
        (
            "get_battery_status",
            ("B0018",),
            "GET",
            "/api/batteries/B0018/status",
            {},
            None,
            30.0
        ),
        (
            "get_battery_history",
            ("B0018", 50),
            "GET",
            "/api/batteries/B0018/history",
            {"limit": "50"},
            None,
            30.0
        ),
        (
            "get_soh_estimate",
            ("B0018",),
            "GET",
            "/api/batteries/B0018/soh",
            {},
            None,
            30.0
        ),
        (
            "get_battery_anomalies",
            ("B0018", 3),
            "GET",
            "/api/batteries/B0018/anomalies",
            {"limit": "3"},
            None,
            30.0
        ),
        (
            "create_session",
            (),
            "POST",
            "/api/agent/sessions",
            {},
            None,
            30.0
        ),
        (
            "send_chat_message",
            ("test-session", "查询电池 SOH"),
            "POST",
            "/api/agent/sessions/test-session/chat",
            {},
            {"question": "查询电池 SOH"},
            180.0
        )
    ]
)
def test_api_requests(
    mock_http,
    function,
    args,
    method,
    path,
    params,
    body,
    timeout
):

    requests = []

    def handler(request):

        requests.append(request)

        status = 201 if function == "create_session" else 200

        return httpx.Response(
            status,
            json={"success": True}
        )

    configurations = mock_http(handler)

    result = getattr(api_client, function)(*args)

    assert result == {"success": True}
    assert len(requests) == 1

    request = requests[0]

    assert request.method == method
    assert request.url.host == "127.0.0.1"
    assert request.url.port == 8000
    assert request.url.path == path
    assert dict(request.url.params) == params

    if body is None:

        assert request.content == b""

    else:

        assert json.loads(request.content) == body

    assert configurations[0]["trust_env"] is False
    assert configurations[0]["timeout"] == timeout


# HTTP 业务错误
@pytest.mark.parametrize(
    "status,detail",
    [
        (404, "未找到指定电池"),
        (422, "请求参数校验失败"),
        (500, "服务器内部处理失败")
    ]
)
def test_http_errors(mock_http, status, detail):

    mock_http(
        lambda request: httpx.Response(
            status,
            json={"detail": detail}
        )
    )

    with pytest.raises(APIError) as exc:

        api_client.get_health()

    assert str(status) in str(exc.value)
    assert detail in str(exc.value)


def test_connection_error(mock_http):

    def handler(request):

        raise httpx.ConnectError(
            "Connection refused",
            request=request
        )

    mock_http(handler)

    with pytest.raises(
        APIError,
        match="无法连接后端服务"
    ):

        api_client.get_health()


def test_request_timeout(mock_http):

    def handler(request):

        raise httpx.ReadTimeout(
            "Timeout",
            request=request
        )

    mock_http(handler)

    with pytest.raises(
        APIError,
        match="请求超时"
    ):

        api_client.get_health()


def test_invalid_json(mock_http):

    mock_http(
        lambda request: httpx.Response(
            200,
            content=b"not-json"
        )
    )

    with pytest.raises(
        APIError,
        match="无效的数据"
    ):

        api_client.get_health()


@pytest.mark.parametrize(
    "payload",
    [
        [],
        "invalid",
        123,
        None
    ]
)
def test_invalid_response_format(
    mock_http,
    payload
):

    mock_http(
        lambda request: httpx.Response(
            200,
            json=payload
        )
    )

    with pytest.raises(APIError):

        api_client.get_health()


def test_unknown_error_format(mock_http):

    mock_http(
        lambda request: httpx.Response(
            500,
            json={"detail": ["error"]}
        )
    )

    with pytest.raises(
        APIError,
        match="后端接口请求失败"
    ):

        api_client.get_health()

