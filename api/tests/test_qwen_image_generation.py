import json
from types import SimpleNamespace

import httpx
import pytest

from app.core.config import Settings
from app.models import CreativePlanType
from app.services import image_generation as service


def qwen_settings(base_url="https://dashscope.aliyuncs.com/api/v1"):
    return Settings(
        _env_file=None,
        DATABASE_URL="sqlite://",
        QWEN_IMAGE_PROVIDER="qwen",
        QWEN_IMAGE_BASE_URL=base_url,
        QWEN_IMAGE_API_KEY="test-key",
        QWEN_IMAGE_MODEL="qwen-image-2.0-pro",
        QWEN_IMAGE_SIZE="1024x1024",
        QWEN_IMAGE_WORKSPACE_ID="test-workspace",
    )


def mock_http(monkeypatch, handler):
    client_class = httpx.Client
    monkeypatch.setattr(
        service.httpx, "Client",
        lambda **kwargs: client_class(transport=httpx.MockTransport(handler), **kwargs),
    )


@pytest.mark.parametrize("base_url", [
    "https://dashscope.aliyuncs.com",
    "https://dashscope.aliyuncs.com/api/v1/",
    "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
])
def test_generate_qwen_asset(monkeypatch, tmp_path, base_url):
    def handler(request):
        if request.method == "POST":
            assert str(request.url) == (
                "https://dashscope.aliyuncs.com/api/v1/services/aigc/"
                "multimodal-generation/generation"
            )
            assert request.headers["Authorization"] == "Bearer test-key"
            assert request.headers["X-DashScope-WorkSpace"] == "test-workspace"
            payload = json.loads(request.content)
            assert payload["model"] == "qwen-image-2.0-pro"
            assert payload["input"]["messages"][0]["content"] == [{"text": "product yuan"}]
            assert payload["parameters"]["size"] == "1024*1024"
            return httpx.Response(200, json={
                "request_id": "request-123",
                "output": {"choices": [{"message": {"content": [
                    {"image": "https://images.example/result.png"},
                ]}}]},
            })
        assert str(request.url) == "https://images.example/result.png"
        return httpx.Response(200, content=b"image-content")

    mock_http(monkeypatch, handler)
    monkeypatch.setattr(service, "GENERATED_IMAGES_DIR", tmp_path)
    plan = SimpleNamespace(
        id=42, type=CreativePlanType.MAIN_IMAGE, content={"image_prompt": "product ¥\x00"},
    )
    result = service.generate_main_image_asset(plan, settings=qwen_settings(base_url))
    assert result["provider"] == "qwen"
    assert result["task_id"] == "request-123"
    assert result["url"].startswith("/uploads/generated/main-image-plan-42-")
    assert (tmp_path / result["url"].rsplit("/", 1)[1]).read_bytes() == b"image-content"


@pytest.mark.parametrize(("status", "body", "message"), [
    (401, {"code": "InvalidApiKey"}, "InvalidApiKey"),
    (200, {"code": "InvalidParameter", "message": "invalid size"}, "InvalidParameter"),
    (200, {"output": {"choices": []}}, "did not contain an image URL"),
    (200, [], "not a JSON object"),
])
def test_qwen_errors(monkeypatch, status, body, message):
    mock_http(monkeypatch, lambda request: httpx.Response(status, json=body))
    with pytest.raises(service.ImageGenerationError, match=message):
        data = service._generate_qwen_image("product", qwen_settings())
        service._extract_qwen_image_url(data)


def test_qwen_network_error(monkeypatch):
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    mock_http(monkeypatch, handler)
    with pytest.raises(service.ImageGenerationError, match="ReadTimeout"):
        service._generate_qwen_image("product", qwen_settings())
