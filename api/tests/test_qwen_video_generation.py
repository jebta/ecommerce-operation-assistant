import json
from types import SimpleNamespace

import httpx
import pytest

from app.core.config import Settings
from app.models import CreativePlanType
from app.services import video_generation as service


def video_settings(**overrides):
    values = {
        "DATABASE_URL": "sqlite://",
        "QWEN_VIDEO_PROVIDER": "dashscope",
        "QWEN_VIDEO_BASE_URL": "https://dashscope.aliyuncs.com/api/v1",
        "QWEN_VIDEO_API_KEY": "test-key",
        "QWEN_VIDEO_MODEL": "wan3.0-video",
        "QWEN_VIDEO_SIZE": "1280x720",
        "QWEN_VIDEO_DURATION": 5,
        "QWEN_VIDEO_WORKSPACE_ID": "workspace-test",
        "QWEN_VIDEO_POLL_MAX_ATTEMPTS": 3,
        "QWEN_VIDEO_POLL_INTERVAL_SECONDS": 1,
    }
    return Settings(_env_file=None, **(values | overrides))


def mock_http(monkeypatch, handler):
    client_class = httpx.Client
    monkeypatch.setattr(
        service.httpx, "Client",
        lambda **kwargs: client_class(transport=httpx.MockTransport(handler), **kwargs),
    )


@pytest.mark.parametrize("base_url", [
    "https://dashscope.aliyuncs.com",
    "https://dashscope.aliyuncs.com/api/v1/",
    "https://dashscope.aliyuncs.com/api/v1/services/aigc/video-generation/video-synthesis",
])
def test_generate_qwen_video_asset(monkeypatch, tmp_path, base_url):
    statuses = iter(["PENDING", "RUNNING", "SUCCEEDED"])
    sleeps = []

    def handler(request):
        if request.method == "POST":
            assert request.url.path == "/api/v1/services/aigc/video-generation/video-synthesis"
            assert request.headers["Authorization"] == "Bearer test-key"
            assert request.headers["X-DashScope-Async"] == "enable"
            assert request.headers["X-DashScope-WorkSpace"] == "workspace-test"
            payload = json.loads(request.content)
            assert payload["model"] == "wan3.0-video"
            assert payload["input"] == {"prompt": "product yuan"}
            assert payload["parameters"]["resolution"] == "720P"
            assert payload["parameters"]["ratio"] == "16:9"
            assert "size" not in payload["parameters"]
            assert payload["parameters"]["duration"] == 5
            return httpx.Response(200, json={"output": {"task_id": "task-123"}})
        if request.url.host == "dashscope.aliyuncs.com":
            assert request.url.path == "/api/v1/tasks/task-123"
            assert request.headers["Authorization"] == "Bearer test-key"
            assert "X-DashScope-Async" not in request.headers
            return httpx.Response(200, json={"output": {
                "task_status": next(statuses), "video_url": "https://videos.example/result.mp4",
            }})
        assert str(request.url) == "https://videos.example/result.mp4"
        assert "Authorization" not in request.headers
        return httpx.Response(200, content=b"video-content")

    mock_http(monkeypatch, handler)
    monkeypatch.setattr(service.time, "sleep", sleeps.append)
    monkeypatch.setattr(service, "GENERATED_VIDEOS_DIR", tmp_path)
    plan = SimpleNamespace(
        id=42, type=CreativePlanType.VIDEO_SCRIPT,
        content={"video_prompt": "product ¥\x00", "subtitle_lines": ["product"]},
    )
    result = service.generate_video_asset(plan, settings=video_settings(QWEN_VIDEO_BASE_URL=base_url))
    assert result["provider"] == "dashscope"
    assert result["task_id"] == "task-123"
    assert result["workflow"]["subtitle_lines"] == ["product"]
    assert sleeps == [1, 1]
    assert (tmp_path / result["url"].rsplit("/", 1)[1]).read_bytes() == b"video-content"


@pytest.mark.parametrize("status", ["FAILED", "CANCELED", "UNKNOWN"])
def test_failed_task(monkeypatch, status):
    mock_http(monkeypatch, lambda request: httpx.Response(200, json={
        "output": {"task_status": status, "message": "task failed"},
    }))
    with pytest.raises(service.VideoGenerationError, match=status):
        service.poll_qwen_video_task("task-123", video_settings())


def test_poll_timeout(monkeypatch):
    mock_http(monkeypatch, lambda request: httpx.Response(200, json={
        "output": {"task_status": "RUNNING"},
    }))
    sleeps = []
    monkeypatch.setattr(service.time, "sleep", sleeps.append)
    with pytest.raises(service.VideoGenerationError, match="timed out.*task-123"):
        service.poll_qwen_video_task("task-123", video_settings())
    assert sleeps == [1, 1]


@pytest.mark.parametrize(("status", "body", "message"), [
    (401, {"code": "InvalidApiKey"}, "InvalidApiKey"),
    (200, {"code": "InvalidParameter"}, "InvalidParameter"),
    (200, {"output": {}}, "did not contain task_id"),
    (200, [], "not a JSON object"),
])
def test_submission_errors(monkeypatch, status, body, message):
    mock_http(monkeypatch, lambda request: httpx.Response(status, json=body))
    with pytest.raises(service.VideoGenerationError, match=message):
        service.create_qwen_video_task("product", video_settings())


def test_success_without_video_url(monkeypatch):
    mock_http(monkeypatch, lambda request: httpx.Response(200, json={
        "output": {"task_status": "SUCCEEDED"},
    }))
    with pytest.raises(service.VideoGenerationError, match="did not contain a video URL"):
        service.poll_qwen_video_task("task-123", video_settings())


def test_reference_images_submitted(monkeypatch):
    urls = ["https://example.com/a.png", "https://example.com/b.png"]

    def handler(request):
        payload = json.loads(request.content)
        assert payload["input"]["media"] == [
            {"type": "reference_image", "url": url} for url in urls
        ]
        return httpx.Response(200, json={"output": {"task_id": "reference-task"}})

    mock_http(monkeypatch, handler)
    assert service.create_qwen_video_task(
        "product", video_settings(), workflow={"reference_images": urls},
    ) == "reference-task"


def test_too_many_reference_images():
    with pytest.raises(service.VideoGenerationError, match="10"):
        service.create_qwen_video_task(
            "product", video_settings(), workflow={"reference_images": ["https://example.com/a.png"] * 11},
        )


@pytest.mark.parametrize("duration", [2, 15, 30, -1])
def test_supported_duration(monkeypatch, duration):
    def handler(request):
        assert json.loads(request.content)["parameters"]["duration"] == duration
        return httpx.Response(200, json={"output": {"task_id": "task-123"}})

    mock_http(monkeypatch, handler)
    assert service.create_qwen_video_task(
        "product", video_settings(QWEN_VIDEO_DURATION=duration),
    ) == "task-123"


@pytest.mark.parametrize(("size", "expected"), [
    ("1280*720", ("720P", "16:9")),
    ("720X1280", ("720P", "9:16")),
    ("1920*1080", ("1080P", "16:9")),
    ("1080*1920", ("1080P", "9:16")),
    ("960*960", ("720P", "1:1")),
    ("1440*1440", ("1080P", "1:1")),
    ("1088*832", ("720P", "4:3")),
    ("832*1088", ("720P", "3:4")),
    ("832*480", ("480P", "16:9")),
    ("480*832", ("480P", "9:16")),
    ("624*624", ("480P", "1:1")),
    ("1632*1248", ("1080P", "4:3")),
    ("1248*1632", ("1080P", "3:4")),
    ("720P", ("720P", "adaptive")),
    ("480P", ("480P", "adaptive")),
    ("1080p", ("1080P", "adaptive")),
])
def test_video_dimensions(size, expected):
    assert service._qwen_video_dimensions(size) == expected


@pytest.mark.parametrize("size", ["invalid", "0*720", "1024*768"])
def test_invalid_video_dimensions(size):
    with pytest.raises(service.VideoGenerationError, match="尺寸"):
        service._qwen_video_dimensions(size)


@pytest.mark.parametrize("duration", [-2, 0, 1, 31])
def test_invalid_duration(duration):
    with pytest.raises(service.VideoGenerationError, match="2 到 30"):
        service.create_qwen_video_task("product", video_settings(QWEN_VIDEO_DURATION=duration))


def test_invalid_model():
    with pytest.raises(service.VideoGenerationNotConfiguredError, match="wan3.0-video"):
        service.create_qwen_video_task("product", video_settings(QWEN_VIDEO_MODEL="qwen-plus"))


def test_network_error(monkeypatch):
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    mock_http(monkeypatch, handler)
    with pytest.raises(service.VideoGenerationError, match="ReadTimeout"):
        service.create_qwen_video_task("product", video_settings())


def test_jimeng_dispatch(monkeypatch):
    monkeypatch.setattr(service, "create_jimeng_video_task", lambda *args, **kwargs: "jimeng-task")
    monkeypatch.setattr(service, "poll_jimeng_video_task", lambda *args: {
        "data": {"video_url": "https://example.com/jimeng.mp4"},
    })
    monkeypatch.setattr(service, "_download_generated_video", lambda *args: "/uploads/video.mp4")
    plan = SimpleNamespace(id=1, type=CreativePlanType.VIDEO_SCRIPT, content={"video_prompt": "test"})
    result = service.generate_video_asset(plan, settings=video_settings(
        QWEN_VIDEO_PROVIDER=None, VIDEO_PROVIDER="jimeng", VIDEO_MODEL="jimeng_t2v_v30", VIDEO_API_KEY="jimeng-key",
    ))
    assert result["task_id"] == "jimeng-task"
    assert result["source_url"] == "https://example.com/jimeng.mp4"
