import pytest
from types import SimpleNamespace

from app.core.config import Settings
from app.models import CreativePlanType, ModelProviderSetting, ModelTarget
from app.services import image_generation, model_settings, video_generation


def settings_for(provider="qwen"):
    return Settings(
        _env_file=None,
        DATABASE_URL="sqlite://",
        IMAGE_PROVIDER="jimeng",
        VIDEO_PROVIDER="jimeng",
        QWEN_IMAGE_PROVIDER="qwen" if provider == "qwen" else None,
        QWEN_VIDEO_PROVIDER="dashscope" if provider == "qwen" else None,
        IMAGE_API_KEY="jimeng-image-key",
        VIDEO_API_KEY="jimeng-video-key",
        QWEN_IMAGE_BASE_URL="https://qwen-image.example/api/v1",
        QWEN_IMAGE_API_KEY="qwen-image-key",
        QWEN_IMAGE_MODEL="qwen-image-3.0",
        QWEN_IMAGE_SIZE="2048*2048",
        QWEN_VIDEO_BASE_URL="https://qwen-video.example/api/v1",
        QWEN_VIDEO_API_KEY="qwen-video-key",
        QWEN_VIDEO_MODEL="wan3.0-video",
        QWEN_VIDEO_DURATION=12,
        QWEN_VIDEO_POLL_MAX_ATTEMPTS=90,
    )


def test_qwen_prefixed_runtime_settings(monkeypatch):
    monkeypatch.setattr(model_settings, "_read_rows", lambda *args: {})
    settings = settings_for()
    runtime = model_settings.get_runtime_settings(settings)
    assert runtime.image_api_key == runtime.qwen_image_api_key == "qwen-image-key"
    assert runtime.video_api_key == runtime.qwen_video_api_key == "qwen-video-key"
    assert runtime.qwen_image_size == "2048*2048"
    assert runtime.qwen_video_duration == 12
    assert runtime.qwen_video_poll_max_attempts == 90
    assert image_generation.is_image_generation_configured(runtime)
    assert video_generation.is_video_generation_configured(runtime)
    public = model_settings.read_model_settings(settings=settings)
    assert public["image"]["model"] == "qwen-image-3.0"
    assert public["video"]["model"] == "wan3.0-video"
    assert public["image"]["base_url"] == settings.qwen_image_base_url
    assert "api_key" not in public["image"]


def test_jimeng_settings_remain_separate(monkeypatch):
    monkeypatch.setattr(model_settings, "_read_rows", lambda *args: {})
    runtime = model_settings.get_runtime_settings(settings_for("jimeng"))
    assert runtime.image_api_key == "jimeng-image-key"
    assert runtime.video_api_key == "jimeng-video-key"
    assert runtime.image_model == "jimeng_t2i_v30"
    assert runtime.video_model == "jimeng_t2v_v30"
    assert runtime.qwen_image_api_key == "qwen-image-key"
    assert runtime.qwen_video_api_key == "qwen-video-key"


def test_runtime_uses_supplied_database_session(monkeypatch):
    session = object()

    def read_rows(db):
        assert db is session
        return {ModelTarget.VIDEO: ModelProviderSetting(
            target=ModelTarget.VIDEO, provider="jimeng", model="jimeng_t2v_v30",
            api_key="database-jimeng-key",
        )}

    monkeypatch.setattr(model_settings, "_rows_from_session", read_rows)
    runtime = model_settings.get_runtime_settings(settings_for(), db=session)
    assert model_settings.get_generation_provider(runtime, "video") == "jimeng"
    assert runtime.video_model == "jimeng_t2v_v30"
    assert runtime.video_api_key == "database-jimeng-key"


def test_database_overrides_reach_qwen_adapters(monkeypatch):
    rows = {
        ModelTarget.IMAGE: ModelProviderSetting(
            target=ModelTarget.IMAGE, provider="qwen", model="custom-image",
            api_key="database-image-key",
        ),
        ModelTarget.VIDEO: ModelProviderSetting(
            target=ModelTarget.VIDEO, provider="dashscope", duration=20,
            api_key="database-video-key",
        ),
    }
    monkeypatch.setattr(model_settings, "_read_rows", lambda *args: rows)
    runtime = model_settings.get_runtime_settings(settings_for("jimeng"))
    assert runtime.image_provider == "qwen"
    assert runtime.video_provider == "dashscope"
    assert runtime.qwen_image_model == "custom-image"
    assert runtime.qwen_image_api_key == "database-image-key"
    assert runtime.qwen_video_api_key == "database-video-key"
    assert runtime.qwen_video_duration == 20
    assert runtime.qwen_image_base_url == "https://qwen-image.example/api/v1"


def test_database_can_select_jimeng_without_using_qwen_credentials(monkeypatch):
    rows = {ModelTarget.VIDEO: ModelProviderSetting(target=ModelTarget.VIDEO, provider="jimeng")}
    monkeypatch.setattr(model_settings, "_read_rows", lambda *args: rows)
    runtime = model_settings.get_runtime_settings(settings_for())
    assert runtime.video_provider == "jimeng"
    assert runtime.video_api_key == "jimeng-video-key"
    assert runtime.video_model == "jimeng_t2v_v30"
    assert model_settings.get_generation_provider(runtime, "video") == "jimeng"


@pytest.mark.parametrize("target", ["image", "video"])
def test_qwen_configuration_does_not_use_jimeng_key(target):
    settings = settings_for().model_copy(update={f"qwen_{target}_api_key": None})
    check = (
        image_generation.is_image_generation_configured
        if target == "image" else video_generation.is_video_generation_configured
    )
    assert not check(settings)


def test_prefixed_providers_from_env_file(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "DATABASE_URL=sqlite://\n"
        "IMAGE_PROVIDER=jimeng\nVIDEO_PROVIDER=jimeng\n"
        "IMAGE_API_KEY=jimeng-image\nVIDEO_API_KEY=jimeng-video\n"
        "QWEN_IMAGE_PROVIDER=qwen\nQWEN_VIDEO_PROVIDER=dashscope\n"
        "QWEN_IMAGE_API_KEY=qwen-image\nQWEN_VIDEO_API_KEY=qwen-video\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=env_path)
    assert settings.image_provider == settings.video_provider == "jimeng"
    assert settings.qwen_image_provider == "qwen"
    assert settings.qwen_video_provider == "dashscope"
    assert settings.image_api_key == "jimeng-image"
    assert settings.qwen_image_api_key == "qwen-image"
    assert settings.video_api_key == "jimeng-video"
    assert settings.qwen_video_api_key == "qwen-video"
    assert model_settings.get_generation_provider(settings, "image") == "qwen"
    assert model_settings.get_generation_provider(settings, "video") == "dashscope"
    assert image_generation.is_image_generation_configured(settings)
    assert video_generation.is_video_generation_configured(settings)


@pytest.mark.parametrize("use_runtime", [False, True])
def test_prefixed_provider_dispatch(monkeypatch, use_runtime):
    monkeypatch.setattr(model_settings, "_read_rows", lambda *args: {})
    settings = settings_for()
    if use_runtime:
        settings = model_settings.get_runtime_settings(settings)

    def image_request(prompt, selected):
        assert selected.qwen_image_api_key == "qwen-image-key"
        assert selected.qwen_image_model == "qwen-image-3.0"
        return {"output": {"choices": [{"message": {"content": [
            {"image": "https://example.com/qwen.png"},
        ]}}]}}

    def video_request(prompt, selected, workflow):
        assert selected.qwen_video_api_key == "qwen-video-key"
        assert selected.qwen_video_model == "wan3.0-video"
        return "qwen-task"

    monkeypatch.setattr(image_generation, "_generate_qwen_image", image_request)
    monkeypatch.setattr(image_generation, "_download_generated_image", lambda *args: "/image.png")
    monkeypatch.setattr(video_generation, "create_qwen_video_task", video_request)
    monkeypatch.setattr(video_generation, "poll_qwen_video_task", lambda *args: {
        "output": {"video_url": "https://example.com/qwen.mp4"},
    })
    monkeypatch.setattr(video_generation, "_download_generated_video", lambda *args: "/video.mp4")
    image = image_generation.generate_main_image_asset(SimpleNamespace(
        id=1, type=CreativePlanType.MAIN_IMAGE, content={"image_prompt": "product"},
    ), settings=settings)
    video = video_generation.generate_video_asset(SimpleNamespace(
        id=2, type=CreativePlanType.VIDEO_SCRIPT, content={"video_prompt": "product"},
    ), settings=settings)
    assert image["provider"] == "qwen"
    assert video["provider"] == "dashscope"
    assert image["model"] == "qwen-image-3.0"
    assert video["model"] == "wan3.0-video"
