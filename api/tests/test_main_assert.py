from app.db.session import SessionLocal
from app.models import CreativePlan, ModelProviderSetting, ModelTarget

from sqlalchemy import select

from app.services.image_generation import generate_main_image_asset
from app.services.model_settings import get_generation_provider, get_runtime_settings
from app.services.video_generation import generate_video_asset


def _database_runtime_settings(db, target: ModelTarget):
    """显式要求数据库中的模型配置完整，避免集成测试意外使用环境变量。"""
    row = db.scalar(select(ModelProviderSetting).where(ModelProviderSetting.target == target))
    assert row is not None, f"数据库缺少 {target.value} 模型配置"
    for field in ("provider", "base_url", "api_key", "model"):
        assert getattr(row, field), f"数据库 {target.value} 配置缺少 {field}"

    settings = get_runtime_settings(db=db)
    provider = get_generation_provider(settings, target.value)
    assert provider == row.provider
    uses_qwen_settings = provider == ("dashscope" if target == ModelTarget.VIDEO else "qwen")
    prefix = f"qwen_{target.value}" if uses_qwen_settings else target.value
    for field in ("base_url", "api_key", "model"):
        assert getattr(settings, f"{prefix}_{field}") == getattr(row, field), (
            f"运行时 {target.value}.{field} 与数据库不一致"
        )
    print(f"{target.value}: provider={provider}, model={row.model}")
    return settings


def test_main_image_assert():
    with SessionLocal() as db:
        settings = _database_runtime_settings(db, ModelTarget.IMAGE)
        creative_plan = db.scalars(select(CreativePlan).where(CreativePlan.id == 4)).first()
        assert creative_plan is not None, "数据库不存在创意方案 id=4"

        result = generate_main_image_asset(creative_plan, settings=settings)
        assert result
        assert result["provider"] == settings.image_provider
        assert result["model"] == settings.image_model

def test_main_video_assert():
    with SessionLocal() as db:
        settings = _database_runtime_settings(db, ModelTarget.VIDEO)
        creative_plan = db.scalar(select(CreativePlan).where(CreativePlan.id == 6))
        assert creative_plan is not None, "数据库不存在创意方案 id=6"

        result = generate_video_asset(creative_plan, settings=settings)
        assert result is not None
        assert result["provider"] == settings.video_provider
        assert result["model"] == settings.video_model
