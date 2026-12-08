from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import CreativePlan, GeneratedAsset


def create_generated_asset(
    db: Session,
    creative_plan: CreativePlan,
    asset_type: str,
    asset: dict,
    generation_job_id: int | None = None,
) -> GeneratedAsset:
    """把一次成功的生成结果保存为素材记录，按 url 去重后返回。"""
    existing = db.scalars(
        select(GeneratedAsset).where(GeneratedAsset.url == asset["url"])
    ).first()
    if existing is not None:
        # 素材 URL 是同步去重边界，避免同一生成结果在素材库里重复出现。
        return existing

    # 只把可审核、可归因的字段提升成列，其他服务商返回信息放入元数据保留但不参与业务判断。
    generated_asset = GeneratedAsset(
        product_id=creative_plan.product_id,
        creative_plan_id=creative_plan.id,
        generation_job_id=generation_job_id,
        asset_type=asset_type,
        title=creative_plan.title,
        url=asset["url"],
        model=_optional_str(asset.get("model")),
        size=_optional_str(asset.get("size")),
        duration=_optional_int(asset.get("duration")),
        status=_optional_str(asset.get("status")) or "待评估",
        asset_version=_optional_int(asset.get("asset_version")) or 1,
        usage_contexts=asset.get("usage_contexts") if isinstance(asset.get("usage_contexts"), list) else [],
        rating=_optional_int(asset.get("rating")),
        tags=asset.get("tags") if isinstance(asset.get("tags"), list) else [],
        note=_optional_str(asset.get("note")),
        asset_metadata={key: value for key, value in asset.items() if key not in _asset_columns()},
    )
    db.add(generated_asset)
    return generated_asset


def sync_generated_assets_from_creative_plans(db: Session, product_id: int) -> int:
    """扫描商品下的全部创意方案，把历史生成结果迁移为素材记录并返回新增数量。"""
    creative_plans = db.scalars(
        select(CreativePlan).where(CreativePlan.product_id == product_id)
    ).all()
    created = 0

    # 兼容早期把生成结果直接塞进 creative_plan.content 的数据，迁移到统一素材库后可审核和归因。
    for creative_plan in creative_plans:
        for asset in _assets_from_content(creative_plan.content, "generated_images"):
            before = _count_assets(db, asset["url"])
            create_generated_asset(db, creative_plan, "image", asset)
            created += 1 if before == 0 else 0
        for asset in _assets_from_content(creative_plan.content, "generated_videos"):
            before = _count_assets(db, asset["url"])
            create_generated_asset(db, creative_plan, "video", asset)
            created += 1 if before == 0 else 0

    return created


def _assets_from_content(content: dict | None, key: str) -> list[dict]:
    """从创意方案内容里取出指定键下的素材列表，只保留含 url 的字典项。"""
    value = (content or {}).get(key)
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict) and isinstance(item.get("url"), str)]


def _count_assets(db: Session, url: str) -> int:
    """统计指定 url 的素材是否已存在，返回 0 或 1。"""
    return 1 if db.scalars(select(GeneratedAsset.id).where(GeneratedAsset.url == url)).first() else 0


def _asset_columns() -> set[str]:
    """列出已被提升为模型列的素材字段名，元数据排除这些键。"""
    return {
        "duration",
        "asset_version",
        "model",
        "note",
        "rating",
        "size",
        "status",
        "tags",
        "url",
        "usage_contexts",
    }


def _optional_str(value: object) -> str | None:
    """把输入安全地转为非空字符串，无法转换时返回 None。"""
    return value if isinstance(value, str) and value else None


def _optional_int(value: object) -> int | None:
    """把输入安全地转为整数，支持纯数字字符串，无法转换时返回 None。"""
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None