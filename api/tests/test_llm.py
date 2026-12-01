# 测试模型调用
from app.services.llm import create_json_chat_completion
from app.services.model_settings import get_runtime_settings


def test_text_model() -> dict:
    settings = get_runtime_settings()
    result, _raw = create_json_chat_completion(
        [
            {'role': 'system', 'content': '你是一个接口连通性测试助手，只返回 JSON。'},
            {'role': 'user', 'content': '返回 {"ok": true, "message": "ready"}'},
        ],
        max_tokens=80,
        temperature=0,
        settings=settings,
    )
    print(result)
    assert result