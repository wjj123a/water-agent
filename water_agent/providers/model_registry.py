def normalize_model_input(modalities: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """文本是当前对话的基础输入，图片是可选能力。"""
    if (
        not isinstance(modalities, (list, tuple))
        or "text" not in modalities
        or any(item not in ("text", "image") for item in modalities)
    ):
        raise ValueError('模型输入能力必须是 ["text"] 或 ["text", "image"]')
    return ("text", "image") if "image" in modalities else ("text",)


def require_image_input(model_name: str, modalities: tuple[str, ...]) -> None:
    if "image" not in modalities:
        raise ValueError(f"模型 {model_name} 未声明支持图片输入")


class ModelRegistry:
    def __init__(self):
        self.model_registry = {}

    def register(self, provider: str, model_name: str, adapter, *, input=("text",)) -> None:
        self.model_registry[(provider, model_name)] = {
            "adapter": adapter,
            "input": normalize_model_input(input),
        }

    def supports_images(self, provider: str, model_name: str) -> bool:
        return "image" in self.model_registry[(provider, model_name)]["input"]

    def contains(self, provider: str, model_name: str) -> bool:
        return (provider, model_name) in self.model_registry

    def get_model(self, provider: str, model_name: str, *, require_images: bool = False):
        entry = self.model_registry[(provider, model_name)]
        if require_images:
            require_image_input(model_name, entry["input"])
        return entry["adapter"]
