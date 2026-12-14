import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    temp = Path(file.name)
    try:
        with file:
            json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_json_object(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError:
        return {}
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path} 格式错误: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"{path} 的顶层必须是 JSON 对象")

    return data
