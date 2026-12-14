"""读取 Markdown 文件开头的 YAML，返回后文件指针位于正文开头。"""

from typing import BinaryIO

import yaml  # type: ignore[import-untyped]


def read_frontmatter(file: BinaryIO, *, required: bool = False) -> dict:
    limit = 64 * 1024
    first = file.readline(limit + 1).removeprefix(b"\xef\xbb\xbf")
    if first.strip() != b"---":
        if required:
            raise ValueError("缺少 YAML 文件头")
        file.seek(0)
        return {}
    header = bytearray()
    while True:
        line = file.readline(limit - len(header) + 1)
        if not line or len(header) + len(line) > limit:
            raise ValueError("YAML 文件头未结束或超过 64 KiB")
        if line.rstrip() == b"---":
            break
        header.extend(line)
    try:
        data = yaml.safe_load(header.decode("utf-8"))
    except (yaml.YAMLError, RecursionError) as error:
        raise ValueError("无法解析 YAML 文件头") from error
    if data is None and not required:
        return {}
    if not isinstance(data, dict):
        raise ValueError("YAML 文件头必须是键值映射")
    return data
