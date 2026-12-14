import base64
from dataclasses import dataclass
from html import escape
from io import BytesIO
from pathlib import Path
from struct import unpack_from

from PIL import Image


def detect_image_mime_type(data: bytes) -> str | None:
    """根据文件头识别图片类型，不校验整张图片能否解码。"""
    if data.startswith(b"\xff\xd8\xff"):
        # JPEG-LS 与 JPEG 共享前三个字节。
        return None if data.startswith(b"\xff\xd8\xff\xf7") else "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"):
        return None if _has_animation_control(data) else "image/png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM") and _has_bmp_header(data):
        return "image/bmp"
    return None


def _has_animation_control(data: bytes) -> bool:
    # 跳过 8 字节 PNG 签名。每个块由长度、类型、正文、校验码组成。
    offset = 8
    while offset + 8 <= len(data):
        length, kind = unpack_from(">I4s", data, offset)
        if kind == b"acTL":
            return True
        if kind == b"IDAT":
            break
        offset += 12 + length
    return False


def _has_bmp_header(data: bytes) -> bool:
    if len(data) < 26:
        return False
    file_size = int.from_bytes(data[2:6], "little")
    pixel_offset, header_size = unpack_from("<II", data, 10)
    if pixel_offset < 14 + header_size:
        return False
    if file_size and pixel_offset >= file_size:
        return False

    # 旧版和新版 BMP 的宽高字段长度不同，色彩平面数与位深的位置也不同。
    if header_size == 12:
        planes, bits = unpack_from("<HH", data, 22)
    elif 40 <= header_size <= 124 and len(data) >= 30:
        planes, bits = unpack_from("<HH", data, 26)
    else:
        return False
    return planes == 1 and bits in (1, 4, 8, 16, 24, 32)


def _bmp_to_png(data: bytes) -> bytes:
    """只在内存中转换，保留原图尺寸。"""
    try:
        with Image.open(BytesIO(data), formats=("BMP",)) as image, BytesIO() as output:
            image.save(output, format="PNG")
            return output.getvalue()
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError(f"BMP 转 PNG 失败，{error}") from error


def build_image_block(
    data: bytes,
    mime_type: str,
) -> dict[str, str]:
    if mime_type == "image/bmp":
        data = _bmp_to_png(data)
        mime_type = "image/png"

    return {
        "type": "image",
        "mime_type": mime_type,
        "data": base64.b64encode(data).decode("ascii"),
    }


@dataclass(frozen=True)
class FileContext:
    text: str
    names: list[str]


def process_file_arguments(
    file_args: list[str],
    *,
    cwd: str | Path,
) -> tuple[str, list[dict[str, str]]]:
    """按参数顺序收集文件标签和图片块，图片的正文不写入标签。"""
    parts = []
    images = []
    for name in file_args:
        path = (Path(cwd) / Path(name).expanduser()).resolve()
        if not path.is_file():
            raise ValueError(f"附件不存在或不是普通文件 {path}")

        data = path.read_bytes()
        if not data:
            continue

        filename = escape(path.as_posix())
        mime_type = detect_image_mime_type(data)
        if mime_type is not None:
            try:
                image = build_image_block(data, mime_type)
            except ValueError as error:
                raise ValueError(f"无法处理图片附件 {path}，{error}") from error
            images.append(image)
            hint = ""
            if image["mime_type"] != mime_type:
                hint = f'[Image converted from {mime_type} to {image["mime_type"]}.]'
            parts.append(f'<file name="{filename}">{hint}</file>\n')
            continue

        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError(f"附件不是有效的 UTF-8 文本 {path}") from error

        if content:
            parts.append(f'<file name="{filename}">\n{content}\n</file>\n')

    return "".join(parts), images


def build_initial_prompt(prompt: str, file_args: list[str], *, cwd: str | Path) -> str:
    """按参数顺序把文本附件放在用户问题之前。"""
    file_text, images = process_file_arguments(file_args, cwd=cwd)
    if images:
        raise ValueError("build_initial_prompt 仅返回文本，请使用 process_file_arguments 读取图片附件")
    return file_text + prompt
