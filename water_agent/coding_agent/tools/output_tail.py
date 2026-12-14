class OutputTail:
    def __init__(
        self,
        *,
        max_lines: int = 2000,
        max_bytes: int = 50 * 1024,
    ):
        for name, value in (
            ("max_lines", max_lines),
            ("max_bytes", max_bytes),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(
                    f"{name} must be a positive integer"
                )

        self.max_lines = max_lines
        self.max_bytes = max_bytes
        self._buffer = bytearray()

    def append(self, chunk: bytes) -> None:
        # 额外保留一个字节，用于判断行边界
        capacity = self.max_bytes + 1

        # 追加新数据
        self._buffer.extend(chunk[-capacity:])

        # 删除超过容量的旧数据
        del self._buffer[:-capacity]

    def snapshot(self) -> tuple[str, bool]:
        # 1. 判断是否发生字节截断
        truncated = len(self._buffer) > self.max_bytes

        data = bytes(self._buffer[-self.max_bytes:])

        # 2. 处理被截断的第一行
        if truncated and self._buffer[:1] != b"\n":
            _, _, rest = data.partition(b"\n")

            if rest.strip():
                data = rest
            else:
                # 超长单行，跳过不完整的 UTF-8 字符
                while data and (data[0] & 0xC0) == 0x80:
                    data = data[1:]

        # 3. 统一换行符
        data = data.replace(
            b"\r\n", b"\n"
        ).removesuffix(b"\n")

        # 4. 从末尾限制行数
        lines = data.rsplit(b"\n", self.max_lines)

        if len(lines) > self.max_lines:
            lines = lines[-self.max_lines:]
            truncated = True

        # 5. 解码并返回结果
        text = b"\n".join(lines).decode(
            "utf-8",
            errors="replace",
        )

        return text.rstrip("\n"), truncated
