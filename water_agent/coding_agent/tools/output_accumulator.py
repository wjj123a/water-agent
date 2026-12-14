import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from water_agent.coding_agent.tools.output_tail import OutputTail


@dataclass(frozen=True)
class OutputResult:
    text: str
    truncated: bool
    log_path: Path | None = None
    error: str | None = None


class OutputAccumulator:
    def __init__(
        self,
        *,
        max_lines: int = 2000,
        max_bytes: int = 50 * 1024,
        log_dir: str | Path | None = None,
    ):
        self._tail = OutputTail(
            max_lines=max_lines,
            max_bytes=max_bytes,
        )

        self._log_dir = log_dir
        self._pending = bytearray()
        self._newlines = 0
        self._file: IO[bytes] | None = None
        self._error: str | None = None
        self._result: OutputResult | None = None

    def append(self, chunk: bytes) -> None:
        if self._result is not None:
            raise RuntimeError("Output already finished")

        # 1. 更新末尾缓冲区
        self._tail.append(chunk)

        if not chunk or self._error is not None:
            return

        try:
            # 2. 尚未创建日志文件
            if self._file is None:
                self._newlines += chunk.count(b"\n")

                lines = self._newlines + int(
                    not chunk.endswith(b"\n")
                )

                size = len(self._pending) + len(chunk)

                # 3. 没有超过限制，继续保存在内存中
                if (
                    lines <= self._tail.max_lines
                    and size <= self._tail.max_bytes
                ):
                    self._pending.extend(chunk)
                    return

                # 4. 首次超过限制，创建临时文件
                self._file = tempfile.NamedTemporaryFile(
                    mode="wb",
                    prefix="water-agent-",
                    suffix=".log",
                    dir=self._log_dir,
                    delete=False,
                )

                # 5. 将之前缓存的数据写入文件
                self._file.write(self._pending)
                self._pending.clear()

            # 6. 写入当前数据块
            self._file.write(chunk)

        except OSError as exc:
            self._fail(exc)

    def _fail(self, exc: OSError) -> None:
        self._error = str(exc)
        self._pending.clear()

        if self._file is not None:
            with suppress(OSError):
                self._file.close()

            with suppress(OSError):
                Path(self._file.name).unlink()

            self._file = None

    def finish(self) -> OutputResult:
        # 避免重复结束
        if self._result is not None:
            return self._result

        path = None

        # 关闭日志文件
        if self._file is not None:
            try:
                self._file.close()
                path = Path(self._file.name)

            except OSError as exc:
                self._fail(exc)

        self._pending.clear()

        # 获取末尾输出
        text, truncated = self._tail.snapshot()

        self._result = OutputResult(
            text=text,
            truncated=truncated,
            log_path=path,
            error=self._error,
        )

        return self._result
