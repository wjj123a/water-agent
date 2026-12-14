import re

_OVERFLOW_ERROR = re.compile(
    r"\b(?:context_length_exceeded|context_window_exceeded|context_overflow|prompt_too_long)\b"
    r"|\bprompt (?:is )?too long\b|\bprompt exceeds max length\b"
    r"|\bcontext (?:window|length) (?:has been )?exceeded\b"
    r"|\bexceeds? (?:the )?(?:model's )?(?:maximum |available )?context (?:length|window|size)\b"
    r"|\bmaximum context length is [\d,]+ tokens?\b"
    r"|(?:输入|请求|上下文).{0,30}(?:超过|超出).{0,15}上下文(?:长度|窗口|限制)"
    r"|上下文(?:长度|窗口)?(?:已)?(?:超限|溢出|过长|超过限制)",
    re.IGNORECASE,
)


def is_context_overflow(reply: dict) -> bool:
    """只检查失败响应的诊断信息，避免把普通正文或输出截断误判为输入超限。"""
    if reply.get("role") != "assistant" or reply.get("stop_reason") != "error":
        return False
    return any(
        isinstance(value, str) and _OVERFLOW_ERROR.search(value) is not None
        for value in (reply.get("error_code"), reply.get("error_message"))
    )
