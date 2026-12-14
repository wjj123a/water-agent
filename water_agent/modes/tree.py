"""将已保存的消息树转换成终端菜单。"""


def _summary(message: dict) -> str:
    """生成单行预览，省略工具参数、工具结果正文和图片数据。"""
    if message["role"] == "tool_result":
        if message.get("status") == "skipped":
            status = "已跳过"
        elif message.get("status") == "unknown" or message.get("is_synthetic") or "is_error" not in message:
            status = "结果未知"
        else:
            status = "失败" if message["is_error"] else "完成"
        value = f"工具：{message.get('tool_name', '未知')}（{status}）"
    else:
        role = "用户" if message["role"] == "user" else "助手"
        if message.get("is_tool_attachment"):
            role = "工具附件"
        parts = []
        for block in message["content"]:
            if block["type"] == "text":
                parts.append(block["text"][:message.get("prompt_length")])
            elif block["type"] == "image":
                parts.append("[图片]")
            elif block["type"] == "tool_call":
                parts.append(f"[调用 {block['name']}]")
        value = f"{role}：" + (" ".join(parts) or "（无文本）")

    printable = "".join(c if c.isprintable() else " " for c in value)
    clean = " ".join(printable.split())
    return clean if len(clean) <= 60 else clean[:59] + "…"


def build_tree_rows(tree: list[dict], leaf_id: str | None) -> list[tuple[str, str]]:
    """按深度优先顺序保留节点 ID，只有分叉处增加缩进。"""
    rows: list[tuple[str, str]] = []
    stack = [(root, "", "") for root in reversed(tree)]
    while stack:
        node, prefix, connector = stack.pop()
        entry = node["entry"]
        marker = " ← 当前" if entry["id"] == leaf_id else ""
        if entry.get("type") == "compaction":
            label = f"压缩摘要（压缩前 {entry['tokens_before']} tokens）"
        elif entry.get("type") == "branch_summary":
            label = "分支摘要"
        else:
            label = _summary(entry["message"])
        rows.append((entry["id"], f"{prefix}{connector}{label}{marker}"))

        if connector:
            prefix += "│  " if connector == "├─ " else "   "
        children = node["children"]
        if len(children) == 1:
            stack.append((children[0], prefix, ""))
        else:
            # 逆序压栈，确保先写入的兄弟节点先显示。
            for index in reversed(range(len(children))):
                edge = "└─ " if index == len(children) - 1 else "├─ "
                stack.append((children[index], prefix, edge))

    width = len(str(len(rows)))
    return [
        (entry_id, f"{number:>{width}}. {label}")
        for number, (entry_id, label) in enumerate(rows, start=1)
    ]
