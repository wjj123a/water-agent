import copy
import math


def _validate_value(value: object, rule: dict, path: str) -> None:
    expected = rule["type"]

    # 1. 校验对象
    if expected == "object":
        if not isinstance(value, dict):
            raise ValueError(f"{path} must be an object")

        # 检查必填字段
        for field in rule.get("required", []):
            if field not in value:
                raise ValueError(f"{path}.{field} is required")

        # 递归校验对象中的每个字段
        for field, child_rule in rule.get("properties", {}).items():
            if field in value:
                _validate_value(
                    value[field],
                    child_rule,
                    f"{path}.{field}",
                )

    # 2. 校验数组
    elif expected == "array":
        if not isinstance(value, list):
            raise ValueError(f"{path} must be an array")

        minimum = rule.get("minItems", 0)

        if len(value) < minimum:
            raise ValueError(
                f"{path} violates minItems={minimum}"
            )

        # 递归校验数组中的每个元素
        if "items" in rule:
            for index, item in enumerate(value):
                _validate_value(
                    item,
                    rule["items"],
                    f"{path}.{index}",
                )

    # 3. 校验字符串
    elif expected == "string":
        if not isinstance(value, str):
            raise ValueError(f"{path} must be a string")

        minimum = rule.get("minLength", 0)

        if len(value) < minimum:
            raise ValueError(
                f"{path} violates minLength={minimum}"
            )

    # 4. 校验数字
    elif expected == "number":
        valid = type(value) is int or (
            isinstance(value, float) and math.isfinite(value)
        )

        if not valid:
            raise ValueError(f"{path} must be a finite number")

    else:
        raise ValueError(f"{path}: unsupported type {expected}")


def validate_tool_arguments(
    definition: dict,
    arguments: object,
) -> dict:
    _validate_value(
        arguments,
        definition["parameters"],
        definition["name"],
    )

    if not isinstance(arguments, dict):
        raise ValueError(f"{definition['name']} must be an object")
    return copy.deepcopy(arguments)
