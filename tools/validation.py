import copy
import math


def validate_tool_arguments(
        definition: dict,
        arguments: object,
) -> dict:
    name = definition["name"]
    parameters = definition["parameters"]
    if not isinstance(arguments, dict):
        raise ValueError(f"{name} arguments must be an object")
    required = parameters.get("required", [])
    for field in required:
        if field not in arguments:
            raise ValueError(f"{name}.{field} is required")
    properties = parameters["properties"]
    for field, rule in properties.items():
        if field not in arguments:
            continue
        value = arguments[field]
        expected = rule["type"]
        if expected == "string":
            valid = isinstance(value, str)
        elif expected == "array":
            valid = isinstance(value, list)
        elif expected == "number":
            valid = type(value) is int or (
                    isinstance(value, float) and math.isfinite(value)
            )
        else:
            raise ValueError(f"{name}.{field}: unsupported type {expected}")
        if not valid:
            raise ValueError(f"{name}.{field} must be of type {expected}")
    return copy.deepcopy(arguments)