import unittest

from water_agent.agent.tools.validation import validate_tool_arguments
from water_agent.coding_agent.tools.edit import EDIT_TOOL_DEFINITION
from water_agent.coding_agent.tools.ls import LS_TOOL_DEFINITION
from water_agent.coding_agent.tools.shell.powershell import POWERSHELL_TOOL_DEFINITION
from water_agent.coding_agent.tools.write import WRITE_TOOL_DEFINITION


class ToolValidationTests(unittest.TestCase):
    def test_valid_write_preserves_empty_content(self):
        arguments = {"path": "note.txt", "content": ""}
        result = validate_tool_arguments(WRITE_TOOL_DEFINITION, arguments)

        self.assertEqual(result, {"path": "note.txt", "content": ""})
        self.assertIsNot(result, arguments)

    def test_optional_path_can_be_omitted(self):
        self.assertEqual(validate_tool_arguments(LS_TOOL_DEFINITION, {}), {})

    def test_edit_result_is_independent_of_the_original_call(self):
        arguments = {"path": "note.txt", "edits": [{"oldText": "草稿", "newText": "完成"}]}
        result = validate_tool_arguments(EDIT_TOOL_DEFINITION, arguments)

        self.assertEqual(result, arguments)
        result["edits"][0]["newText"] = "已修改"
        self.assertEqual(arguments["edits"][0]["newText"], "完成")

    def test_arguments_must_be_an_object(self):
        for arguments in (None, [], "note.txt"):
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError) as error:
                    validate_tool_arguments(LS_TOOL_DEFINITION, arguments)
                self.assertIn("ls", str(error.exception))
                self.assertIn("object", str(error.exception))

    def test_missing_required_field_names_the_tool_and_field(self):
        with self.assertRaises(ValueError) as error:
            validate_tool_arguments(WRITE_TOOL_DEFINITION, {"path": "note.txt"})
        self.assertIn("write", str(error.exception))
        self.assertIn("content", str(error.exception))
        self.assertIn("required", str(error.exception))

    def test_wrong_type_reports_expected_schema_type(self):
        cases = [
            (WRITE_TOOL_DEFINITION, {"path": "note.txt", "content": 42}, "content", "string"),
            (LS_TOOL_DEFINITION, {"path": None}, "path", "string"),
            (EDIT_TOOL_DEFINITION, {"path": "note.txt", "edits": {}}, "edits", "array"),
        ]
        for value in (True, "2", float("nan"), float("inf")):
            cases.append((POWERSHELL_TOOL_DEFINITION, {"command": "exit 0", "timeout": value}, "timeout", "number"))

        for definition, arguments, field, expected in cases:
            with self.subTest(tool=definition["name"], arguments=arguments):
                with self.assertRaises(ValueError) as error:
                    validate_tool_arguments(definition, arguments)
                self.assertIn(definition["name"], str(error.exception))
                self.assertIn(field, str(error.exception))
                self.assertIn(expected, str(error.exception))

    def test_number_accepts_integer_and_fractional_seconds(self):
        for timeout in (2, 0.5):
            with self.subTest(timeout=timeout):
                arguments = {"command": "exit 0", "timeout": timeout}
                self.assertEqual(validate_tool_arguments(POWERSHELL_TOOL_DEFINITION, arguments), arguments)


class NestedToolValidationTests(unittest.TestCase):
    def test_deletion_in_a_batch_returns_an_independent_copy(self):
        arguments = {"path": "note.txt", "edits": [
            {"oldText": "草稿", "newText": "完成"},
            {"oldText": "备注", "newText": ""},
        ]}
        result = validate_tool_arguments(EDIT_TOOL_DEFINITION, arguments)

        self.assertEqual(result, arguments)
        self.assertIsNot(result["edits"][1], arguments["edits"][1])

    def test_empty_edits_violates_min_items(self):
        with self.assertRaises(ValueError) as error:
            validate_tool_arguments(EDIT_TOOL_DEFINITION, {"path": "note.txt", "edits": []})
        self.assertIn("edit.edits", str(error.exception))
        self.assertIn("minItems", str(error.exception))

    def test_second_edit_errors_include_index_and_field(self):
        first = {"oldText": "草稿", "newText": "完成"}
        cases = [
            (None, "edit.edits.1", "object"),
            ({"oldText": "备注"}, "edit.edits.1.newText", "required"),
            ({"newText": ""}, "edit.edits.1.oldText", "required"),
            ({"oldText": 42, "newText": ""}, "edit.edits.1.oldText", "string"),
            ({"oldText": "备注", "newText": None}, "edit.edits.1.newText", "string"),
            ({"oldText": "", "newText": ""}, "edit.edits.1.oldText", "minLength"),
        ]
        for second, path, reason in cases:
            with self.subTest(second=second):
                arguments = {"path": "note.txt", "edits": [first, second]}
                with self.assertRaises(ValueError) as error:
                    validate_tool_arguments(EDIT_TOOL_DEFINITION, arguments)
                self.assertIn(path, str(error.exception))
                self.assertIn(reason, str(error.exception))

    def test_limits_come_from_schema_for_arrays_of_strings(self):
        definition = {
            "name": "tag",
            "parameters": {
                "type": "object",
                "properties": {
                    "labels": {"type": "array", "minItems": 2, "items": {"type": "string", "minLength": 2}},
                },
            },
        }
        with self.assertRaisesRegex(ValueError, "minItems"):
            validate_tool_arguments(definition, {"labels": ["草稿"]})
        with self.assertRaisesRegex(ValueError, "minLength"):
            validate_tool_arguments(definition, {"labels": ["草稿", "好"]})
        arguments = {"labels": ["草稿", "完成"]}
        self.assertEqual(validate_tool_arguments(definition, arguments), arguments)
