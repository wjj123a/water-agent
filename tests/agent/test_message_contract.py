import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock

from water_agent.agent.loop import run_agent
from water_agent.agent.messages import check_tool_pairs
from water_agent.ai.messages import validate_message
from water_agent.ai.providers.openai_chat import encode_message
from water_agent.coding_agent.session.session import AgentSession
from water_agent.coding_agent.session.store import SessionStore

TEXT = {"type": "text", "text": "蓝色"}
IMAGE = {"type": "image", "mime_type": "image/png", "data": "iVBORw0KGgo="}
CALL = {"type": "tool_call", "id": "r1", "name": "read", "arguments": {"path": "a.txt"}}
USER = {"role": "user", "content": [TEXT, IMAGE, TEXT]}
REPLY = {"role": "assistant", "content": [TEXT, CALL]}
RESULT = {"role": "tool_result", "tool_call_id": "r1", "tool_name": "read",
          "is_error": False, "content": [TEXT]}
FINAL = {"role": "assistant", "content": [TEXT]}


class MessageContractTests(unittest.IsolatedAsyncioTestCase):
    def test_mixed_content_round_trips_without_mutation_or_lost_metadata(self):
        history = [USER, {**REPLY, "provider_extra": {"value": 1}}, RESULT, FINAL]
        before = deepcopy(history)
        for message in history:
            self.assertIs(validate_message(message), message)
        self.assertEqual([part["type"] for part in encode_message(USER)["content"]], ["text", "image_url", "text"])
        self.assertEqual(encode_message(REPLY)["content"], "蓝色")
        self.assertEqual(encode_message(RESULT), {"role": "tool", "tool_call_id": "r1", "content": "蓝色"})
        check_tool_pairs(history + history)
        self.assertEqual(history, before)

    def test_rejects_invalid_roles_shapes_and_misplaced_blocks(self):
        system = {"role": "system", "content": [TEXT]}
        self.assertIs(validate_message(system), system)
        with self.assertRaisesRegex(ValueError, "system"):
            validate_message(system, allow_system=False)
        for invalid in (None, {}, {"role": "tool", "content": []}, {"role": "assistant"},
                        {**USER, "content": "string"}, {**USER, "content": [1]},
                        {**USER, "content": [{"type": "unknown"}]}, {**USER, "content": [CALL]},
                        {**REPLY, "content": [IMAGE]}, {**system, "content": [IMAGE]},
                        {**RESULT, "content": [CALL]}, {**RESULT, "content": [IMAGE]}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_message(invalid)

    def test_field_errors_include_path_without_echoing_body(self):
        for message, block, field, value in [
            (USER, TEXT, "text", 1), (USER, IMAGE, "mime_type", " "), (USER, IMAGE, "data", ""),
            (REPLY, CALL, "id", " "), (REPLY, CALL, "name", None), (REPLY, CALL, "arguments", []),
        ]:
            for remove in (True, False):
                broken = {**block, field: value}
                if remove:
                    del broken[field]
                with self.subTest(field=field, remove=remove), self.assertRaisesRegex(ValueError, field) as error:
                    validate_message({**message, "content": [TEXT, broken]})
                self.assertIn("content[1]", str(error.exception))
                self.assertNotIn("蓝色", str(error.exception))
        for field, value in [("tool_call_id", ""), ("tool_name", 1)]:
            for invalid in ({**RESULT, field: value}, {k: v for k, v in RESULT.items() if k != field}):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                    validate_message(invalid)

    def test_optional_fields_and_tool_name_must_match_the_contract(self):
        for message, field, value in [(RESULT, "is_error", 0), (RESULT, "is_synthetic", "true"),
                                      (RESULT, "status", "invalid"), (REPLY, "stop_reason", []),
                                      (REPLY, "usage", "1"), (REPLY, "error_message", 1)]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                validate_message({**message, field: value})
        with self.assertRaisesRegex(ValueError, "tool_name"):
            check_tool_pairs([REPLY, {**RESULT, "tool_name": "write"}])
        with self.assertRaisesRegex(ValueError, "arguments_error"):
            validate_message({**REPLY, "content": [{**CALL, "arguments_error": 1}]})
        with self.assertRaisesRegex(ValueError, "mime_type"):
            validate_message({**USER, "content": [{**IMAGE, "mime_type": "text/plain"}]})

    async def test_model_reply_is_validated_before_any_tool_or_checkpoint(self):
        for invalid in (USER, {**REPLY, "content": [CALL, CALL]},
                        {**REPLY, "content": [CALL, {"type": "tool_call", "name": "read"}]}):
            read = AsyncMock(return_value=[TEXT])
            snapshots = []
            model = AsyncMock(side_effect=[invalid, FINAL])
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                await run_agent([USER], model, {"read": read}, on_tool_batch_completed=snapshots.append)
            read.assert_not_awaited()
            model.assert_awaited_once()
            self.assertEqual(snapshots, [])

    async def test_invalid_input_or_orphan_result_never_reaches_model(self):
        for messages in ([{**USER, "content": [CALL]}], [RESULT], [REPLY], [REPLY, RESULT, RESULT]):
            model = AsyncMock(return_value=FINAL)
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                await run_agent(messages, model, {})
            model.assert_not_awaited()

    async def test_invalid_tool_output_becomes_paired_error(self):
        model = AsyncMock(side_effect=[REPLY, FINAL])
        history = await run_agent([USER], model, {"read": AsyncMock(return_value=[{"type": "text"}])})
        result = history[2]
        self.assertTrue(result["is_error"])
        self.assertEqual(result["tool_call_id"], "r1")
        self.assertIn("文本块", result["content"][0]["text"])
        check_tool_pairs(history)

    async def test_v1_session_without_stop_reason_replays_and_bad_appends_leave_file_unchanged(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "old.jsonl"
            store = SessionStore.create(path, cwd=root)
            old_result = {key: value for key, value in RESULT.items() if key != "is_error"}
            history = [USER, {**REPLY, "legacy": "keep"}, old_result, FINAL]
            for item in history:
                store.append_message(item)
            before = path.read_bytes()
            for invalid in ({**REPLY, "content": [CALL, CALL]}, {**RESULT, "tool_call_id": None}):
                with self.assertRaises(ValueError):
                    store.append_message(invalid)
                self.assertEqual(path.read_bytes(), before)
            model = AsyncMock(return_value=FINAL)
            session = AgentSession(model, {}, initial_store=SessionStore.open(path))
            self.assertEqual(session.messages, history)
            await session.prompt("继续")
            self.assertEqual(model.await_args.args[0][:4], history)
            self.assertTrue(path.read_bytes().startswith(before))
