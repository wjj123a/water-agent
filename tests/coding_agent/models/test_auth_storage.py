import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from water_agent.ai.auth import ApiKeyCredential, OAuthCredential
from water_agent.coding_agent.models import AuthStorage, CredentialInfo


class AuthStorageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "private" / "auth.json"
        self.store = AuthStorage(self.path, lock_timeout=2)
        self.key = ApiKeyCredential("demo-key", {"PROFILE": "demo-profile"})
        self.oauth = OAuthCredential("demo-access", "demo-refresh", 0, {"accountId": "demo-account"})

    async def test_default_path_and_missing_records(self):
        with patch.object(Path, "home", return_value=self.root):
            store = AuthStorage()
            self.assertIsNone(await store.read("agnes"))
            self.assertEqual(await store.list(), [])
            await store.delete("agnes")
            path = self.root / ".water_agent" / "auth.json"
            self.assertFalse(path.exists())
            await store.modify("agnes", AsyncMock(return_value=self.key))
            self.assertEqual(await AuthStorage(str(path)).read("agnes"), self.key)
            if os.name == "posix":
                self.assertEqual(path.stat().st_mode & 0o077, 0)

    async def test_reopen_list_metadata_and_delete_only_one_provider(self):
        create = AsyncMock(return_value=self.key)
        self.assertEqual(await self.store.modify("agnes", create), self.key)
        create.assert_awaited_once_with(None)
        await self.store.modify("openai-codex", AsyncMock(return_value=self.oauth))
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")),
                         {"agnes": self.key.to_dict(), "openai-codex": self.oauth.to_dict()})
        other = AuthStorage(self.path)
        self.assertEqual(await other.read("openai-codex"), self.oauth)
        items = await other.list()
        self.assertEqual(items, [CredentialInfo("agnes", "api_key"), CredentialInfo("openai-codex", "oauth")])
        self.assertNotIn("demo-", repr(items))
        await other.delete("agnes")
        await other.delete("agnes")
        self.assertIsNone(await self.store.read("agnes"))
        self.assertEqual(await self.store.read("openai-codex"), self.oauth)

    async def test_no_change_skips_creation_and_preserves_original_nested_values(self):
        self.assertIsNone(await self.store.modify("agnes", AsyncMock(return_value=None)))
        self.assertFalse(self.path.exists())
        await self.store.modify("agnes", AsyncMock(return_value=self.key))

        async def skip(current):
            current.env.clear()
            return None

        with patch("water_agent.coding_agent.models.auth_storage.os.replace") as replace:
            self.assertEqual(await self.store.modify("agnes", skip), self.key)
            replace.assert_not_called()
        self.assertEqual(await self.store.read("agnes"), self.key)

    async def test_external_edits_are_read_before_update_even_with_bom(self):
        await self.store.modify("agnes", AsyncMock(return_value=self.key))
        data = {"agnes": self.key.to_dict(), "external": self.oauth.to_dict()}
        self.path.write_text(json.dumps(data), encoding="utf-8-sig")
        update = AsyncMock(return_value=ApiKeyCredential("changed"))
        await self.store.modify("agnes", update)
        update.assert_awaited_once_with(self.key)
        self.assertEqual(await self.store.read("external"), self.oauth)
        self.assertEqual(await self.store.read("agnes"), ApiKeyCredential("changed"))

    async def test_two_stores_serialize_async_updates_without_losing_changes(self):
        other = AuthStorage(self.path, lock_timeout=2)

        async def increment(current):
            value = int(current.key) if current else 0
            await asyncio.sleep(0.02)
            return ApiKeyCredential(str(value + 1))

        await asyncio.gather(self.store.modify("counter", increment), other.modify("counter", increment),
                             self.store.modify("other", AsyncMock(return_value=self.key)))
        self.assertEqual(await other.read("counter"), ApiKeyCredential("2"))
        self.assertEqual(await other.read("other"), self.key)

    async def test_lock_excludes_a_second_python_process(self):
        script = """
import asyncio, sys
from water_agent.coding_agent.models import AuthStorage
from water_agent.ai.auth import ApiKeyCredential
async def update(current):
    return ApiKeyCredential('unexpected')
try:
    asyncio.run(AuthStorage(sys.argv[1], lock_timeout=0).modify('other', update))
except TimeoutError:
    sys.exit(0)
sys.exit(1)
"""
        async def hold(current):
            process = await asyncio.create_subprocess_exec(sys.executable, "-c", script, str(self.path))
            self.assertEqual(await asyncio.wait_for(process.wait(), timeout=20), 0)
            return self.key

        await self.store.modify("agnes", hold)
        self.assertIsNone(await self.store.read("other"))

    async def test_cancelled_writer_releases_lock_and_timeout_skips_callback(self):
        started = asyncio.Event()

        async def hold(current):
            started.set()
            await asyncio.Event().wait()

        writer = asyncio.create_task(self.store.modify("agnes", hold))
        await asyncio.wait_for(started.wait(), 2)
        update = AsyncMock(return_value=self.key)
        try:
            with self.assertRaises(TimeoutError):
                await AuthStorage(self.path, lock_timeout=0.03).modify("agnes", update)
            update.assert_not_awaited()
        finally:
            writer.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await writer
        self.assertFalse(self.path.exists())
        self.assertEqual(await self.store.modify("agnes", update), self.key)

    async def test_corrupt_storage_is_never_overwritten_or_echoed(self):
        self.path.parent.mkdir()
        duplicate = b'{"agnes":{"type":"api_key","key":"old"},"agnes":{"type":"api_key","key":"new"}}'
        for raw in (b"", b"broken-secret", b"[]", b'{"a":{"type":"broken-secret"}}', b"\xff", duplicate):
            with self.subTest(raw=raw):
                self.path.write_bytes(raw)
                update = AsyncMock(return_value=self.key)
                with self.assertRaises(ValueError) as caught:
                    await self.store.modify("agnes", update)
                self.assertNotIn("broken-secret", str(caught.exception))
                update.assert_not_awaited()
                with self.assertRaises(ValueError):
                    await self.store.delete("agnes")
                self.assertEqual(self.path.read_bytes(), raw)

    async def test_failure_or_invalid_update_preserves_previous_snapshot_and_cleans_temp(self):
        await self.store.modify("agnes", AsyncMock(return_value=self.key))
        before = self.path.read_bytes()
        with self.assertRaises(RuntimeError):
            await self.store.modify("agnes", AsyncMock(side_effect=RuntimeError("failed")))
        with self.assertRaises(TypeError):
            await self.store.modify("agnes", AsyncMock(return_value={"key": "invalid"}))
        with patch("water_agent.coding_agent.models.auth_storage.os.replace", side_effect=OSError("write failed")):
            with self.assertRaises(OSError):
                await self.store.modify("agnes", AsyncMock(return_value=self.oauth))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(list(self.path.parent.glob("*.tmp")))
        self.assertEqual(await self.store.modify("agnes", AsyncMock(return_value=self.oauth)), self.oauth)

    async def test_bad_provider_or_timeout_is_rejected(self):
        for provider in ("", " ", " agnes", "name\n", None):
            with self.assertRaises(ValueError):
                await self.store.modify(provider, AsyncMock(return_value=self.key))
        for timeout in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                AuthStorage(self.path, lock_timeout=timeout)
        self.assertFalse(self.path.exists())
