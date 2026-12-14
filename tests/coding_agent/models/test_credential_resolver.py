import asyncio
import base64
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

import httpx

from water_agent.ai.auth import ApiKeyCredential, CodexOAuth, OAuthCredential
from water_agent.coding_agent.models import AuthStorage, CredentialResolver


class ResolverTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"AGNES_API_KEY": "ambient", "OPENAI_API_KEY": "other"}, clear=True))
        self.store = AuthStorage(self.root / "auth.json")
        self.oauth = Mock(login=AsyncMock(), refresh=AsyncMock())
        self.auth = CredentialResolver(self.store, oauth={"openai-codex": self.oauth})
        self.old = OAuthCredential("old-access", "old-refresh", 0, {"accountId": "account"})
        self.fresh = OAuthCredential("new-access", "new-refresh", 9000000000000, {"accountId": "account"})

    async def test_priority_and_provider_isolation(self):
        self.assertEqual(await self.auth.resolve("agnes"), ApiKeyCredential("ambient"))
        await self.auth.login("agnes", read_secret=AsyncMock(return_value="local"), notify=Mock())
        self.assertEqual(await self.auth.resolve("agnes"), ApiKeyCredential("local"))
        override = CredentialResolver(self.store, temporary={"agnes": ApiKeyCredential("override")})
        self.assertEqual(await override.resolve("agnes"), ApiKeyCredential("override"))
        self.assertEqual(await override.resolve("openai"), ApiKeyCredential("other"))
        with self.assertRaisesRegex(RuntimeError, "ANTHROPIC_API_KEY"):
            await override.resolve("anthropic")
        self.assertNotIn("override", self.store.path.read_text())
        await self.auth.logout("agnes")
        self.assertEqual(await self.auth.resolve("agnes"), ApiKeyCredential("ambient"))

    async def test_concurrent_refresh_only_rotates_once(self):
        await self.store.modify("openai-codex", AsyncMock(return_value=self.old))
        async def refresh(current):
            await asyncio.sleep(0.02)
            return self.fresh
        self.oauth.refresh.side_effect = refresh
        second = CredentialResolver(AuthStorage(self.store.path), oauth={"openai-codex": self.oauth})
        result = await asyncio.gather(self.auth.resolve("openai-codex"), second.resolve("openai-codex"))
        self.assertEqual(result, [self.fresh, self.fresh])
        self.oauth.refresh.assert_awaited_once_with(self.old)
        self.assertEqual(await self.store.read("openai-codex"), self.fresh)

    async def test_revoked_or_unrefreshable_token_never_falls_back(self):
        os.environ["OPENAI_CODEX_ACCESS_TOKEN"] = "ambient-secret"
        self.oauth.refresh.side_effect = RuntimeError("old-refresh")
        for token in [self.old, OAuthCredential("abc", "", 0)]:
            await self.store.modify("openai-codex", AsyncMock(return_value=token))
            with self.assertRaisesRegex(RuntimeError, "/login") as caught:
                await self.auth.resolve("openai-codex")
            self.assertNotIn("old-refresh", str(caught.exception))
            self.assertEqual(await self.store.read("openai-codex"), token)
        self.oauth.refresh.assert_awaited_once()

    async def test_login_logout_and_cancellation(self):
        self.oauth.login.return_value = self.fresh
        await self.auth.login("openai-codex", read_secret=AsyncMock(), notify=Mock())
        self.assertEqual(await self.auth.resolve("openai-codex"), self.fresh)
        self.oauth.login.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.auth.login("openai-codex", read_secret=AsyncMock(), notify=Mock())
        self.assertEqual(await self.store.read("openai-codex"), self.fresh)
        await self.auth.logout("openai-codex")
        self.assertIsNone(await self.store.read("openai-codex"))

    async def test_codex_device_flow_pending_exchange_refresh_and_revocation(self):
        claims = {"https://api.openai.com/auth": {"chatgpt_account_id": "acct"}}
        payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
        token = {"access_token": f"header.{payload}.signature", "refresh_token": "rt", "expires_in": 3600}
        replies = iter([(200, {"device_auth_id": "device-secret", "user_code": "ABCD", "interval": "1"}),
                        (403, {}), (200, {"authorization_code": "auth-code", "code_verifier": "verifier"}),
                        (200, token), (200, {**token, "refresh_token": "next"}),
                        (400, {"error": "invalid_grant", "message": "rt-secret"})])
        requests = []
        def serve(request):
            requests.append(request)
            status, data = next(replies)
            return httpx.Response(status, json=data)

        messages = []
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            oauth = CodexOAuth(client=client, sleep=AsyncMock())
            first = await oauth.login(messages.append)
            self.assertEqual(first.extra["accountId"], "acct")
            self.assertFalse(first.is_expired())
            self.assertEqual((await oauth.refresh(first)).refresh, "next")
            with self.assertRaises(RuntimeError) as caught:
                await oauth.refresh(first)
        self.assertNotIn("rt-secret", str(caught.exception))
        self.assertIn("ABCD", str(messages))
        self.assertNotIn("device-secret", str(messages))
        self.assertTrue(all(r.url.host == "auth.openai.com" for r in requests))
        self.assertIn(b"code_verifier=verifier", requests[3].content)
        self.assertIn(b"grant_type=refresh_token", requests[4].content)

    async def test_cancelled_refresh_keeps_previous_and_releases_file_lock(self):
        await self.store.modify("openai-codex", AsyncMock(return_value=self.old))
        self.oauth.refresh.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.auth.resolve("openai-codex")
        self.assertEqual(await self.store.read("openai-codex"), self.old)
        await self.auth.logout("openai-codex")
