"""Codex 设备授权。服务端响应和长期令牌不进入交互输出。"""

import asyncio
import base64
import json
import math
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Protocol

import httpx

from water_agent.ai.auth.credentials import OAuthCredential

Notify = Callable[[str], None]


class OAuthProvider(Protocol):
    async def login(self, notify: Notify) -> OAuthCredential: ...
    async def refresh(self, current: OAuthCredential) -> OAuthCredential: ...


class CodexOAuth:
    """与 Pi 的 openai-codex 设备授权使用相同的公开客户端和回调地址。"""

    client_id = "app_EMoamEEZ73f0CkXaXp7hrann"
    origin = "https://auth.openai.com"

    def __init__(self, *, client: httpx.AsyncClient | None = None,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep):
        self.client = client
        self.sleep = sleep

    @asynccontextmanager
    async def _http(self):
        if self.client is not None:
            yield self.client
        else:
            async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
                yield client

    async def _token(self, client: httpx.AsyncClient, fields: dict, previous: OAuthCredential | None = None) -> OAuthCredential:
        response = await client.post(self.origin + "/oauth/token", data={"client_id": self.client_id, **fields})
        if not response.is_success:
            raise RuntimeError("Codex 授权失效或令牌交换失败，请重新 /login openai-codex")
        try:
            data = response.json()
            access = data["access_token"]
            refresh = data.get("refresh_token", previous.refresh if previous else None)
            ttl = data["expires_in"]
            if not refresh or type(ttl) is not int or ttl <= 0:
                raise ValueError
            # 仅从令牌端点返回的 access token 提取路由所需的账号标识。
            payload = access.split(".")[1]
            claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
            account = claims["https://api.openai.com/auth"]["chatgpt_account_id"]
            if not isinstance(account, str) or not account.strip() or not account.isprintable():
                raise ValueError
            if previous and previous.extra.get("accountId", account) != account:
                raise ValueError
            return OAuthCredential(access, refresh, time.time_ns() // 1_000_000 + ttl * 1000,
                                   {**(previous.extra if previous else {}), "accountId": account})
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            raise RuntimeError("Codex 令牌或账号信息无效，请重新 /login openai-codex") from None

    async def refresh(self, current: OAuthCredential) -> OAuthCredential:
        async with self._http() as client:
            return await self._token(client, {"grant_type": "refresh_token", "refresh_token": current.refresh}, current)

    async def login(self, notify: Notify) -> OAuthCredential:
        async with self._http() as client, asyncio.timeout(900):
            url = self.origin + "/api/accounts/deviceauth/"
            response = await client.post(url + "usercode", json={"client_id": self.client_id})
            if not response.is_success:
                raise RuntimeError("无法开始 Codex 设备登录")
            info = response.json()
            device, code = info["device_auth_id"], info["user_code"]
            interval = float(info["interval"])
            if not device or not isinstance(code, str) or not code.isprintable() or not math.isfinite(interval):
                raise RuntimeError("无效的设备授权信息")
            interval = max(interval, 1.0)
            notify(f"请在 https://auth.openai.com/codex/device 输入一次性代码 {code}，请勿转发。")
            while True:
                await self.sleep(interval)
                poll = await client.post(url + "token", json={"device_auth_id": device, "user_code": code})
                if poll.status_code in (403, 404):
                    continue
                result = poll.json()
                if poll.is_success:
                    return await self._token(client, {
                        "grant_type": "authorization_code", "code": result["authorization_code"],
                        "code_verifier": result["code_verifier"], "redirect_uri": self.origin + "/deviceauth/callback",
                    })
                error = result.get("error")
                if isinstance(error, dict):
                    error = error.get("code")
                if error == "slow_down":
                    interval += 5
                elif error != "deviceauth_authorization_pending":
                    raise RuntimeError("Codex 设备登录已拒绝或失效")
