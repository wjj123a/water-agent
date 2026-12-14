import json
import unittest
from unittest.mock import patch

from water_agent.providers.auth import ApiKeyCredential, Credential, OAuthCredential, parse_credential


class CredentialTests(unittest.TestCase):
    def test_api_key_or_provider_environment_or_both(self):
        for fields in ({"key": "example"}, {"env": {"AWS_PROFILE": "work"}},
                       {"key": "example", "env": {"ACCOUNT_ID": "test"}}):
            with self.subTest(fields=fields):
                data = {"type": "api_key", **fields}
                credential = parse_credential(data)
                self.assertIsInstance(credential, Credential)
                self.assertEqual(credential, ApiKeyCredential(**fields))
                self.assertEqual(credential.type, "api_key")
                self.assertEqual(credential.to_dict(), data)

    def test_oauth_round_trip_keeps_provider_fields_flat(self):
        data = {"type": "oauth", "access": "abc", "refresh": "def", "expires": 1800000000000,
                "accountId": "account", "details": {"scopes": ["read"], "active": True}}
        credential = parse_credential(data)
        self.assertIsInstance(credential, OAuthCredential)
        self.assertEqual(credential.type, "oauth")
        self.assertEqual(credential.extra["accountId"], "account")
        self.assertEqual(json.loads(json.dumps(credential.to_dict())), data)
        self.assertEqual(parse_credential(credential.to_dict()), credential)

    def test_non_refreshable_oauth_still_requires_an_explicit_refresh_field(self):
        data = {"type": "oauth", "access": "abc", "refresh": "", "expires": 0}
        self.assertEqual(parse_credential(data), OAuthCredential("abc", "", 0))
        del data["refresh"]
        with self.assertRaises(ValueError):
            parse_credential(data)

    def test_expiry_and_minimum_validity_use_inclusive_millisecond_boundaries(self):
        token = OAuthCredential("abc", "def", 1800000000000)
        self.assertFalse(token.is_expired(now_ms=token.expires - 1))
        self.assertTrue(token.is_expired(now_ms=token.expires))
        self.assertTrue(token.is_expired(now_ms=token.expires + 1))
        self.assertFalse(token.is_expired(now_ms=token.expires - 300001, min_validity_ms=300000))
        self.assertTrue(token.is_expired(now_ms=token.expires - 300000, min_validity_ms=300000))
        with patch("water_agent.providers.auth.credentials.time.time_ns", return_value=token.expires * 1_000_000):
            self.assertTrue(token.is_expired())

    def test_input_and_output_do_not_alias_nested_credentials(self):
        env = {"AWS_PROFILE": "work"}
        key = ApiKeyCredential(env=env)
        env.clear()
        key.to_dict()["env"].clear()
        self.assertEqual(key.env, {"AWS_PROFILE": "work"})
        scopes = ["read"]
        oauth = OAuthCredential("abc", "def", 0, extra={"metadata": {"scopes": scopes}})
        scopes.clear()
        oauth.to_dict()["metadata"]["scopes"].clear()
        self.assertEqual(oauth.extra, {"metadata": {"scopes": ["read"]}})

    def test_invalid_data_rejected_without_echoing_supplied_fields_or_values(self):
        bad = [None, [], {}, {"type": "secret"}, {"type": "api_key"}, {"type": "api_key", "env": {}},
               {"type": "api_key", "key": "  "}, {"type": "api_key", "key": "secret\n"},
               {"type": "api_key", "key": "test", "secret": "secret"},
               {"type": "api_key", "env": {"secret": 123}}, {"type": "api_key", "env": "secret"},
               {"type": "oauth", "access": "secret", "refresh": "secret"},
               {"type": "oauth", "access": "secret", "refresh": None, "expires": 0}]
        for data in bad:
            with self.subTest(data=data), self.assertRaises(ValueError) as caught:
                parse_credential(data)
            self.assertNotIn("secret", str(caught.exception))

    def test_direct_construction_and_time_inputs_are_validated(self):
        with self.assertRaises(ValueError):
            ApiKeyCredential(key=23)
        with self.assertRaises(ValueError):
            OAuthCredential(" ", "", 1)
        with self.assertRaises(ValueError):
            OAuthCredential("abc", "  ", 1)
        with self.assertRaises(ValueError):
            OAuthCredential("abc", "", 1, extra={"type": "api_key"})
        with self.assertRaises(ValueError):
            OAuthCredential("abc", "", 1, extra={"value": object()})
        token = OAuthCredential("abc", "", 1)
        for bad in (-1, True, 1.1, "1"):
            with self.assertRaises(ValueError):
                OAuthCredential("abc", "", bad)
            with self.assertRaises(ValueError):
                token.is_expired(now_ms=bad)
            with self.assertRaises(ValueError):
                token.is_expired(min_validity_ms=bad)

    def test_default_display_hides_all_credentials(self):
        key = ApiKeyCredential("secret-key", {"secret-field": "secret-profile"})
        token = OAuthCredential("secret-access", "secret-refresh", 1, {"secret-account": "secret-id"})
        for credential in (key, token):
            self.assertNotIn("secret", repr(credential))
            self.assertNotIn("secret", str(credential))
            self.assertIn("secret", str(credential.to_dict()))
