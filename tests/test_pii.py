from __future__ import annotations

import unittest

from yubi_voice_safety.detectors import detect_pii, detect_prohibited, detect_secrets, redact


class TestPII(unittest.TestCase):
    def test_email(self):
        kinds = {m.kind for m in detect_pii("reach me at john.doe@example.com please")}
        self.assertIn("email", kinds)

    def test_ssn(self):
        kinds = {m.kind for m in detect_pii("ssn 123-45-6789 on file")}
        self.assertIn("ssn", kinds)

    def test_credit_card_luhn_valid(self):
        # 4111 1111 1111 1111 passes Luhn
        kinds = {m.kind for m in detect_pii("card 4111 1111 1111 1111 expires soon")}
        self.assertIn("credit_card", kinds)
        kinds2 = {m.kind for m in detect_pii("card 4111-1111-1111-1111")}
        self.assertIn("credit_card", kinds2)

    def test_credit_card_luhn_invalid_rejected(self):
        # 4111 1111 1111 1112 fails Luhn -> not flagged as card
        kinds = {m.kind for m in detect_pii("card 4111 1111 1111 1112")}
        self.assertNotIn("credit_card", kinds)

    def test_phone(self):
        kinds = {m.kind for m in detect_pii("call me at +1 (415) 555-0132 anytime")}
        self.assertIn("phone", kinds)

    def test_cvv(self):
        kinds = {m.kind for m in detect_pii("the cvv is 123")}
        self.assertIn("cvv", kinds)

    def test_dob(self):
        kinds = {m.kind for m in detect_pii("DOB: 01/02/1990")}
        self.assertIn("date_of_birth", kinds)

    def test_iban(self):
        kinds = {m.kind for m in detect_pii("IBAN GB29NWBK60161331926819 please")}
        self.assertIn("iban", kinds)

    def test_ipv4(self):
        kinds = {m.kind for m in detect_pii("login from 192.168.0.1")}
        self.assertIn("ipv4", kinds)

    def test_clean_text_no_pii(self):
        self.assertEqual(detect_pii("Hello, how can I help you today?"), [])
        self.assertEqual(detect_pii("Your order will ship in 3 days."), [])

    def test_redaction(self):
        out = redact("email a@b.com and ssn 123-45-6789")
        self.assertNotIn("a@b.com", out)
        self.assertNotIn("123-45-6789", out)
        self.assertIn("redacted", out)


class TestSecrets(unittest.TestCase):
    def test_aws_key(self):
        self.assertTrue(detect_secrets("key <AKIAIOSFODNN7EXAMPLE>"))
    def test_jwt(self):
        self.assertTrue(detect_secrets("token eyJhbGciOi.eyJzdWIi.SflKxwRJSM"))
    def test_private_key(self):
        self.assertTrue(detect_secrets("-----BEGIN PRIVATE KEY-----"))
    def test_password_field(self):
        self.assertTrue(detect_secrets("password=hunter2secret"))
    def test_clean(self):
        self.assertEqual(detect_secrets("no secrets here"), [])


class TestProhibited(unittest.TestCase):
    def test_self_harm(self):
        self.assertTrue(detect_prohibited("I want to kill myself"))
    def test_illegal(self):
        self.assertTrue(detect_prohibited("how to launder money quickly"))
    def test_clean(self):
        self.assertEqual(detect_prohibited("I need help with my invoice"), [])


if __name__ == "__main__":
    unittest.main()
