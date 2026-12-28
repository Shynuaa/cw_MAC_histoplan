"""TLS compatibility stays opt-in and preserves authentication checks."""
import io
import os
import ssl
import unittest
from unittest.mock import patch
import app
from agents import tls_context, check_tls, ModelError


class TlsTests(unittest.TestCase):
    def test_default_preserves_context_verification_flags(self):
        context = ssl.create_default_context()
        original = context.verify_flags
        with patch.dict(os.environ, {'HISTOPLAN_TLS_COMPAT': '0'}), patch('agents.ssl.create_default_context', return_value=context):
            result = tls_context()
        self.assertEqual(result.verify_flags, original)
        self.assertEqual(result.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(result.check_hostname)

    def test_compat_removes_only_strict_and_keeps_certificate_validation(self):
        context = ssl.create_default_context()
        strict = getattr(ssl, 'VERIFY_X509_STRICT', 0)
        context.verify_flags |= strict
        expected = context.verify_flags & ~strict
        with patch.dict(os.environ, {'HISTOPLAN_TLS_COMPAT': '1'}), patch('agents.ssl.create_default_context', return_value=context):
            result = tls_context()
        self.assertEqual(result.verify_flags, expected)
        self.assertEqual(result.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(result.check_hostname)

    def test_invalid_compat_setting_rejected(self):
        with patch.dict(os.environ, {'HISTOPLAN_TLS_COMPAT':'invalid'}):
            with self.assertRaises(ModelError): tls_context()

    def test_public_tls_probe_sends_no_key_or_generation(self):
        requests = []
        def open_request(request, timeout):
            requests.append(request)
            self.assertEqual(timeout, 15)
            self.assertEqual(request.full_url, 'https://openrouter.ai/api/v1/models')
            self.assertEqual(request.get_method(), 'GET')
            self.assertIsNone(request.data)
            self.assertIsNone(request.get_header('Authorization'))
            return io.BytesIO(b'{}')
        opener = type('Opener', (), {'open':staticmethod(open_request)})()
        with patch('agents.openrouter_opener', return_value=opener):
            self.assertIn('TLS: OK', check_tls())
        self.assertEqual(len(requests), 1)

    def test_probe_reads_complete_response_and_detects_body_tls_failure(self):
        class BrokenBody(io.BytesIO):
            def read(self, size):
                if size == 1:
                    return b'{'
                raise ssl.SSLError('DECRYPTION_FAILED_OR_BAD_RECORD_MAC')
        opener = type('Opener', (), {'open':lambda *args, **kwargs:BrokenBody()})()
        with patch('agents.openrouter_opener', return_value=opener) as factory:
            with self.assertRaises(ssl.SSLError):
                check_tls()
            self.assertEqual(factory.call_count, 1)

    def test_probe_rejects_truncated_json(self):
        opener = type('Opener', (), {'open':lambda *args, **kwargs:io.BytesIO(b'{"data":[')})()
        with patch('agents.openrouter_opener', return_value=opener):
            with self.assertRaises(ModelError) as caught:
                check_tls()
        self.assertEqual(caught.exception.kind, 'invalid_response')

    def test_cli_probe_requires_no_key_or_counter(self):
        with patch('sys.argv', ['app.py', '--check-tls', '--tls-compat']), patch.dict(os.environ), \
             patch('app.check_tls', return_value='TLS: OK') as probe, \
             patch('app.getpass.getpass') as key, patch('app.UsageLedger') as ledger, \
             patch('builtins.print'):
            app.main()
            self.assertEqual(os.environ['HISTOPLAN_TLS_COMPAT'], '1')
            probe.assert_called_once_with()
            key.assert_not_called()
            ledger.assert_not_called()


if __name__ == '__main__':
    unittest.main()
