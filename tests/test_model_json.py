"""Local JSON recovery and error diagnostics: no real API calls."""
import io
import json
from pathlib import Path
import tempfile
import ssl
import socket
import urllib.error
import unittest
from unittest.mock import patch
from agents import OpenRouter, UsageLedger, ModelError, decode_model_json
from workflow import Session


class JsonTests(unittest.TestCase):
    def test_wrappers_preserve_string_values(self):
        expected = {'action': 'ask', 'question': 'Строка\n"текст", путь C:\\test; {скобки} <think>значение</think>'}
        body = json.dumps(expected, ensure_ascii=False)
        for wrapped in [body, '\ufeff ' + body, '```JSON\n' + body + '\n```',
                        'Вот ответ:\n' + body + '\nГотово.', json.dumps(body),
                        '<think>private scratch</think>\n' + body]:
            with self.subTest(wrapped=wrapped):
                self.assertEqual(decode_model_json(wrapped), expected)

    def test_rejects_truncation_ambiguity_duplicates_and_invalid_types(self):
        for text in ['{"plan":{"a":1}', '{"a":1} {"b":2}',
                     '{"a":1,"a":2}', '[{"a":1}]', '{"a":NaN}',
                     '{"a":1,}', '{"text":"raw\nnewline"}', 'null', '<think',
                     '<think>unfinished reasoning {"action":"ask"}']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                decode_model_json(text)

    def test_invalid_response_saved_and_journal_has_diagnostics_one_call(self):
        with tempfile.TemporaryDirectory() as folder:
            provider = OpenRouter('unit-json-secret', 'json-unit-model',
                                  ledger=UsageLedger(Path(folder)/'usage.sqlite3'), review_mode='rules')
            raw = {'model':'returned-model', 'id':'response-id', 'choices':[
                {'message': {'content':'<think>private scratch</think>{"key":"unit-json-secret",'},
                 'finish_reason':'length'}]}
            response = io.BytesIO(json.dumps(raw).encode('utf-8'))
            opener = type('Opener', (), {'open':lambda *args, **kwargs:response})()
            with patch('agents.urllib.request.build_opener', return_value=opener) as network:
                with self.assertRaises(ModelError) as caught:
                    Session(provider).call('planner', {})
            self.assertEqual(caught.exception.kind, 'output_limit')
            self.assertEqual(network.call_count, 1)
            self.assertEqual(provider.usage_status()['used'], 1)
            diagnostic = caught.exception.details
            self.assertEqual(diagnostic['returned_model'], 'returned-model')
            saved = list((Path(folder)/'diagnostics').glob('*.json'))
            self.assertEqual(len(saved), 1)
            content = saved[0].read_text(encoding='utf-8')
            self.assertNotIn('private scratch', content)
            self.assertNotIn('unit-json-secret', content)
            self.assertIn('[ключ скрыт]', content)

    def test_json_mode_sent_and_fenced_response_uses_one_request(self):
        with tempfile.TemporaryDirectory() as folder:
            provider = OpenRouter('unit-json-mode', 'json-mode-model',
                                  ledger=UsageLedger(Path(folder)/'usage.sqlite3'), review_mode='rules')
            raw = {'choices':[{'message':{'content':'```json\n{"action":"ask","question":"Данные?"}\n```'}}]}
            def open_request(request, **kwargs):
                self.assertEqual(json.loads(request.data)['response_format'], {'type':'json_object'})
                return io.BytesIO(json.dumps(raw).encode('utf-8'))
            opener = type('Opener', (), {'open':staticmethod(open_request)})()
            with patch('agents.urllib.request.build_opener', return_value=opener) as network:
                result = provider.respond('planner', {})
            self.assertEqual(result['action'], 'ask')
            self.assertEqual(network.call_count, 1)

    def test_transport_errors_distinguish_dns_tls_and_timeout_without_retry(self):
        errors = [(socket.gaierror(-2, "Name resolution failed"), "network"),
                  (ssl.SSLError("TLS handshake failed"), "tls"),
                  (ssl.SSLError("DECRYPTION_FAILED_OR_BAD_RECORD_MAC"), "tls"),
                  (TimeoutError("timed out"), "timeout"),
                  (ConnectionResetError("Connection reset"), "network")]
        for index, (reason, kind) in enumerate(errors):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                provider = OpenRouter('transport-test-key', 'transport-model-' + str(index),
                                      ledger=UsageLedger(Path(folder)/'usage.sqlite3'))
                opener = type('Opener', (), {})()
                def fail(*args, **kwargs):
                    raise urllib.error.URLError(reason)
                opener.open = fail
                with patch('agents.urllib.request.build_opener', return_value=opener) as network:
                    with self.assertRaises(ModelError) as caught:
                        provider.respond('planner', {})
                self.assertEqual(caught.exception.kind, kind)
                details = caught.exception.details
                self.assertEqual(details['phase'], 'connection_or_headers')
                self.assertIn('elapsed_seconds', details)
                self.assertEqual(details['request_settings']['model'], provider.model)
                self.assertNotIn('transport-test-key', json.dumps(details))
                self.assertEqual(network.call_count, 1)
                self.assertEqual(provider.usage_status()['used'], 1)

    def test_timeout_during_body_read_reports_correct_stage(self):
        with tempfile.TemporaryDirectory() as folder:
            provider = OpenRouter('body-timeout-key', 'body-timeout-model',
                                  ledger=UsageLedger(Path(folder)/'usage.sqlite3'))
            class Response(io.BytesIO):
                def read(self, *args):
                    raise TimeoutError('body timed out')
            opener = type('Opener', (), {'open':lambda *args, **kwargs:Response()})()
            with patch('agents.urllib.request.build_opener', return_value=opener):
                with self.assertRaises(ModelError) as caught:
                    provider.respond('planner', {})
            self.assertEqual(caught.exception.details['phase'], 'response_body')

    def test_journal_preserves_error_details(self):
        with tempfile.TemporaryDirectory() as folder:
            provider = OpenRouter('unit-json-journal', 'json-journal-model',
                                  ledger=UsageLedger(Path(folder)/'usage.sqlite3'))
            session = Session(provider)
            error = ModelError('Malformed JSON', 'invalid_json', {'parse_error':'line 2'})
            with patch.object(provider, 'respond', side_effect=error):
                with self.assertRaises(ModelError): session.call('planner', {})
            self.assertEqual(session.events[-1]['payload']['diagnostics']['parse_error'], 'line 2')


if __name__ == '__main__':
    unittest.main()
