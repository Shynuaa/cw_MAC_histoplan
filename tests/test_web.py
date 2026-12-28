"""Проверки HTTP-обработчика в памяти: среда запрещает открывать TCP-порты."""
import io
import json
import unittest
from app import make_handler
from agents import DemoProvider, ROOT, ModelError


class FakeSocket:
    def __init__(self, request):
        self.input, self.output = io.BytesIO(request), io.BytesIO()
    def makefile(self, mode, buffering=None):
        return self.input
    def sendall(self, data):
        self.output.write(data)


class WebTests(unittest.TestCase):
    def setUp(self):
        self.handler = make_handler(DemoProvider)
        self.cookie = None

    def request(self, method, path, body=None, origin=None):
        raw = json.dumps(body).encode() if body is not None else b''
        headers = ['Host: localhost:8765', 'Connection: close', 'Content-Length: ' + str(len(raw))]
        if self.cookie:
            headers.append('Cookie: ' + self.cookie)
        if origin:
            headers.append('Origin: ' + origin)
        sock = FakeSocket((method + ' ' + path + ' HTTP/1.1\r\n' + '\r\n'.join(headers) + '\r\n\r\n').encode() + raw)
        self.handler(sock, ('localhost', 12345), object())
        head, value = sock.output.getvalue().split(b'\r\n\r\n', 1)
        for line in head.decode().split('\r\n'):
            if line.lower().startswith('set-cookie:'):
                self.cookie = line.split(': ', 1)[1].split(';', 1)[0]
        code = int(head.split()[1])
        return code, json.loads(value) if value.startswith((b'{', b'[')) else value

    def test_handler_session_and_export(self):
        self.assertEqual(self.request('GET', '/api/state')[1]['mode'], 'demo')
        p = json.loads((ROOT / 'data/initial.json').read_text(encoding="utf-8"))
        q = json.loads((ROOT / 'data/continued.json').read_text(encoding="utf-8"))
        a = self.request('POST', '/api/turn', {'manifest_text': json.dumps(p['manifest']),
                         'brief_update': p['brief'], 'request': p['request'], 'kind': 'json'})[1]
        b = self.request('POST', '/api/turn', {'manifest_text': json.dumps(q['manifest']),
                         'brief_update': {}, 'request': q['request'], 'kind': 'json'})[1]
        self.assertEqual(a['status'], 'needs_data')
        self.assertEqual(b['status'], 'reviewed')
        self.assertIn('macro_f1', b['markdown'])
        self.assertTrue(self.request('GET', '/api/log')[1]['events'])
        self.request('POST', '/api/reset', {})
        self.assertEqual(self.request('GET', '/api/state')[1]['memory']['brief'], {})

    def test_invalid_input_and_unknown_route(self):
        self.assertEqual(self.request('POST', '/api/turn', {'manifest_text': '[]', 'request': 'test'})[0], 400)
        self.assertEqual(self.request('GET', '/missing')[0], 404)

    def test_cross_origin_rejected(self):
        self.assertEqual(self.request('POST', '/api/reset', {}, 'https://example.invalid')[0], 403)

    def test_model_error_preserves_readable_journal(self):
        class Fails(DemoProvider):
            def respond(self, role, context):
                raise ModelError("Тестовый отказ доступа.", "http_403")
        self.handler = make_handler(Fails)
        packet = json.loads((ROOT / "data/initial.json").read_text(encoding="utf-8"))
        code, result = self.request('POST', '/api/turn', {'request':packet['request'],
                         'brief_update':packet['brief'], 'manifest_text':json.dumps(packet['manifest'])})
        self.assertEqual(code, 400)
        self.assertEqual(result['error_kind'], 'http_403')
        self.assertIn('model_error', [event['kind'] for event in result['events']])

    def test_home_and_sample(self):
        self.assertIn(b'HistoPlan', self.request('GET', '/')[1])
        self.assertIn('brief', self.request('GET', '/api/sample/initial')[1])
