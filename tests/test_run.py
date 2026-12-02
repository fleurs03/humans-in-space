"""Exercise the public CLI against local HTTP fixtures and a real encoded clip."""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def server():
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            bodies.append((self.path, body))
            if self.path.endswith('/chat/completions'):
                response = {'choices': [{'message': {'content': 'Answer: B'}, 'finish_reason': 'stop'}]}
            elif self.path.endswith('/responses'):
                response = {'status': 'completed', 'output': [{'type': 'message', 'content': [
                    {'type': 'output_text', 'text': 'Answer: B'}]}]}
            elif self.path.endswith(':generateContent'):
                response = {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': 'Answer: B'}]}}]}
            else:
                self.send_error(404)
                return
            data = json.dumps(response).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        yield f'http://127.0.0.1:{http.server_port}', bodies
        http.shutdown()
        thread.join()


@pytest.fixture
def questions(tmp_path):
    video = tmp_path / 'clip.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 4, (16, 16))
    assert writer.isOpened()
    for i in range(5):
        writer.write(np.full((16, 16, 3), i * 50, dtype=np.uint8))
    writer.release()
    q = {'id': 'example', 'type': 'test', 'question': 'Which way?', 'answer': 'B',
         'duration_sec': 1, 'video': video.name, 'options': [
             {'letter': 'A', 'text': 'left'}, {'letter': 'B', 'text': 'right'}]}
    path = tmp_path / 'questions.jsonl'
    path.write_text(json.dumps(q) + '\n')
    return path


def run(questions, script, *args):
    env = {k: v for k, v in os.environ.items() if k not in ('OPENAI_API_KEY', 'GEMINI_API_KEY',
                                                              'VLLM_API_KEY', 'CHAT_API_KEY')}
    return subprocess.run([sys.executable, str(REPO / 'eval' / script), '--questions', str(questions),
                           '--out', str(questions.parent / 'out.jsonl'), *args], env=env, capture_output=True, text=True)


@pytest.mark.parametrize('backend', ['generic', 'vllm'])
@pytest.mark.parametrize(('protocol', 'mode'), [
    ('chat-completions', 'native-video'), ('chat-completions', 'timestamped-frames'), ('chat-completions', 'text'),
    ('responses', 'timestamped-frames'), ('responses', 'text'),
    ('genai', 'native-video'), ('genai', 'timestamped-frames'), ('genai', 'text'),
])
def test_new_model(server, questions, backend, protocol, mode):
    url, requests = server
    args = ['--backend', backend, '--protocol', protocol, '--input', mode, '--model', 'fresh-model',
            '--base-url', url, '--no-thinking']
    start = len(requests)
    result = run(questions, 'run.py', *args)
    assert result.returncode == 0, result.stderr
    assert len(requests) == start + 1
    request_path, payload = requests[-1]
    expected = {'chat-completions': '/chat/completions', 'responses': '/responses',
                'genai': '/models/fresh-model:generateContent'}
    assert request_path.endswith(expected[protocol])
    assert ('mm_processor_kwargs' in payload) == (backend == 'vllm' and protocol == 'chat-completions'
                                                  and mode == 'native-video')
    body = json.dumps(payload)
    assert 'Which way?' in body
    assert body.count('t = ') == (3 if mode == 'timestamped-frames' else 0)
    assert ('video/mp4' in body) == (mode == 'native-video')
    output = questions.parent / 'out.jsonl'
    assert json.loads(output.read_text())['prediction'] == 'B'
    meta = json.loads(output.with_suffix('.jsonl.run.json').read_text())
    assert meta['input'] == mode
    assert meta['protocol'] == protocol and meta['backend'] == backend
    if mode == 'native-video' and protocol == 'chat-completions' and backend == 'generic':
        assert meta['fps'] is None
    result = run(questions, 'run.py', *args)
    assert result.returncode == 0 and len(requests) == start + 1
    result = run(questions, 'run.py', *args, '--model', 'different-model')
    assert result.returncode and 'different settings' in result.stderr


def test_vllm_alias_resumes_old_metadata(server, questions):
    url, requests = server
    args = ['--input', 'text', '--model', 'example', '--base-url', url, '--no-thinking']
    path = questions.parent / 'out.jsonl.run.json'
    start = len(requests)
    assert run(questions, 'run.py', '--protocol', 'vllm', *args).returncode == 0
    metadata = json.loads(path.read_text())
    assert metadata.pop('backend') == 'vllm'
    path.write_text(json.dumps(metadata))
    result = run(questions, 'run.py', '--backend', 'vllm', '--protocol', 'chat-completions', *args)
    assert result.returncode == 0, result.stderr
    assert len(requests) == start + 1
    result = run(questions, 'run.py', '--backend', 'generic', '--protocol', 'chat-completions', *args)
    assert result.returncode and 'different settings' in result.stderr


@pytest.mark.parametrize('backend', ['generic', 'vllm'])
def test_responses_rejects_native_before_inference(questions, backend):
    result = run(questions, 'run.py', '--backend', backend, '--protocol', 'responses',
                 '--input', 'native-video', '--model', 'custom')
    assert result.returncode and 'timestamped-frames' in result.stderr
    assert not (questions.parent / 'out.jsonl').exists()


def test_legacy_resume_interrupted_file(server, questions):
    url, requests = server
    args = ['--config', 'Qwen3.8-27B', '--base-url', url, '--no-thinking']
    pred = questions.parent / 'out.jsonl'
    pred.write_text('{"id":"other","prediction":"A"}\n{"id":')
    start = len(requests)
    result = run(questions, 'run_vllm.py', *args)
    assert result.returncode == 0, result.stderr
    assert len(requests) == start + 1
    assert [json.loads(line)['id'] for line in pred.read_text().splitlines()] == ['other', 'example']


def test_change_protocol_on_vllm_preset(monkeypatch):
    sys.path.insert(0, str(REPO / 'eval'))
    from run import parse_args
    monkeypatch.setenv('OPENAI_BASE_URL', 'https://irrelevant.example/v1')
    a = parse_args(['--questions', 'questions', '--out', 'out', '--config', 'Qwen3.8-27B-text-only',
                    '--protocol', 'responses'])
    assert (a.backend, a.protocol, a.input) == ('vllm', 'responses', 'text')
    assert a.base_url.rstrip('/') == 'http://localhost:8000/v1'
    assert not a.vllm_extensions
    a = parse_args(['--questions', 'questions', '--out', 'out', '--config', 'Qwen3.8-27B',
                    '--backend', 'generic', '--input', 'timestamped-frames'])
    assert (a.backend, a.protocol, a.input) == ('generic', 'chat-completions', 'timestamped-frames')
    assert not a.vllm_extensions


def test_paper_presets_resolve_by_backend():
    sys.path.insert(0, str(REPO / 'eval'))
    from run import parse_args
    configs = json.loads((REPO / 'configs/models.json').read_text())
    for cfg in configs:
        a = parse_args(['--questions', 'questions', '--out', 'out', '--config', cfg['name']])
        assert a.backend == ('vllm' if cfg['backend'] == 'vllm' else 'generic')
        assert a.model == cfg['model'] and a.thinking == cfg['thinking']
        assert a.protocol == {'vllm': 'chat-completions', 'openai': 'responses', 'gemini': 'genai'}[cfg['backend']]
        assert a.input == ('text' if cfg.get('input') == 'text' else
                           'timestamped-frames' if cfg['backend'] == 'openai' else 'native-video')
