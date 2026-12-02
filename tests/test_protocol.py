"""Protocol tests that need no GPU, video decoding or network: answer parsing, scoring, and the answer paths of
run_vllm against a scripted chat-completions server.  Run: python -m pytest tests"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'eval'))
import common  # noqa: E402
import run_vllm  # noqa: E402
import score  # noqa: E402

Q = {'id': 'A1-0001', 'type': 'A1', 'question': 'Where is the table?', 'answer': 'B', 'duration_sec': 4.0,
     'video': 'unused.mp4', 'options': [{'letter': x, 'text': f'option {x}'} for x in 'ABCD']}


def test_parse():
    assert common.parse('Answer: C', 'ABCD') == 'C'
    assert common.parse('I think (B).', 'ABCD') == 'B'
    assert common.parse('so \\boxed{D}, not A.', 'ABCD') == 'D'
    assert common.parse('The correct option is **A**.', 'ABCD') == 'A'
    assert common.parse('no letter here', 'ABCD') is None
    assert common.declared('Answer: B\n...\nFinal answer: B', 'ABCD') == 'B'
    assert common.declared('Answer: B\nAnswer: C', 'ABCD') is None


def test_score():
    qs = [dict(Q, id=str(i), type=t) for i, t in enumerate(['A1', 'A1', 'B1', 'B1'])]
    preds = {'0': 'B', '1': 'A', '2': 'B', '3': None}
    norm, acc, avg, overall = score.scores(qs, preds)
    # one right of two four-option questions: (100 + (-100/3)) / 2
    assert norm == {'A1': 33.33, 'B1': 33.33} and acc == {'A1': 50.0, 'B1': 50.0}
    assert avg == 33.33 and overall == 50.0


class Scripted(BaseHTTPRequestHandler):
    replies = []
    bodies = []

    def do_POST(self):
        Scripted.bodies.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
        content, finish = Scripted.replies.pop(0)
        data = json.dumps({'model': 'm', 'choices': [{'message': {'content': content}, 'finish_reason': finish}]})
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data.encode())

    def log_message(self, *args):
        pass


def ask(replies, thinking=True):
    server = HTTPServer(('127.0.0.1', 0), Scripted)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Scripted.replies, Scripted.bodies = list(replies), []
    args = SimpleNamespace(base_url=f'http://127.0.0.1:{server.server_port}/v1', model='m', thinking=thinking,
                           sampling={'temperature': 1.0}, sampling_direct={'temperature': 0.7}, prompt='cot',
                           input='text', max_tokens=16384, seed=0, timeout=10)
    try:
        return run_vllm.Client(args)(Q), Scripted.bodies
    finally:
        server.shutdown()


def test_reply_after_thinking():
    row, bodies = ask([('reasoning about A...</think>\n\nAnswer: B', 'stop')])
    assert (row['prediction'], row['answered_by'], len(bodies)) == ('B', 'reply', 1)
    assert bodies[0]['max_tokens'] == 16384 and bodies[0]['chat_template_kwargs'] == {'enable_thinking': True}
    assert bodies[0]['messages'][0]['content'][0]['text'].endswith(common.load_prompt('cot')['closing'])


def test_budget_forcing():
    row, bodies = ask([('long reasoning, maybe A', 'length'), (' **C**.', 'stop')])
    assert (row['prediction'], row['answered_by']) == ('C', 'budget_forcing')
    assert bodies[1]['continue_final_message'] and bodies[1]['messages'][-1]['content'].endswith(run_vllm.FORCED)


def test_declared_without_closing_tag():
    row, bodies = ask([('reasoning...\nAnswer: D', 'stop')])
    assert (row['prediction'], row['answered_by'], len(bodies)) == ('D', 'declared', 1)


def test_direct_reask_and_followup():
    row, bodies = ask([('thinking</think>\n\nI am not sure.', 'stop'), ('Hmm.', 'stop'), ('A', 'stop')])
    assert (row['prediction'], row['answered_by']) == ('A', 'letter_followup')
    direct = bodies[1]
    assert direct['max_tokens'] == 64 and direct['temperature'] == 0.7
    assert direct['chat_template_kwargs'] == {'enable_thinking': False}
    assert direct['messages'][0]['content'][0]['text'].endswith(common.ANSWER_ONLY)


def test_no_thinking():
    row, bodies = ask([('B', 'stop')], thinking=False)
    assert (row['prediction'], len(bodies)) == ('B', 1)
    assert bodies[0]['max_tokens'] == 64 and bodies[0]['temperature'] == 1.0
