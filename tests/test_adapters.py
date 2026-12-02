"""Exercise media encodings, reply handling and provider-scoped credentials without network requests."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
import media
import run_gemini
import run_gpt
import run_vllm


def options(**overrides):
    values = dict(model='example', base_url='http://localhost:9000', timeout=5, attempts=1, api_key_env=None,
                  max_tokens=100, max_output_tokens=100, seed=None, input='text', prompt='cot', thinking=True,
                  vllm_extensions=False, reasoning_effort=None, thinking_level=None, media_resolution=None,
                  sampling=None, sampling_direct=None)
    return SimpleNamespace(**{**values, **overrides})


QUESTION = {'id': 'test', 'question': 'Which option?', 'options': [{'letter': x, 'text': x} for x in 'ABCD'],
            'duration_sec': 1.0, 'video': 'clip.mp4'}


@pytest.mark.parametrize('mode', ['native-video', 'timestamped-frames', 'text'])
def test_chat_and_genai_media(mode, monkeypatch):
    monkeypatch.setattr(media, 'fps2_count', lambda _: 2)
    monkeypatch.setattr(media, 'sample_frames', lambda path, n: [(0, 'first'), (1, 'last')])
    monkeypatch.setattr(media, 'jpeg_base64', lambda frame: frame)
    monkeypatch.setattr(media, 'file_base64', lambda path: 'video-data')
    chat = run_vllm.Client(options(input=mode)).request(QUESTION, True, True)
    gemini = run_gemini.Client(options(input=mode)).body(QUESTION)
    parts = chat['messages'][0]['content']
    gemini_parts = gemini['contents'][0]['parts']
    assert parts[-1]['text'] == gemini_parts[-1]['text']
    assert 'chat_template_kwargs' not in chat and 'media_io_kwargs' not in chat
    assert 'reasoning_effort' not in chat and 'thinkingConfig' not in gemini['generationConfig']
    if mode == 'native-video':
        assert parts[0]['video_url']['url'] == 'data:video/mp4;base64,video-data'
        assert gemini_parts[0]['videoMetadata'] == {'fps': 2}
        assert gemini_parts[0]['inlineData']['data'] == 'video-data'
    elif mode == 'timestamped-frames':
        responses = run_gpt.Client(options(input=mode)).body(QUESTION)['input'][0]['content']
        for index, (timestamp, jpeg) in enumerate([('t = 0.0 s', 'first'), ('t = 1.0 s', 'last')]):
            text_index, image_index = 2 * index, 2 * index + 1
            assert parts[text_index]['text'] == gemini_parts[text_index]['text'] == responses[text_index]['text'] == timestamp
            assert parts[image_index]['image_url']['url'] == responses[image_index]['image_url'] == 'data:image/jpeg;base64,' + jpeg
            assert gemini_parts[image_index]['inlineData'] == {'mimeType': 'image/jpeg', 'data': jpeg}
        assert parts[-1]['text'] == responses[-1]['text']
    else:
        assert len(parts) == len(gemini_parts) == 1


def test_responses_rejects_native_video():
    with pytest.raises(ValueError, match='timestamped-frames'):
        run_gpt.Client(options(input='native-video'))


@pytest.mark.parametrize('finish,expected', [('stop', 'C'), ('length', None)])
def test_generic_chat_reads_final_content(finish, expected, monkeypatch):
    client = run_vllm.Client(options())
    monkeypatch.setattr(client, 'post', lambda endpoint, body: {
        'choices': [{'finish_reason': finish, 'message': {'content': 'C', 'reasoning_content': 'A or B?'}}],
    })
    assert client(QUESTION)['prediction'] == expected


@pytest.mark.parametrize('truncated,expected', [(False, 'C'), (True, None)])
def test_responses_and_genai_final_answer(truncated, expected, monkeypatch):
    def message(phase, answer):
        return {'type': 'message', 'phase': phase, 'content': [{'type': 'output_text', 'text': answer}]}
    client = run_gpt.Client(options())
    monkeypatch.setattr(client, 'post', lambda body: {
        'status': 'incomplete' if truncated else 'completed',
        'output': [message('commentary', 'A'), message('final_answer', 'C')],
    })
    assert client(QUESTION)['prediction'] == expected
    client = run_gemini.Client(options())
    monkeypatch.setattr(client, 'post', lambda body: {'candidates': [{
        'content': {'parts': [{'text': 'A', 'thought': True}, {'text': 'C'}]},
        'finishReason': 'MAX_TOKENS' if truncated else 'STOP',
    }]})
    assert client(QUESTION)['prediction'] == expected


def test_endpoint_scoped_credentials(monkeypatch):
    for name in ('VLLM_API_KEY', 'CHAT_API_KEY'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('OPENAI_API_KEY', 'test-official')
    monkeypatch.setenv('GEMINI_API_KEY', 'test-official')
    monkeypatch.setenv('MY_GATEWAY_KEY', 'test-gateway')
    for adapter in (run_vllm.Client, run_gpt.Client, run_gemini.Client):
        assert adapter(options()).headers == {}
        assert any('test-gateway' in value for value in adapter(options(api_key_env='MY_GATEWAY_KEY')).headers.values())
    assert run_vllm.Client(options(vllm_extensions=True)).headers == {}
    monkeypatch.setenv('VLLM_API_KEY', 'test-local')
    assert run_vllm.Client(options(vllm_extensions=True)).headers == {'Authorization': 'Bearer test-local'}
    assert 'Authorization' in run_gpt.Client(options(base_url='https://api.openai.com/v1')).headers
    assert 'x-goog-api-key' in run_gemini.Client(options(base_url='https://generativelanguage.googleapis.com')).headers


@pytest.mark.parametrize('adapter', [run_gpt.Client, run_gemini.Client])
def test_vllm_backend_credentials_across_protocols(monkeypatch, adapter):
    monkeypatch.setenv('VLLM_API_KEY', 'test-vllm')
    monkeypatch.setenv('OPENAI_API_KEY', 'test-official')
    monkeypatch.setenv('GEMINI_API_KEY', 'test-official')
    assert adapter(options(backend='vllm')).headers == {'Authorization': 'Bearer test-vllm'}


def test_vllm_explicit_direct_budget_applies_only_to_initial_request():
    client = run_vllm.Client(options(vllm_extensions=True, thinking=False, max_tokens=150, budget=150))
    assert client.request(QUESTION, False, False)['max_tokens'] == 150
    client = run_vllm.Client(options(vllm_extensions=True, thinking=True, max_tokens=150, budget=150))
    assert client.request(QUESTION, False, True)['max_tokens'] == 64


def test_vllm_native_video_supplies_frame_count(monkeypatch):
    monkeypatch.setattr(media, 'file_base64', lambda path: 'clip')
    monkeypatch.setattr(run_vllm, 'fps2_count', lambda q: 3)
    client = run_vllm.Client(options(vllm_extensions=True, input='native-video'))
    body = client.request(QUESTION, True, True)
    assert body['media_io_kwargs'] == {'video': {'num_frames': 3}}
    assert body['mm_processor_kwargs'] == {'num_frames': 3, 'fps': None}
    assert body['messages'][-1]['content'][0]['video_url']['url'] == 'data:video/mp4;base64,clip'
