"""Evaluate a video model using a paper preset or an explicit API protocol."""
import argparse
import json
import os

from common import load_config, load_prompt, load_questions, run_all
from run_session import evaluation_output

PAPER_ROUTES = {'vllm': ('vllm', 'chat-completions'), 'openai': ('generic', 'responses'),
               'gemini': ('generic', 'genai')}
PROTOCOLS = ('chat-completions', 'responses', 'genai')
INPUTS = ('native-video', 'timestamped-frames', 'text')


def json_object(value):
    data = json.loads(value)
    if not isinstance(data, dict):
        raise argparse.ArgumentTypeError('expected a JSON object')
    return data


def positive_int(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return n


def parse_args(argv=None, legacy=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--questions', required=True, help='release questions.jsonl')
    p.add_argument('--out', required=True, help='resumable per-question predictions JSONL')
    p.add_argument('--resume-legacy', action='store_true', dest='legacy_resume',
                   help='resume a pre-metadata prediction file with the supplied settings')
    p.add_argument('--ids', help='optional whitespace-separated question IDs')
    p.add_argument('--config', help='paper preset from configs/models.json')
    p.add_argument('--model', help='model ID accepted by the server')
    p.add_argument('--backend', choices=('generic', 'vllm'), help='serving backend')
    p.add_argument('--protocol', choices=(*PROTOCOLS, 'vllm'),
                   help='wire protocol; vllm is an alias for --backend vllm --protocol chat-completions')
    p.add_argument('--input', choices=(*INPUTS, 'video'), help='video is an alias for native-video')
    p.add_argument('--base-url', help='API root; chat clients also accept comma-separated servers')
    p.add_argument('--api-key-env', help='environment variable containing a credential for this endpoint')
    p.add_argument('--thinking', action=argparse.BooleanOptionalAction, default=None,
                   help='use the reasoning prompt, or request a direct answer with --no-thinking')
    p.add_argument('--prompt', help='reasoning prompt style from configs/prompts.json')
    p.add_argument('--max-tokens', '--max-output-tokens', type=positive_int, dest='budget')
    p.add_argument('--reasoning-effort', help='Responses or generic Chat reasoning effort')
    p.add_argument('--thinking-level', help='GenAI thinking level')
    p.add_argument('--media-resolution', help='GenAI media resolution')
    p.add_argument('--sampling', type=json_object, help='Chat decoding options as a JSON object')
    p.add_argument('--sampling-direct', type=json_object, help='vLLM direct re-ask decoding options')
    p.add_argument('--seed', type=int, help='Chat decoding seed')
    p.add_argument('--threads', type=positive_int)
    p.add_argument('--timeout', type=positive_int, help='per-request timeout in seconds')
    p.add_argument('--attempts', type=positive_int, help='maximum HTTP attempts per request')
    a = p.parse_args(argv)
    a.legacy_resume = a.legacy_resume or legacy is not None
    config = load_config(a.config) if a.config else {}
    paper_backend = config.get('backend')
    if legacy and paper_backend and legacy != paper_backend:
        p.error('this preset uses a different backend; use eval/run.py --config ' + a.config)
    default_backend, default_protocol = PAPER_ROUTES.get(paper_backend or legacy, (None, None))
    if a.protocol == 'vllm':
        if a.backend == 'generic':
            p.error('--protocol vllm conflicts with --backend generic; select --protocol chat-completions')
        a.backend, a.protocol = 'vllm', 'chat-completions'
    if not (a.backend or a.protocol or default_protocol):
        p.error('specify --backend, --protocol or --config')
    a.backend = a.backend or default_backend or 'generic'
    a.protocol = a.protocol or default_protocol or 'chat-completions'
    a.vllm_extensions = (a.backend, a.protocol) == ('vllm', 'chat-completions')
    a.model = a.model or config.get('model')
    if not a.model:
        p.error('specify --model or --config')
    input_default = 'native-video' if a.protocol == 'genai' or a.vllm_extensions else 'timestamped-frames'
    a.input = a.input or config.get('input', input_default)
    if a.input == 'video':
        a.input = 'native-video'
    if a.protocol == 'responses' and a.input == 'native-video':
        p.error('the Responses adapter supports timestamped-frames and text; select --input timestamped-frames')
    if a.protocol != 'chat-completions' and any(v is not None for v in (a.sampling, a.sampling_direct, a.seed)):
        p.error('--sampling, --sampling-direct and --seed require a Chat transport')
    if a.sampling_direct is not None and not a.vllm_extensions:
        p.error('--sampling-direct requires --backend vllm with --protocol chat-completions')
    if (a.thinking_level or a.media_resolution) and a.protocol != 'genai':
        p.error('--thinking-level and --media-resolution require --protocol genai')
    if a.reasoning_effort and (a.protocol == 'genai' or a.vllm_extensions):
        p.error('--reasoning-effort requires responses or generic chat-completions')
    if a.thinking is False and (a.reasoning_effort or a.thinking_level or a.prompt):
        p.error('--no-thinking cannot be combined with an explicit reasoning option')
    # For a new model the provider receives its usual generation settings.
    # vLLM preserves the historical reasoning/answer-extraction path.
    if a.thinking is None:
        reasoning_requested = bool(a.reasoning_effort or a.thinking_level or a.prompt)
        a.thinking = reasoning_requested or config.get('thinking', True)
    a.prompt = a.prompt or config.get('prompt') or 'cot'
    try:
        load_prompt(a.prompt)
    except KeyError:
        p.error('unknown prompt style: ' + a.prompt)
    # Paper Chat presets can contain vLLM-only decoding fields.
    preset = config if (a.backend, a.protocol) == (default_backend, default_protocol) else {}
    a.sampling = a.sampling if a.sampling is not None else preset.get('sampling')
    a.sampling_direct = a.sampling_direct if a.sampling_direct is not None else preset.get('sampling_direct', a.sampling)
    if a.seed is None and a.vllm_extensions:
        a.seed = 0
    default_budget = 16384 if a.thinking else 64
    a.max_tokens = a.max_output_tokens = a.budget or config.get('max_output_tokens', default_budget)
    reasoning_preset = config if a.protocol == default_protocol else {}
    if a.reasoning_effort is None and a.protocol == 'responses' and a.thinking:
        a.reasoning_effort = reasoning_preset.get('reasoning_effort', 'high' if legacy == 'openai' else None)
    if a.thinking_level is None and a.protocol == 'genai' and a.thinking:
        a.thinking_level = reasoning_preset.get('reasoning_effort', 'high' if legacy == 'gemini' else None)
    is_chat = a.protocol == 'chat-completions'
    a.threads = a.threads or (16 if is_chat else 8)
    a.timeout = a.timeout or (1800 if is_chat else 1200)
    a.attempts = a.attempts or (1 if is_chat else 3)
    if not a.base_url:
        if a.backend == 'vllm':
            a.base_url = 'http://localhost:8000' if a.protocol == 'genai' else 'http://localhost:8000/v1'
        elif a.protocol == 'responses':
            a.base_url = os.getenv('OPENAI_BASE_URL') or 'https://api.openai.com/v1'
        elif a.protocol == 'genai':
            a.base_url = os.getenv('GEMINI_BASE_URL') or 'https://generativelanguage.googleapis.com'
        else:
            a.base_url = 'http://localhost:8000/v1'
    return a


def main(argv=None, legacy=None):
    a = parse_args(argv, legacy)
    if a.protocol == 'chat-completions':
        from run_vllm import Client
    elif a.protocol == 'responses':
        from run_gpt import Client
    else:
        from run_gemini import Client
    client = Client(a)
    questions = load_questions(a.questions, a.ids)
    with evaluation_output(a):
        status = run_all(questions, client, a.out, a.threads)
    raise SystemExit(status)


if __name__ == '__main__':
    main()
