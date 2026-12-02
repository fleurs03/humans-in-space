"""Evaluate through Gemini generateContent using native video, time-stamped frames or text."""
from urllib.parse import quote

from common import letters_of, load_prompt, parse
from media import input_mode, question_parts
from transport import api_key, post_json


class Client:
    def __init__(self, args):
        self.args = args
        self.mode = input_mode(getattr(args, 'input', 'native-video'))
        self.thinking = getattr(args, 'thinking', True)
        self.prompt = load_prompt(args.prompt if self.thinking else None)
        key = api_key(args, 'GEMINI_API_KEY', 'generativelanguage.googleapis.com')
        self.headers = {}
        if key:
            if getattr(args, 'backend', None) == 'vllm':
                self.headers['Authorization'] = f'Bearer {key}'
            else:
                self.headers['x-goog-api-key'] = key
        base = args.base_url.rstrip('/')
        if not base.endswith(('/v1beta', '/v1', '/v1alpha')):
            base += '/v1beta'
        model = quote(args.model.removeprefix('models/'), safe='')
        self.url = f'{base}/models/{model}:generateContent'

    def body(self, q):
        parts = question_parts(q, self.prompt['closing'], self.mode, 'genai')
        config = {'maxOutputTokens': self.args.max_output_tokens}
        if self.thinking and self.args.thinking_level:
            config['thinkingConfig'] = {'thinkingLevel': self.args.thinking_level}
        if self.args.media_resolution:
            config['mediaResolution'] = self.args.media_resolution
        body = {'contents': [{'role': 'user', 'parts': parts}], 'generationConfig': config}
        if self.prompt.get('system'):
            body['systemInstruction'] = {'parts': [{'text': self.prompt['system']}]}
        return body

    def post(self, body):
        return post_json(self.url, body, self.headers, self.args.timeout, self.args.attempts)

    def __call__(self, q):
        reply = self.post(self.body(q))
        candidates = reply.get('candidates') or []
        if not candidates:
            if (reply.get('promptFeedback') or {}).get('blockReason'):
                return {'prediction': None, 'finish_reason': 'blocked', 'content': '',
                        'model': reply.get('modelVersion'), 'usage': reply.get('usageMetadata')}
            raise RuntimeError('generateContent returned no candidate')
        candidate = candidates[0]
        parts = (candidate.get('content') or {}).get('parts') or []
        content = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
        finish = candidate.get('finishReason')
        prediction = None if finish == 'MAX_TOKENS' else parse(content, letters_of(q))
        return {'prediction': prediction, 'model': reply.get('modelVersion'),
                'finish_reason': 'length' if finish == 'MAX_TOKENS' else finish, 'content': content,
                'usage': reply.get('usageMetadata')}


def main():
    from run import main as run
    return run(legacy='gemini')


if __name__ == '__main__':
    raise SystemExit(main())
