"""Evaluate through the Responses API using time-stamped frames or text."""
from common import letters_of, load_prompt, parse
from media import input_mode, question_parts
from transport import api_key, post_json


def request_input(q, closing, mode='timestamped-frames'):
    return [{'role': 'user', 'content': question_parts(q, closing, mode, 'responses')}]


def output_text(response):
    """Use final-answer messages when the model emits separate commentary."""
    messages = [i for i in response.get('output') or [] if i.get('type') == 'message']
    final = [m for m in messages if m.get('phase') == 'final_answer'] or messages
    return ''.join(c.get('text', '') for m in final for c in m.get('content') or [] if c.get('type') == 'output_text')


class Client:
    def __init__(self, args):
        self.args = args
        self.mode = input_mode(getattr(args, 'input', 'timestamped-frames'))
        if self.mode not in ('text', 'timestamped-frames'):
            raise ValueError('Responses supports timestamped-frames or text')
        self.thinking = getattr(args, 'thinking', True)
        self.prompt = load_prompt(args.prompt if self.thinking else None)
        key = api_key(args, 'OPENAI_API_KEY', 'api.openai.com')
        self.headers = {'Authorization': f'Bearer {key}'} if key else {}

    def post(self, body):
        return post_json(self.args.base_url.rstrip('/') + '/responses', body, self.headers, self.args.timeout,
                         self.args.attempts)

    def body(self, q):
        a = self.args
        body = {'model': a.model, 'input': request_input(q, self.prompt['closing'], self.mode),
                'max_output_tokens': a.max_output_tokens, 'store': False}
        if self.thinking and a.reasoning_effort:
            body['reasoning'] = {'effort': a.reasoning_effort}
        if self.prompt.get('system'):
            body['instructions'] = self.prompt['system']
        return body

    def __call__(self, q):
        response = self.post(self.body(q))
        if response.get('error') or response.get('status') in ('failed', 'cancelled', 'queued', 'in_progress'):
            raise RuntimeError(f"Responses request did not complete (status {response.get('status')!r})")
        content = output_text(response)
        incomplete = response.get('status') == 'incomplete'
        prediction = None if incomplete else parse(content, letters_of(q))
        usage = {k: v for k, v in (response.get('usage') or {}).items() if k != 'attribution'}
        return {'prediction': prediction, 'model': response.get('model'), 'status': response.get('status'),
                'finish_reason': 'length' if incomplete else 'stop', 'content': content, 'usage': usage}


def main():
    from run import main as run
    return run(legacy='openai')


if __name__ == '__main__':
    raise SystemExit(main())
