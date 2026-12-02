"""Evaluate via Chat Completions, including the vLLM options used in the paper."""
import itertools
import threading
from urllib.error import HTTPError

from common import ANSWER_ONLY, LETTER_ONLY, declared, fps2_count, letters_of, load_prompt, parse
from media import input_mode, question_parts
from transport import api_key, post_json

FORCED = '\n</think>\n\nThe answer is'


class Client:
    def __init__(self, args):
        self.args = args
        self.endpoints = itertools.cycle(part.strip() for part in args.base_url.split(','))
        self.lock = threading.Lock()
        self.vllm = getattr(args, 'vllm_extensions', True)
        self.mode = input_mode(args.input)
        self.prompt = load_prompt(args.prompt if args.thinking else None)
        key = api_key(args, 'VLLM_API_KEY' if self.vllm else 'CHAT_API_KEY')
        self.headers = {'Authorization': f'Bearer {key}'} if key else {}

    def post(self, endpoint, body):
        return post_json(endpoint.rstrip('/') + '/chat/completions', body, self.headers, self.args.timeout,
                         getattr(self.args, 'attempts', 1))

    def request(self, q, thinking, system):
        a = self.args
        closing = self.prompt['closing'] if thinking else ANSWER_ONLY
        content = question_parts(q, closing, self.mode, 'chat-completions')
        sampling = (a.sampling if thinking or not a.thinking else a.sampling_direct) or {}
        system_message = self.prompt.get('system') if system else None
        messages = [{'role': 'system', 'content': system_message}] if system_message else []
        messages.append({'role': 'user', 'content': content})
        body = {**sampling, 'model': a.model, 'messages': messages}
        if a.seed is not None:
            body['seed'] = a.seed
        if self.vllm:
            body['max_tokens'] = a.max_tokens if thinking else 64
            if not thinking and not a.thinking and getattr(a, 'budget', None) is not None:
                body['max_tokens'] = a.budget
            body['chat_template_kwargs'] = {'enable_thinking': thinking}
            if self.mode == 'native-video':
                n = fps2_count(q)
                body['mm_processor_kwargs'] = {'num_frames': n, 'fps': None}
                body['media_io_kwargs'] = {'video': {'num_frames': n}}
        else:
            body['max_completion_tokens'] = a.max_tokens
            if thinking and getattr(a, 'reasoning_effort', None):
                body['reasoning_effort'] = a.reasoning_effort
        return body

    def __call__(self, q):
        with self.lock:
            endpoint = next(self.endpoints)
        letters, thinking = letters_of(q), self.args.thinking
        body = self.request(q, thinking, thinking)
        raw = self.post(endpoint, body)
        choice = raw['choices'][0]
        message = choice['message']
        content = message.get('content') or ''
        reasoning = message.get('reasoning_content') or message.get('reasoning')
        row = {'model': raw.get('model'), 'finish_reason': choice.get('finish_reason'), 'content': content,
               'usage': raw.get('usage')}
        if reasoning:
            row['reasoning'] = reasoning

        if not self.vllm:
            # Chat APIs return the assistant's final content separately from any reasoning.
            reply = content.rsplit('</think>', 1)[-1]
            prediction = parse(reply, letters) if row['finish_reason'] == 'stop' else None
            return {'prediction': prediction, 'answered_by': 'reply', **row}

        reply = content
        if thinking and not reasoning:
            _, marker, after = content.rpartition('</think>')
            reply = after if marker else None
        prediction, answered_by = parse(reply, letters), 'reply'
        if prediction is None and thinking and row['finish_reason'] == 'stop':
            prediction, answered_by = declared(content, letters), 'declared'
        if prediction is None and reply is None:
            follow = {**body, 'max_tokens': 8, 'add_generation_prompt': False, 'continue_final_message': True,
                      'messages': body['messages'] + [{'role': 'assistant', 'content': content.rstrip() + FORCED}]}
            try:
                row['forced_content'] = self.post(endpoint, follow)['choices'][0]['message'].get('content')
            except HTTPError as error:
                # Some chat templates cannot continue an unfinished assistant message.
                if error.code != 400 or b'continue_final_message' not in error.read(8192):
                    raise
                row['forced_content'] = None
            prediction, answered_by = parse(FORCED + (row['forced_content'] or ''), letters), 'budget_forcing'
        if prediction is None and thinking:
            body = self.request(q, False, True)
            row['direct_content'] = self.post(endpoint, body)['choices'][0]['message'].get('content')
            prediction, answered_by = parse(row['direct_content'], letters), 'direct_reask'
        if prediction is None:
            last = row.get('direct_content', reply)
            follow = {**body, 'max_tokens': 8, 'messages': body['messages'] + [
                {'role': 'assistant', 'content': last or ''}, {'role': 'user', 'content': LETTER_ONLY}]}
            row['followup_content'] = self.post(endpoint, follow)['choices'][0]['message'].get('content')
            prediction, answered_by = parse(row['followup_content'], letters), 'letter_followup'
        return {'prediction': prediction, 'answered_by': answered_by, **row}


def main():
    from run import main as run
    return run(legacy='vllm')


if __name__ == '__main__':
    raise SystemExit(main())
