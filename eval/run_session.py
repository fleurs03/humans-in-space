"""Keep resumable prediction files bound to the evaluation that produced them."""
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock, Timeout

from common import FPS, load_prompt


def repair_tail(path):
    """Complete a missing newline or drop a final interrupted JSON write."""
    if not path.exists() or not path.stat().st_size:
        return
    with path.open('rb+') as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b'\n':
            return
        end = f.tell()
        pos = end
        while pos:
            start = max(0, pos - 65536)
            f.seek(start)
            last_lf = f.read(pos - start).rfind(b'\n')
            if last_lf >= 0:
                pos = start + last_lf + 1
                break
            pos = start
        f.seek(pos)
        raw = f.read()
        try:
            json.loads(raw)
        except (ValueError, UnicodeError):
            f.truncate(pos)
            print('Removed the interrupted last prediction; its question will be retried.', file=sys.stderr)
        else:
            f.seek(end)
            f.write(b'\n')


def run_settings(args):
    fields = ('model', 'backend', 'protocol', 'vllm_extensions', 'input', 'thinking', 'max_output_tokens',
              'reasoning_effort', 'thinking_level', 'media_resolution', 'sampling', 'sampling_direct', 'seed')
    return {
        **{key: getattr(args, key) for key in fields},
        'prompt': load_prompt(args.prompt if args.thinking else None),
        'fps': FPS if (args.input == 'timestamped-frames' or
                       args.input == 'native-video' and (args.vllm_extensions or args.protocol == 'genai')) else None,
        'questions_sha256': hashlib.sha256(Path(args.questions).read_bytes()).hexdigest(),
    }


@contextmanager
def evaluation_output(args):
    path = Path(args.out)
    metadata = path.with_name(path.name + '.run.json')
    lock = path.with_name(path.name + '.lock')
    if Path(args.questions).resolve() in (path.resolve(), metadata.resolve(), lock.resolve()):
        raise SystemExit('use separate paths for questions and output')
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = run_settings(args)
    guard = FileLock(str(lock))
    try:
        guard.acquire(timeout=0)
    except Timeout:
        raise SystemExit('another evaluation is already writing ' + str(path))
    try:
        if metadata.exists():
            previous = json.loads(metadata.read_text())
            # Earlier run records identified the serving backend by its Chat extensions.
            if 'backend' not in previous and 'vllm_extensions' in previous:
                previous['backend'] = 'vllm' if previous['vllm_extensions'] else 'generic'
            changed = sorted(k for k in set(settings) | set(previous) if settings.get(k) != previous.get(k))
            if changed:
                raise SystemExit('existing predictions use different settings (' + ', '.join(changed)
                                 + '); choose a separate --out')
        else:
            if path.exists() and path.stat().st_size:
                if not getattr(args, 'legacy_resume', False):
                    raise SystemExit('prediction file has no saved run settings; use a fresh --out or '
                                     '--resume-legacy after confirming its model, protocol and questions')
                print('Resuming a legacy file using the supplied settings.', file=sys.stderr)
            with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as tmp:
                json.dump(settings, tmp, indent=2)
                tmp.write('\n')
            os.replace(tmp.name, metadata)
        repair_tail(path)
        yield
    finally:
        guard.release()
