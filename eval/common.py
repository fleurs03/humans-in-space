"""Shared pieces of the HiSpace evaluation: questions, frames, prompts, answer parsing, and resumable output."""
import base64
import json
import math
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FPS = 2.0
VIDEO_LEAD = 'Watch the video and answer the multiple-choice question.'
FRAMES_LEAD = ('The images are {} frames sampled uniformly over the video, in order, each labelled with its time. '
               'Answer the multiple-choice question about the video.')
TEXT_LEAD = ('The video this question refers to is not available. Based only on the text, choose the most likely '
             'answer to the multiple-choice question.')
ANSWER_ONLY = 'Answer with the option letter only.'
LETTER_ONLY = 'Reply with the option letter only.'


def load_questions(path, ids=None):
    """Questions of a questions.jsonl; `video` is made absolute (it is relative to the file's folder)."""
    path = Path(path)
    keep = set(Path(ids).read_text().split()) if ids else None
    questions = []
    for line in path.read_text().splitlines():
        q = json.loads(line)
        if keep is None or q['id'] in keep:
            q['video'] = str(path.parent / q['video'])
            questions.append(q)
    return questions


def load_config(name):
    """An entry of configs/models.json by name (case-insensitive)."""
    for row in json.loads((ROOT / 'configs' / 'models.json').read_text()):
        if row['name'].lower() == name.lower():
            return row
    raise SystemExit(f'no configuration named {name!r} in configs/models.json')


def load_prompt(name):
    """{'closing': ..., 'system': ... (optional)} of configs/prompts.json; letter-only when `name` is None."""
    if name is None:
        return {'closing': ANSWER_ONLY}
    return json.loads((ROOT / 'configs' / 'prompts.json').read_text())[name]


def prompt_text(q, lead, closing):
    options = '\n'.join(f'{o["letter"]}. {o["text"]}' for o in q['options'])
    return f'{lead}\n\nQuestion: {q["question"]}\nOptions:\n{options}\n\n{closing}'


def frame_count(path):
    import cv2
    video = cv2.VideoCapture(str(path))
    try:
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if not video.isOpened() or count < 1:
            raise ValueError(f'cannot read video frame count: {path}')
        return count
    finally:
        video.release()


def fps2_count(q):
    """Frames at 2 FPS with both ends of the clip included, never more than the clip has."""
    return min(math.ceil(q['duration_sec'] * FPS - 1e-6) + 1, frame_count(q['video']))


def sample_frames(path, n):
    """`n` frames spread evenly over the clip, both ends included: [(time in seconds, BGR image)]."""
    import cv2
    video = cv2.VideoCapture(str(path))
    try:
        total, fps = int(video.get(cv2.CAP_PROP_FRAME_COUNT)), video.get(cv2.CAP_PROP_FPS)
        if not video.isOpened() or total < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f'cannot read video frame count or rate: {path}')
        if not 1 <= n <= total:
            raise ValueError(f'requested {n} frames from a {total}-frame clip: {path}')
        picks = sorted({round(i * (total - 1) / max(1, n - 1)) for i in range(n)})
        wanted, kept = set(picks), {}
        for index in range(picks[-1] + 1):
            ok, image = video.read()
            if not ok:
                break
            if index in wanted:
                kept[index] = image
        if not kept:
            raise ValueError(f'no frames decoded: {path}')
        # A container may count a final frame that does not decode.
        last_frame = kept[max(kept)]
        return [(i / fps, kept.get(i, last_frame)) for i in picks]
    finally:
        video.release()


def jpeg_base64(image, side=768, quality=85):
    """The image with its long side at most `side` pixels, as base64 JPEG."""
    import cv2
    h, w = image.shape[:2]
    scale = min(1.0, side / max(h, w))
    image = cv2.resize(image, (round(w * scale), round(h * scale)))
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError('jpeg encoding failed')
    return base64.b64encode(data.tobytes()).decode()


def file_base64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


def parse(text, letters):
    """The option letter a reply gives, or None. A closing \\boxed{X} (or GLM's <|begin_of_box|>X<|end_of_box|>) is read
    first; then the patterns below in order, the last match of the first pattern that matches."""
    text = (text or '').strip()
    pattern = f'[{letters}]'
    boxed = re.findall(rf'(?:\\boxed\{{|<\|begin_of_box\|>)\s*\(?({pattern})\)?\s*(?:\}}|<\|end_of_box\|>)', text,
                       flags=re.IGNORECASE)
    if boxed:
        return boxed[-1].upper()
    for regex in (rf'^\(?({pattern})\)?[.:)]?\s*$', rf'answer\s*(?:is|:)?\s*\**\(?({pattern})\b',
                  rf'^\**\(?({pattern})[.:)]', rf'\b({pattern})[.)]'):
        found = re.findall(regex, text, flags=re.IGNORECASE | re.MULTILINE)
        if found:
            return found[-1].upper()
    # "the correct option is **A**." or "Correct Option: A": tried last, with the letter in upper case only.
    for regex in (rf'(?i:option|choice)\s*(?:(?i:is)|:)\W{{0,4}}\(?({pattern})\b',
                  rf'(?i:answer)\W{{0,6}}(?:(?i:is)\W{{0,4}})?\(?({pattern})\b'):
        found = re.findall(regex, text, flags=re.MULTILINE)
        if found:
            return found[-1]
    return None


DECLARED = re.compile(r'^\s*(?:Final\s+)?Answer\s*:\s*\**\s*([A-Z])\s*\**\s*[.!]?\s*$', re.I | re.M)


def declared(text, letters):
    """The letter of the reply's full `Answer: X` / `Final answer: X` lines when they all agree, else None."""
    found = {x.upper() for x in DECLARED.findall(text or '')} & set(letters)
    return found.pop() if len(found) == 1 else None


def letters_of(q):
    return ''.join(o['letter'] for o in q['options'])


def run_all(questions, ask, out, threads):
    """ask(q) -> row for every question without a row in `out` (JSONL, appended as rows finish, so a run that stops
    can be resumed). A question whose request fails is reported and left for the next run."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)['id'] for line in out.read_text().splitlines() if line.strip()}
    todo = [q for q in questions if q['id'] not in done]
    print(f'{len(questions)} questions, {len(done)} already answered, {len(todo)} to ask', flush=True)
    lock, failed = threading.Lock(), []

    def one(q):
        started = time.time()
        try:
            row = {'id': q['id'], **ask(q)}
        except Exception as exc:  # noqa: BLE001
            with lock:
                failed.append(q['id'])
                print(f'{q["id"]} failed: {type(exc).__name__}: {str(exc)[:300]}', file=sys.stderr, flush=True)
            return
        row['correct'] = row.get('prediction') == q['answer']
        row['latency_sec'] = round(time.time() - started, 1)
        with lock, out.open('a') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            print(q['id'], row.get('prediction'), q['answer'], row.get('finish_reason'), row['latency_sec'], flush=True)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, todo))
    print(f'finished; {len(failed)} failed (run again to retry them)', flush=True)
    return 1 if failed else 0
