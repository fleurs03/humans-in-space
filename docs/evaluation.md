# Evaluation reference

Run the examples from the repository root. For installation and a first run, see the [quick start](../README.md#quick-start).

## Data format

The question file and clips will be available separately. The [project page](https://hispace-bench.github.io/) tracks data availability. Each clip is cut from
its source dataset and stays subject to that dataset's license and terms of use (see the data release's
`LICENSE.md`). The release folder looks like

```
hispace/
  questions.jsonl   6,000 questions, one JSON object per line
  taxonomy.json     families, tasks, forms and the two attributes below
  videos/           MP4 clips, named by the first 16 hex digits of their SHA-256
```

Each line of `questions.jsonl`:

```json
{"id": "A1-0001", "family": "A", "type": "A1", "form": "endpoints",
 "question": "Where is the console table relative to the person in the black motion-capture suit at the very start and at the very end of the video? Judge directions from their body, with front defined by where their torso faces.",
 "options": [{"letter": "A", "text": "To their left at the start; to their left at the end."},
             {"letter": "B", "text": "In front of them at the start; to their left at the end."},
             {"letter": "C", "text": "To their left at the start; behind them at the end."},
             {"letter": "D", "text": "In front of them at the start; behind them at the end."}],
 "answer": "B", "video": "videos/a2a67f13f88805c1.mp4", "duration_sec": 16.0,
 "dataset": "ADT", "camera": "moving", "time_class": "moment", "reference_frame": "body"}
```

`video` is relative to the folder of `questions.jsonl`; `form` names the variant of the task (null for single-form
tasks); `camera` is `fixed` or `moving`; `time_class` is `moment`, `process`, `history` or `beyond` (the class of
the question's temporal operator) and `reference_frame` is `body`, `travel`, `eyes` or `none`.

## API options and resuming runs

The older spelling `--protocol vllm` selects `--backend vllm --protocol chat-completions`. Use `--config` to apply a paper preset and override individual settings with explicit flags.

For a vLLM server, use the optional `VLLM_API_KEY`. On the generic backend the official Responses and GenAI
endpoints use `OPENAI_API_KEY` and `GEMINI_API_KEY`, respectively. Generic Chat accepts `CHAT_API_KEY`.
For a custom authenticated endpoint, set `--base-url` and pass a variable name with `--api-key-env MY_SERVICE_KEY`.
Chat can take a comma-separated list of servers serving the same model. `--no-thinking` uses the letter-only
prompt and, on vLLM Chat, disables thinking in the chat template. See `python eval/run.py --help` for all
options. The original per-protocol entry points still work.

Each run writes predictions to `--out` and records the resolved model, backend, protocol, input, generation settings and question-file digest in the adjacent `.run.json`. Rerun the same command to continue. Use a separate output for a new condition. `--ids` can extend a run on the same question file. To resume a prediction file created before run metadata was introduced, verify its original settings and pass `--resume-legacy`.

## In-process inference and scoring

Write one JSON object per line with the public question ID and the predicted option letter. Use `null` for an unparseable answer. The scorer joins by ID, accepts additional fields and counts missing answers as wrong. To match the paper's frame protocol in a custom loader, use `fps2_count`, `sample_frames` and `prompt_text` in `eval/common.py`.

```json
{"id":"A1-0001","prediction":"B"}
```

```bash
python eval/score.py --questions hispace/questions.jsonl preds/my-model.jsonl
```

For a model loaded in your own Python process, this minimal direct-answer loop takes your inference function as an argument. Run it from the repository root. The callback receives an ordered list of (seconds, RGB image) pairs and the complete question prompt.

```python
import json
from pathlib import Path
from eval.common import (ANSWER_ONLY, FRAMES_LEAD, fps2_count, letters_of,
                         load_questions, parse, prompt_text, sample_frames)

def evaluate_local(question_file, output_file, generate):
    with Path(output_file).open("x", encoding="utf-8") as output:
        for q in load_questions(question_file):
            frames = sample_frames(q["video"], fps2_count(q))
            rgb_frames = [(t, image[:, :, ::-1].copy()) for t, image in frames]
            prompt = prompt_text(q, FRAMES_LEAD.format(len(frames)), ANSWER_ONLY)
            reply = generate(rgb_frames, prompt)
            prediction = parse(reply, letters_of(q))
            output.write(json.dumps({"id": q["id"], "prediction": prediction}) + "\n")
```

The default output includes the chance-normalized mean over the 16 tasks, overall raw accuracy and per-task scores. Use `--by` for other groupings, `--bootstrap 2000` for within-task resampling and `--json` to save the numbers.

## Paper evaluation protocol

- **Input.** The clip at 2 frames per second, the first and the last frame included: `ceil(2 * duration_sec) + 1`
  frames spread evenly over the clip, never more than the clip has. Open models get the whole clip through vLLM's
  video input with that frame count in `media_io_kwargs`; vLLM's Qwen-VL loader (Qwen3.x, Qwen3-VL, Qwen2.5-VL and
  their fine-tunes) reads only the frame rate and takes `floor(2 * duration_sec)` frames. GPT models get the frames
  as images (long side at most 768 px), each after a text part with its time (`t = 1.5 s`); Gemini gets the MP4 file
  with `videoMetadata.fps = 2` at its default media resolution.
- **Prompt.**

  ```
  Watch the video and answer the multiple-choice question.

  Question: <question>
  Options:
  A. <text>
  B. <text>
  ...

  <closing>
  ```

  GPT models' lead reads "The images are N frames sampled uniformly over the video, in order, each labelled with its
  time. Answer the multiple-choice question about the video." Thinking requests close with the chain-of-thought
  instruction of MMMU-Pro, "The last line of your response should be of the following format: 'Answer: $LETTER'
  (without quotes) where LETTER is one of options. Think step by step before answering."; requests without thinking
  close with "Answer with the option letter only." InternVL3.5 and VST-7B-RL think only under their own system prompt,
  which they get (`configs/prompts.json`).
- **Decoding.** Each model uses the sampling of its model card or `generation_config.json`, its thinking mode and a
  fixed seed (0) (`configs/models.json`). Thinking requests may use 16,384 output tokens, requests without thinking
  64. API models are asked at reasoning effort / thinking level high with 16,384 output tokens for reasoning and reply
  together, and no sampling parameter.
- **Answer.** The letter is read from the reply after the thinking (`parse` in `eval/common.py`). A thinking that
  reaches the budget is closed with `</think>` and the model answers right after "The answer is" (budget forcing, 8
  tokens). A thinking reply without a letter is asked again directly (letter-only closing); a direct reply without
  one gets one follow-up turn asking for the letter. A reply without a letter after that, and an API response cut at
  its output limit, count as wrong. The vLLM client records how it obtained the letter (`answered_by`).
- **Score.** A question scores `100 * (c - 1/K) / (1 - 1/K)` (c = 1 if right, K options), a task the mean over its
  questions, and Avg the unweighted mean over the 16 tasks. Scores are rounded to two decimals, task scores before
  Avg is taken, as in the paper's tables. The 95% intervals resample the questions within each task (2,000
  resamples, seed 0).

### Larger thinking budget

The paper also reports each model with its cut responses asked again at 32,768 tokens (InternVL3.5: the largest
budget its context allows, `large_budget` in `configs/models.json`). Ask those questions again into a second file
and let it replace the first run's rows:

```bash
python -c "import json; [print(r['id']) for r in map(json.loads, open('preds/Qwen3.8-27B.jsonl')) if r.get('finish_reason') == 'length']" > cut.txt
python eval/run_vllm.py --questions hispace/questions.jsonl --config Qwen3.8-27B --max-tokens 32768 --ids cut.txt \
    --base-url http://localhost:8000/v1 --out preds/Qwen3.8-27B_32k.jsonl      # serve with --max-model-len 65536
python eval/score.py --questions hispace/questions.jsonl preds/Qwen3.8-27B.jsonl --rerun preds/Qwen3.8-27B_32k.jsonl
```

## Model settings

`configs/models.json` contains the evaluation settings for the 33 models in the paper. Each entry records the
model ID, backend, reasoning mode, decoding settings, prompt style and token budget where applicable. For models
served on NVIDIA H20 GPUs, it also records the `vllm serve` arguments used with vLLM 0.32.0.

```bash
python -c "import json; c = {r['name']: r for r in json.load(open('configs/models.json'))}['Qwen3.5-397B-A17B-FP8']; print(c['model'], c['vllm_args'])"
vllm serve Qwen/Qwen3.5-397B-A17B-FP8 --tensor-parallel-size 8 --enable-expert-parallel --moe-backend triton \
    --max-model-len 32768 --trust-request-mm-kwargs
```

Notes:
- Gemma-4 is served with `--attention-backend TRITON_ATTN`; on H20 GPUs vLLM 0.32 otherwise runs it on FlashAttention 4.
- `Qwen3.8-27B-text-only` is the text-only control (the question without the video, `--input text`), and
  `SpaceR-direct` is SpaceR answering without reasoning; SpaceR itself is asked to reason, as its paper does on
  spatial benchmarks.
- Video-R1-7B's `preprocessor_config.json` names `Qwen2_5_VLImageProcessor`, which `transformers` does not have;
  replace it with `Qwen2VLImageProcessor` (the class Qwen2.5-VL uses) before serving.
- Video-R1, SpaceR and Qwen2.5-VL-7B need `--max-num-batched-tokens 32768`, which also sets vLLM's encoder cache:
  at the default the longest clips' video tokens do not fit.
