<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/title-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/title.svg">
    <img src="assets/title.svg" alt="Humans in Space: Benchmarking Dynamic Human-Grounded Spatial Reasoning" width="100%">
  </picture>
</p>

<p align="center">
  <sub>Jiacheng Hua<sup>*</sup>, Yajing Gao<sup>*</sup>, Junqiao Wang, Jiaqi Hua, Haixin Cao, Zihan Xiao, Chi Zhang, Sen Cui, Miao Liu<sup>†</sup></sub><br>
  <sub>College of AI, Tsinghua University &nbsp;·&nbsp; <sup>*</sup> Equal contribution &nbsp;·&nbsp; <sup>†</sup> Corresponding author</sub>
</p>

<p align="center"><a href="https://arxiv.org/abs/2612.00948"><img src="https://img.shields.io/badge/arXiv-2612.00948-b31b1b.svg" alt="Paper: arXiv 2612.00948" /></a> <a href="https://hispace-bench.github.io/"><img src="https://img.shields.io/badge/Project-Page-2ea44f.svg" alt="Project page" /></a> <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="Code license: MIT" /></a></p>

<p align="center"><a href="#tasks">Tasks</a> &nbsp;·&nbsp; <a href="#quick-start">Quick start</a> &nbsp;·&nbsp; <a href="#evaluation">Evaluation</a> &nbsp;·&nbsp; <a href="#results">Results</a> &nbsp;·&nbsp; <a href="#citation">Citation</a></p>

## Overview

**Humans in Space (HiSpace)** studies how 3D spatial relations evolve with human motion, gaze, and interaction in
exocentric video. Every question anchors the spatial reference to a person's body, travel path, or viewpoint rather
than the external camera, with answers computed from synchronized 3D human and scene annotations.

**6,000 questions · 23.3 hours of video · 16 tasks · 11 datasets · 33 model configurations**

<p align="center"> <img src="assets/teaser.webp" alt="The five HiSpace task families illustrated on real videos of people moving through a scene." width="100%" /> </p>

This repository contains the evaluation code, the settings of every model configuration in the paper and their
per-question predictions. The questions and clips will be released separately; see the
[project page](https://hispace-bench.github.io/).

## Tasks

The 16 tasks form five families. Each row below is a real example, with outlined frames marking its temporal anchors.

<p align="center"> <img src="assets/overview.webp" alt="Task families with one real example each, the question counts by family and task, and the families each source dataset contributes to." width="100%" /> </p>

## Quick start

```bash
git clone https://github.com/fleurs03/humans-in-space.git
cd humans-in-space
python -m pip install -r requirements.txt
```

The commands below assume the data release's `hispace/questions.jsonl` and its sibling `hispace/videos/` directory.

**Reproduce the paper scores** from the saved predictions. This step only needs the question file.

```bash
python eval/score.py --questions hispace/questions.jsonl results/predictions/*.jsonl
```

**Evaluate a model** using a paper preset. For the local vLLM example, start the model server, then run the evaluator in a second terminal.

```bash
python -m pip install vllm==0.32.0
vllm serve Qwen/Qwen3.8-27B --max-model-len 32768 --trust-request-mm-kwargs --port 8000

# In a second terminal
python eval/run.py --questions hispace/questions.jsonl --config Qwen3.8-27B --out preds/qwen.jsonl
python eval/score.py --questions hispace/questions.jsonl preds/qwen.jsonl
```

## Evaluation

Choose the serving backend (`generic` or `vllm`), API protocol and input independently. For example, to send
timestamped frames to a vLLM server that exposes a multimodal Responses endpoint, run

```bash
python eval/run.py --questions hispace/questions.jsonl --model my-model --backend vllm \
    --base-url http://localhost:8000/v1 --protocol responses --input timestamped-frames --out preds/my-model.jsonl
```

| Protocol | Visual inputs | Paper setting |
|---|---|---|
| `chat-completions` | Timestamped frames, or MP4 on endpoints that accept `video_url` | Open models on vLLM receive MP4 with a requested frame count |
| `responses` | Timestamped frames | GPT receives interleaved time labels and images |
| `genai` | MP4 or timestamped frames | Gemini receives MP4 with a 2 FPS request |

All three clients also support `--input text` for blind evaluation. With `timestamped-frames`, the client samples
frames at 2 FPS and sends the same images and timestamps across protocols.
Rerun a command with the same output path to resume. To score predictions from your own inference code, write
one JSON object per line, such as `{"id":"A1-0001","prediction":"B"}`, and pass the file to `eval/score.py`.

[Data format](docs/evaluation.md#data-format) · [API options](docs/evaluation.md#api-options-and-resuming-runs) · [In-process inference](docs/evaluation.md#in-process-inference-and-scoring) · [Paper evaluation protocol](docs/evaluation.md#paper-evaluation-protocol)

## Results

Chance-normalized Avg over the 16 tasks for the 14 representative configurations in Table 2.
See the [project page leaderboard](https://hispace-bench.github.io/#leaderboard) for per-task scores across all
configurations, or run `eval/score.py` on `results/predictions/`.

<p align="center"> <img src="assets/results.webp" alt="Chance-normalized Avg scores over 16 tasks for 14 representative models in proprietary, open-weight, and spatial/video reasoning groups." width="100%" /> </p>

## Citation

```bibtex
@misc{hua2026humansinspace,
  title         = {Humans in Space: Benchmarking Dynamic Human-Grounded Spatial Reasoning},
  author        = {Hua, Jiacheng and Gao, Yajing and Wang, Junqiao and Hua, Jiaqi and Cao, Haixin and
                   Xiao, Zihan and Zhang, Chi and Cui, Sen and Liu, Miao},
  year          = {2026},
  eprint        = {2612.00948},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.00948}
}
```

## License

Code is released under the [MIT License](LICENSE). Each video clip is subject to the terms of its source dataset.
