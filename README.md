# Faster llama.cpp for the RTX 4090

Five patches for llama.cpp, the settings of 14 models and the measurement scripts.
**Qwen3.8 27B goes from 102 to 208 tokens per second, without any measurable loss of quality on 750 questions.**

<p>
<img src="charts/speed.svg" alt="Tokens generated per second before and after, fourteen models on an RTX 4090">
</p>

Machine: RTX 4090 at 450 W, Ryzen 9 9950X3D, 64 GB of RAM at 6,000 MT/s, NVIDIA driver 620.70.10, CUDA 13.5. Measured on December 26, 2026.

## Speed

<!-- speed -->
| Model | Before (tok/s) | After (tok/s) | Gain | Prompt (tok/s) | VRAM (MiB) | Patches | Draft before | Draft after |
|---|---:|---:|---:|---:|---:|---|---|---|
| Qwen3.6 35B-A3B | 213 | **441** | × 2.1 | 12,563 | 23,528 | 01 and 02 | none | DFlash2, 7 |
| Qwen3.5 9B | 152 | **416** | × 2.7 | 10,871 | 10,728 | 01 and 02 | none | DFlash2, 7 |
| Gemma 4 26B | 167 | **394** | × 2.4 | 11,275 | 21,102 | 01 and 02 | none | DFlash2, 7 |
| gpt-oss 20B | 258 | **326** | × 1.3 | 15,216 | 16,250 | 01 and 02 | none | DFlash, 3 |
| Qwen3.8 27B Turbo | 93 | **253** | × 2.7 | 3,283 | 22,568 | all five | MTP, 3 | DFlash2, tree of 23 |
| Qwen3.8 27B Heretic | 53 | **249** | × 4.7 | 3,326 | 23,050 | all five | none | DFlash2, tree of 23 |
| Qwen3.8 27B UD-Q4_K_M | – | **233** | – | 3,442 | 22,736 | all five | – | DFlash2, tree of 23 |
| Qwen4 35B-A3B Uncensored | 184 | **209** | × 1.1 | 6,065 | 23,816 | 01 and 02 | MTP, 3 | MTP, 3 |
| Qwen3.8 27B | 102 | **208** | × 2.0 | 3,426 | 23,862 | all five | MTP, 3 | DFlash2, tree of 23 |
| Qwen4 35B-A3B | 172 | **195** | × 1.1 | 5,795 | 23,482 | 01 and 02 | MTP, 3 | MTP, 3 |
| Qwen3.6 27B | 114 | **145** | × 1.3 | 3,251 | 23,720 | 01 and 02 | MTP, 3 | DSpark, 7 |
| Mistral 5 Nano IQ3_XXS | 89 | **126** | × 1.4 | 2,445 | 23,418 | 01 and 02 | none | MTP, 2 |
| Mistral 5 Nano Q4_K_XL | 82 | **119** | × 1.5 | 2,135 | 23,426 | 01 and 02 | none | MTP, 2 |
| Devstral Small 2 24B | 59 | **80** | × 1.3 | 3,306 | 20,752 | 01 and 02 | none | EAGLE3, 3 |
<!-- /speed -->

- **Before**: the best setting published for the same machine in [bench-llm-local](https://github.com/togorot42/bench-llm-local), with unmodified llama.cpp
  b13665. Exceptions: Qwen3.6 35B-A3B comes from a measurement without a draft with b13713, and UD-Q4_K_M was not measured before.
- **After**: the same 3 questions with 3 seeds, 512 tokens per answer, temperature 0.6, one request at a time.
- **Prompt**: a prompt of about 11,000 tokens.
- **Patches**: ten models are measured with the first two only. Repeated with all five on a single seed, they gain another 0 to 8%.
- From one series to the next, the same setting varies by ± 6% depending on the texts drawn.

The settings were chosen on these three questions. On [15 others](tests/questions.json), never used for tuning, the Qwen3.8 models are slower, but the gain of
the final version over the first one (patches 01 and 02, without a tree) stays of the same order:

<!-- others -->
| 15 other questions | First version (tok/s) | Final version | Gain |
|---|---:|---:|---:|
| Qwen3.8 27B Turbo | 89 | **206** | +132% |
| Qwen3.8 27B Heretic | 147 | **202** | +37% |
| Qwen3.8 27B UD-Q4_K_M | 139 | **194** | +39% |
| Qwen3.8 27B | 125 | **181** | +45% |
<!-- /others -->

## Quality

The same 750 questions were put to the original llama.cpp (b13704, without a draft) and to the faster version, with Qwen3.8 27B Q4_K_M. Temperature 0, low
reasoning effort, 8,192 tokens at most per answer. The original version handles 8 questions at a time, the other one a single question.

<!-- quality -->
| Test | Questions | Before | After | Difference (points, at 95%) | Passed by one only (before / after) | p |
|---|---:|---:|---:|---:|---:|---:|
| Code (BigCodeBench) | 300 | 62.7% | 63.7% | +1.0 ± 2.5 | 6 / 9 | 0.61 |
| Reasoning (MuSR) | 250 | 73.6% | 76.0% | +2.4 ± 4.0 | 10 / 16 | 0.33 |
| Tool calls (BFCL) | 200 | 73.5% | 74.0% | +0.5 ± 1.7 | 1 / 2 | 1.00 |
| **Together** | 750 | 69.2% | 70.5% | +1.3 ± 1.7 | 17 / 27 | 0.17 |
<!-- /quality -->

<img src="charts/quality.svg" alt="Questions passed by the original llama.cpp and by this repository: code, reasoning, tool calls">

No difference exceeds the margin of error. Only this model went through the graded tests; for the others, see [Checks](#checks).

## Installation

You need an RTX 4090, CUDA, CMake, Ninja, Git and Python 3.11 or later.

```
git clone https://github.com/togorot42/llamacpp-rtx4090 && cd llamacpp-rtx4090
./build.sh                          # patched llama.cpp b13713, in ~/llama.cpp-optim
./download.py                       # list of the models and space needed
./download.py "Qwen3.8 27B"         # into ~/models, checksums verified
./run.sh "Qwen3.8 27B" 8080         # listens on 127.0.0.1
```

The settings of each model are in [`settings.json`](settings.json). `run.sh` also accepts all the options of `llama-server`.

**Card memory at its original clock (optional, 1 to 2%).** The NVIDIA driver lowers it from 10,501 to 10,251 MHz as soon as a program uses CUDA. Copying
`nvidia-application-profiles-rc` into `~/.nv/` lifts this limit for the `llama-server-p0` program alone, which `build.sh` creates. This is not overclocking.

## What the patches change

| Patch | Change |
|---|---|
| [`01-sampling`](patches/01-sampling.patch) | The first filter (top-k or min-p) reads the logits directly, without building the list of the whole vocabulary |
| [`02-devstral-eagle3`](patches/02-devstral-eagle3.patch) | Three lines, without which the EAGLE3 draft of Devstral stops the server |
| [`03-tree`](patches/03-tree.patch) | Proposals as a tree for the DFlash2 drafts (`--spec-draft-tree`) |
| [`04-kernels`](patches/04-kernels.patch) | CUDA kernels for batches of 2 to 24 tokens |
| [`05-logits`](patches/05-logits.patch) | The card picks the best tokens itself (`--spec-output-coarse`), the rest is only read on request |

<img src="charts/patches.svg" alt="Qwen3.8 27B: speed after each patch">

This chart uses 3 answers of 1,000 tokens, hence speeds higher than in the first table. The grey bar uses the z-lab draft, the blue ones the Kapitsa draft.

**The tree.** The draft proposes the 23 most likely continuations as a tree instead of a single chain. The model checks them in one pass, then keeps the branch it
would have written: each token is still drawn from its own probabilities. With the same draft, it keeps 7.1 tokens per pass instead of 5.4.

| Tree | Models |
|---|---|
| Active | the four Qwen3.8 27B |
| Possible, not tried | Qwen3.5 9B, Qwen3.6 35B-A3B, Gemma 4 26B |
| Draft of another type than DFlash2 | Qwen3.6 27B, gpt-oss 20B, Devstral Small 2 24B |
| Architecture not supported | Qwen4 35B-A3B, Mistral 5 Nano |

**The Q3_K search.** `--spec-output-coarse q3_K` looks for the best tokens with a reduced copy of the output matrix, then computes their values with the real one.
Over 64,000 positions, none of the best 20 was missed, apart from ties for 20<sup>th</sup> place. Beyond 64 requested candidates, the whole vocabulary is computed
with the real matrix.

### Where the rest of the gain comes from

| Lever | Effect |
|---|---|
| DFlash2, DSpark, DFlash and EAGLE3 drafts | × 1.3 to × 3 depending on the model |
| `--moe-cache-cpu-share 0.6` (Mistral): the processor computes some of the experts missing from the cache | +8% alone, +20% with MTP |
| MTP head with its output in Q3_K (Qwen4) | +9% |
| KV cache in `f16` when the VRAM allows it | +4 to 7% |
| `-ub 1024` | prompt: +4 to 23%, nothing on Qwen3.5 9B |
| `-t 15 --cpu-range 0-31` (Qwen4, Mistral) | 0 to 3% |

## Answers that copy the prompt

`ngram-mod` adds proposals taken from the prompt: useful when the model returns a modified file. Speed when renaming a function in a Python file of 750 tokens and
returning the complete file, a single answer per model:

<!-- copying -->
| Model | Copy without `ngram-mod` (tok/s) | Copy with it | New text, without → with |
|---|---:|---:|---:|
| Gemma 4 26B | 574 | **1,521** | 365 → 369 |
| Qwen3.5 9B | 703 | **1,315** | 452 → 447 |
| Qwen3.6 35B-A3B | 687 | **1,068** | 552 → 517 |
| gpt-oss 20B | 377 | **779** | 278 → 279 |
| Qwen3.8 27B Heretic | 557 | **692** | 396 → 374 |
| Qwen3.8 27B Turbo | 516 | **667** | 297 → 296 |
| Qwen3.8 27B | 515 | **661** | 325 → 325 |
| Qwen3.6 27B | 266 | **574** | 174 → 170 |
| Devstral Small 2 24B | 122 | **469** | 108 → 108 |
<!-- /copying -->

The returned file is exact to the character: 40 attempts out of 40 with each of the four Qwen3.8 models.
`ngram-mod` is on in `settings.json`, except for Qwen4 and Mistral, where it slows new text down. The main table is measured without it: it reuses the previous
answers and would inflate the figures.

## Limits

- **One request at a time.** The tree needs `--parallel 1`. With more, the server goes back to chains and says so at startup.
- **RTX 4090 only.** The other cards were not tried; `build.sh` only builds for architecture 89 (RTX 40).
- **One precise version of llama.cpp**, b13713. The patches are personal, the llama.cpp project has not reviewed them.
- **Little free VRAM**: less than 1 GB with Qwen3.8 27B Q4_K_M, Qwen3.6 27B, Qwen3.6 35B, Qwen4 and Mistral.
- **Long text with Qwen3.6 27B**: the built-in MTP (`--spec-type draft-mtp --spec-draft-n-max 3`) generates 119 tok/s there, against 79 with DSpark.
- States saved with `--slot-save-path` are not compatible with the original llama.cpp.

## Checks

- **Tokens judged again one by one** ([`judge.cpp`](tests/judge.cpp)): 208,294 tokens sent by the server with 13 of the 14 models, read again by the model alone. None
  is impossible. The fourteenth, Qwen4 35B-A3B, has 6 out of 10,416, the same ones without patches 03 to 05.
- **Sampling** (same tool): over 20,000 to 32,000 tokens per model, the four Qwen3.8 models draw from the probabilities of the model alone, with a gap of 0.1 to 1.7
  for a limit of 3.
- **Mixed batches** ([`check-batches.cpp`](tests/check-batches.cpp)): random trees, chains and rollbacks, compared with a reading in one go. No abnormal batch on the
  four Qwen3.8 models.
- **llama.cpp tests**: 74 out of 77. The other three need Git LFS files or `torch`, which are not on the machine.

## Reproduce the measurements

Processor governor on `performance`. The scripts read `settings.json` and add one JSON line per measurement. The published speeds were measured with
French versions of the questions of `bench.py` and of seven of those in `questions.json`: the speed with a draft depends on the text, so expect different figures.

```
tests/bench.py speed.jsonl "Qwen3.8 27B"                                        # speed
QUESTIONS=tests/questions.json tests/bench.py others.jsonl "Qwen3.8 27B"        # the 15 other questions
tests/copying.py copying.jsonl "Qwen3.8 27B"                                    # copy of another file, bench.py
ORIGINAL=~/llama.cpp/build/bin/llama-server quality/quality.sh original         # quality, installation at the top of the script
quality/quality.sh optimized
```

Checks, from `~/llama.cpp-optim`:

```
D=~/llamacpp-rtx4090
for x in check-batches judge; do
    g++ -O3 -std=c++17 -Iinclude -Isrc -Iggml/include $D/tests/$x.cpp -o build/bin/$x -Lbuild/bin -lllama -lggml -lggml-base -Wl,-rpath,'$ORIGIN'
done
build/bin/check-batches ~/models/qwen3.8-27b-q4km.gguf tools/server/README.md
$D/run.sh "Qwen3.8 27B" 8080 &                                                  # then, once the server is ready:
python3 $D/tests/emit.py 8080 answers.txt && kill %1 && wait
build/bin/judge ~/models/qwen3.8-27b-q4km.gguf answers.txt                      # Qwen4 and Mistral: add experts-ram
```

Raw measurements: [`results/`](results) and [`quality/results-2026-12-26.json`](quality/results-2026-12-26.json). `charts/charts.py` draws the charts and fills the
tables of this page from them.

## Tried without gain

- 27B models without a draft: 20 ms per token, which is the time needed to read the weights in VRAM.
- A tree of more than 23 proposals: the pass gets longer faster than it pays off (31: 214 tok/s against 258).
- Other DFlash2 drafts for Qwen3.8, simulated with a tree of 23: 5.3 tokens kept per pass for z-lab and incoai, 4.5 for RedHat, against 6.0 for Kapitsa.
- DFlash2 for Mistral (27% of the proposals accepted) and the JetBrains one for Qwen3.6 27B (20%).
- `--backend-sampling`, `--moe-cache-cpu-share` on Qwen4, synchronizations on the card between model and draft (less than 1%).

## Files and licenses

[`files.json`](files.json) gives the Hugging Face repository, the revision and the SHA-256 checksum of each model and each draft. Nothing is redistributed here: each
file keeps the license of its author.

The Devstral draft has to be converted by hand from `mattbucci/Devstral-Small-2-24B-AWQ-EAGLE3`; `<target>` holds the `config.json` and the tokenizer of Devstral
Small 2 24B:

```
cd ~/llama.cpp-optim && mkdir -p ~/models/derived
python3 convert_hf_to_gguf.py <EAGLE3> --target-model-dir <target> --outtype bf16 --outfile eagle3-bf16.gguf
build/bin/llama-quantize eagle3-bf16.gguf ~/models/derived/eagle3-devstral-Q4_K_M.gguf Q4_K_M
```

Patches and scripts under the [MIT + NO CLAUDE License](LICENSE) (MITNC-1.0). The llama.cpp code quoted in the patches keeps its own MIT license,
[`patches/LICENSE`](patches/LICENSE).
