# underPlumber Project

**Sub-40KB Native Micro-LLaMA Cartridge Series** — An open collection of ultra-compact, `L1`-cache resident causal language models built on pure `LlamaForCausalLM` (`trust_remote_code: false`, **zero** custom modeling code, **zero** external grammar filters), where every standalone quantized binary fits strictly inside a **`40,976-byte`** (`40.0 KiB`) 1985 8-bit platformer ROM cartridge budget.

* **Author / GitHub**: [`SeoPyeong/underplumber-project`](https://github.com/SeoPyeong/underplumber-project)
* **Hugging Face Model Hub**: [`SeoPyeong/underPlumber-toki-pona-30k`](https://huggingface.co/SeoPyeong/underPlumber-toki-pona-30k)
* **Interactive Browser Console (`$0` Static Space & Local HTML)**: [`SeoPyeong/underPlumber-toki-pona-30k-demo`](https://huggingface.co/spaces/SeoPyeong/underPlumber-toki-pona-30k-demo) | [`toki-pona-30k/index.html`](toki-pona-30k/index.html)
* **Series Budget Ceiling**: `< 40,976 Bytes` (`40.0 KiB`) per standalone quantized `GGUF` binary
* **Latest Release**: January 1, 2027 (`Cartridge 01: underPlumber-toki-pona-30k v1.2` — `4L` `29,344`-Parameter Flagship)
* **Architecture**: Pure `LlamaForCausalLM` (`RoPE`, `GQA`, `SwiGLU`, `RMSNorm`, tied input-output embeddings, `trust_remote_code: false`)
* **Distribution**: Direct Git clone (no Git LFS or external hub account required; every quantized cartridge binary is `< 40 KiB`)
* **Inference Compatibility**: Out-of-the-box `llama.cpp` (`Q8_0`, `Q4_0`), `Ollama`, WebAssembly (`wllama`), and local `transformers` with **zero** custom modeling code or external grammar filters
* **License**: Apache License 2.0 (`Apache-2.0`)

## Cartridge Catalog

| Cartridge | Model ID | Target Language & Lexicon | Parameters (Tied) | Subdirectory | Release Date |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | **`underPlumber-toki-pona-30k`** (`4L` / `3L` / `2L`, `v1.2`) | Toki Pona (`V = 140` word-level) | **`29,344`** / `30,816` / `28,192` | `toki-pona-30k/` | January 1, 2027 |

## 1. Cartridge 01 Overview: `underPlumber-toki-pona-30k` (`v1.2`)

*ilo toki lili pi toki pona* — A **`29,344`-parameter** (`23.4 KiB` in `Q4_0`, `37.6 KiB` in `Q8_0`) `4`-layer native Causal Transformer for Toki Pona residing entirely within a single CPU core's `L1` data cache.

Standard subword tokenizers (`32,000` to `128,000` BPE tokens) consume tens of megabytes in the embedding layer alone, making sub-`100K` coherent Transformer language models impractical for natural languages. Even `TinyStories-1M` (`Eldan & Li, 2023`) carries `3,745,984` total parameters once its `50,257`-token embedding table (`3.35M` parameters) is counted, and reported that narrative consistency did not emerge until hidden width reached `d = 128` (`8,278,016` total parameters).

`underPlumber-toki-pona-30k` pairs a compact **`140`-token word-level lexicon** (`pu` core vocabulary, essential `ku suli` items, structural particles, and punctuation) with **`ggml` `QK = 32` block-aligned hidden dimensions** (`d = 32`) across three pure `LlamaForCausalLM` configurations (`4L` at `29,344` parameters, `3L` at `30,816` parameters, and `2L` at `28,192` parameters). Over `84.7%` of the parameter budget resides directly in multi-layer self-attention and `SwiGLU` feed-forward weights rather than surface string tables, establishing three verified milestones as of January 2027:

* **Smallest Toki Pona (and Constructed-Language) Neural Language Model**: `6.36x` to `6.62x` fewer parameters (`19.0x` to `34.3x` smaller file footprint) than the smallest prior Toki Pona checkpoint ([`toki-pona-llama-v0`](https://huggingface.co/rbellec/toki-pona-llama-v0), `186,560` parameters), and `~93x` to `~97x` fewer parameters than prior `2.73M`–`2.85M` grammatically coherent Toki Pona models.
* **Smallest Standalone Trained Causal Language Model in `GGUF` / `llama.cpp`**: Fits comfortably under the `40,976-byte` 8-bit ROM cartridge ceiling in both `Q8_0` (`38,464 B` / `37.56 KiB`) and `Q4_0` (`23,936 B` / `23.38 KiB`), `14.4x` to `25.3x` smaller than the smallest previously published trained causal LLM `.gguf`, [`TinyStories-656K`](https://huggingface.co/RichardErkhov/raincandy-u_-_TinyStories-656K-gguf) (`552,896 Bytes`).
* **Smallest Zero-Custom-Code Sentence-Level `LlamaForCausalLM`**: Runs directly on stock `AutoModelForCausalLM` (`trust_remote_code: false`), `llama-cli`, and browser WebAssembly (`wllama`) to generate multi-turn grammatical prose, linked poetic verses, and `14`-turn deictic Q&A in standard Toki Pona.

## 2. Size and Record Comparison

Every 2D matrix in `underPlumber-toki-pona-30k` has an innermost dimension divisible by `32`, allowing native `llama.cpp` block quantization (`Q8_0` and `Q4_0`) without `F16` tensor fallback.

| Reference / Model | Domain & Architecture | Total Parameters (incl. Emb) | Standalone File Size | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **1985 8-Bit Platformer Cartridge** | Classic console ROM reference | N/A | **`40,976 Bytes`** (`40.0 KiB`) | `32 KiB` PRG + `8 KiB` CHR + `16 B` header ceiling |
| [`TinyStories-3M`](https://huggingface.co/roneneldan/TinyStories-3M) (`2023.05`) | English `GPTNeo` (`8L`, `d=128`) | `8,278,016` (`1.58M` non-emb) | `31.6 MB` (`FP32` w/ `50K` BPE) | Minimum width where story consistency emerged (Eldan & Li) |
| [`TinyStories-1M`](https://huggingface.co/roneneldan/TinyStories-1M) (`2023.05`) | English `GPTNeo` (`8L`, `d=64`) | `3,745,984` (`0.40M` non-emb) | `14.3 MB` (`FP32` w/ `50K` BPE) | `89.4%` of total parameters consumed by BPE table |
| [`Climb-1-Toki`](https://huggingface.co/Climb-Ai/Climb-1-Toki) (`2026.11`) | Toki Pona Micro-LLaMA (`6L`, `d=192`) | `2,853,312` (tied) | `12,234,400 B` (`11.67 MiB` `F32 GGUF`) | `1,024` Byte-BPE (`196,608` embedding params alone) |
| [`pona-nanogpt-1`](https://huggingface.co/sup-computer/pona-nanogpt-1) (`2026.08`) | Toki Pona `nanoGPT` (`6L`, `d=192`) | `~2,730,000` | `3,133,152 B` (`2.99 MiB` `INT8 ONNX`) | Custom `V=370` word-level `nanoGPT` (no `GGUF`) |
| [`KPT-pona`](https://huggingface.co/aroderg/KPT-pona) (`2026.08`) | Toki Pona `1L` LSTM (`V=990`) | `776,414` | `3,106,240 B` (`2.96 MiB` `FP32`) | Custom recurrent baseline (`max_seq=32`, `Val PPL 12.54`) |
| [`TinyStories-656K-GGUF`](https://huggingface.co/RichardErkhov/raincandy-u_-_TinyStories-656K-gguf) (`2024.10`) | English Micro-LLaMA (`2L`, `d=128`) | `656,000` (tied) | `552,896 B` (`539.9 KiB` `Q4_0 GGUF`) | Prior smallest published trained causal LLM `.gguf` |
| [`stories260K`](https://huggingface.co/klosax/tinyllamas-stories-gguf) (`llama2.c`) | English TinyStories (`5L`, `d=64`) | `260,032` (tied) | `1,182,656 B` (`1.13 MiB` `F32 GGUF`) | `d_ff=172` unaligned for `QK=32`; `llama.cpp` CI model |
| [`toki-pona-llama-v0`](https://huggingface.co/rbellec/toki-pona-llama-v0) (`2026.12`) | Toki Pona Micro-LLaMA (`3L`, `d=64`) | `186,560` (tied) | `749,240 B` (`731.7 KiB` `FP32`) | Prior smallest Toki Pona LM (`V=556`, no `GGUF`) |
| [`MicroT-test1-100K`](https://huggingface.co/llaa33219/MicroT-test1-100K-TinyStories) (`2026.07`) | English byte-level Transformer (`V=256`) | `97,872` | `~394 KiB` (`FP32 safetensors`) | Pretrain-only passage scaling test (no `GGUF`) |
| [`stories-llama2-50k`](https://huggingface.co/delphi-suite/stories-llama2-50k) (`2024.05`) | English pipeline test (`1L`, `d=6`, `4,096` BPE) | `49,554` (untied) | `199,416 B` (`194.7 KiB` `FP32`) | `d=6, d_ff=16` unaligned for `QK=32`; non-coherent test |
| **`underPlumber-toki-pona-30k-4L`** (`v1.2`) | **Toki Pona Micro-LLaMA (`4L`, `d=32`)** | **`29,344`** (tied) | **`38,464 B` (`Q8_0`) / `23,936 B` (`Q4_0`)** | **Flagship `4L` (`GQA 4:2`); `127.7x` smaller than `TinyStories-1M`; `< 40,976 B`** |
| **`underPlumber-toki-pona-30k-3L`** (`v1.2`) | **Toki Pona Micro-LLaMA (`3L`, `d=32`)** | **`30,816`** (tied) | **`39,424 B` (`Q8_0`) / `24,128 B` (`Q4_0`)** | **Companion `3L` variant (`d_ff=64`); `6.05x` smaller than `toki-pona-llama-v0`** |
| **`underPlumber-toki-pona-30k-2L`** (`v1.2`) | **Toki Pona Micro-LLaMA (`2L`, `d=32`)** | **`28,192`** (tied) | **`35,872 B` (`Q8_0`) / `21,856 B` (`Q4_0`)** | **Fast `2L` variant (`d_ff=96`, `21.3 KiB` `Q4_0`); `6.62x` smaller than `toki-pona-llama-v0`** |

* *Category Boundary Note*: The comparison above covers trained **sentence-level causal language models**. Non-language algorithmic circuits (e.g., [`AdderBoard`](https://github.com/anadim/AdderBoard) `6`–`36` parameter 10-digit integer adders and [`LoopedWSP`](https://arxiv.org/abs/2612.41432) looped maze solvers), single-word character scripts (e.g., Karpathy's [`microgpt`](http://karpathy.github.io/2026/02/12/microgpt/) `4,192`-parameter baby-name generator), sub-`50K` custom byte-compression tests ([`MicroT-test1-10K`](https://huggingface.co/llaa33219/MicroT-test1-10K-Discord-Dialogues) `43 kB`, [`Omega-800`](https://huggingface.co/e12ex2/apex-nano-records)), non-LLM audio vocoders ([`sakhiya-2-femto`](https://huggingface.co/NikitHamal/sakhiya-2-femto) `55,200 B` TTS `.gguf`), and untrained CI dummy fixtures belong to distinct non-sentence or non-LM categories.

## 3. Model Architecture Specifications (`Cartridge 01 v1.2`)

| Hyperparameter | `underPlumber-toki-pona-30k-4L` (`v1.2` Flagship) | `underPlumber-toki-pona-30k-3L` (Companion `3L`) | `underPlumber-toki-pona-30k-2L` (Fast `2L`) |
| :--- | :--- | :--- | :--- |
| `architectures` | `LlamaForCausalLM` | `LlamaForCausalLM` | `LlamaForCausalLM` |
| `vocab_size` ($V$) | `140` | `140` | `140` |
| `hidden_size` ($d$) | `32` | `32` | `32` |
| `num_hidden_layers` ($L$) | **`4`** | `3` | `2` |
| `num_attention_heads` ($H_q$) | `4` (`head_dim = 8`) | `4` (`head_dim = 8`) | `4` (`head_dim = 8`) |
| `num_key_value_heads` ($H_{kv}$) | **`2` (`GQA 4:2`, `16D` `KV`)** | `1` (`GQA 4:1`, `8D` `KV`) | `1` (`GQA 4:1`, `8D` `KV`) |
| `intermediate_size` ($d_{\text{ff}}$) | **`32` (`SwiGLU`, `QK=32` aligned)** | `64` (`SwiGLU`, `QK=32` aligned) | `96` (`SwiGLU`, `QK=32` aligned) |
| `tie_word_embeddings` | `true` (`4,480` embedding params) | `true` (`4,480` embedding params) | `true` (`4,480` embedding params) |
| `max_position_embeddings` | `512` | `512` | `512` |
| **Total Exact Parameters** | **`29,344`** (`29,056` 2D + `288` 1D) | **`30,816`** (`30,592` 2D + `224` 1D) | **`28,192`** (`28,032` 2D + `160` 1D) |

## 4. Download & Quickstart (Direct Git Clone)

> **Orthography Note**: Standard Toki Pona writes all common words—including sentence-initial words—in **lowercase** (`mun pimeja li lukin e telo suli.`). Capitalized words denote proper nouns (`<PROPN>`).

Because the entire series repository including quantized binaries fits within a few hundred kilobytes, standard `git clone` fetches all cartridges directly without Git LFS.

```bash
git clone https://github.com/SeoPyeong/underplumber-project.git
cd underplumber-project
```

### 4.1 `llama.cpp` CLI, `showcase_cli.py` & Standalone Browser Console (`index.html`)

```bash
# Stock llama.cpp single-turn completion
./llama-completion \
  -m toki-pona-30k/gguf/underPlumber-toki-pona-30k-4l-q8_0.gguf \
  -p "mun pimeja li lukin e telo suli. sina lukin e seme?" \
  -n 24 \
  --temp 0.72 \
  --top-p 0.95

# Multi-turn console with BOS-pinned 14-turn sliding window
python toki-pona-30k/showcase_cli.py --model q8 --temp 0.72
```

For zero-install browser inference (`KV`-cached TypedArray `GGUF` engine + `@wllama/wllama` WebAssembly, built-in `38,464 B` `4L Q8_0` ROM, `temp = 0.72`), open [`toki-pona-30k/index.html`](toki-pona-30k/index.html) directly in any modern browser or launch the hosted [`$0` Static Space](https://huggingface.co/spaces/SeoPyeong/underPlumber-toki-pona-30k-demo).

### 4.2 Local PyTorch / `transformers` (`AutoModelForCausalLM`)

```python
import re
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

local_dir = "./toki-pona-30k/weights/4L"
tokenizer = PreTrainedTokenizerFast.from_pretrained(local_dir)
model = AutoModelForCausalLM.from_pretrained(local_dir, trust_remote_code=False)
model.eval()

# Prepend <BOS> so position-0 RoPE alignment matches standalone GGUF runtimes
prompt = f"{tokenizer.bos_token} mi jo e kala suli. mi wile e ni. mi jo e seme?"
inputs = tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=20,
        do_sample=True,
        temperature=0.72,
        top_p=0.95,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

raw_reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(re.sub(r"\s+([.,:?])", r"\1", raw_reply).strip())
```

## 5. Evaluation & Held-Out Generalization Benchmarks

All evaluations are measured on a pre-isolated held-out test suite (`1,000` clauses and `125` deictic QA episodes) with a strict **`0.00%` `5-gram` overlap** filter enforced against all training corpora.

| Metric | `toki-pona-30k-3L` (`BF16`) | `toki-pona-30k-4L` (`BF16`) | `toki-pona-30k-4L` (`Q8_0`) | `toki-pona-30k-4L` (`Q4_0`) |
| :--- | :--- | :--- | :--- | :--- |
| Held-Out Validation Perplexity | `20.66` | **`13.89`** | **`13.58`** | **`13.99`** |
| Particle & Clause Syntax Validity (`li` / `e` / `la` / `pi`) | `99.5%` | **`99.5%`** | **`99.5%`** | **`99.5%`** |
| Single-Fact Deictic Recall Horizon (`mi jo e X` $\to$ `sina jo e X`) | `~4` turns | **`14`–`16` turns** | **`14`–`16` turns** | **`14`–`16` turns** |
| Held-Out `5-gram` Training Overlap | `0.00%` | **`0.00%`** | **`0.00%`** | **`0.00%`** |

### Sample Generations (`30k-4L Q8_0`)

* **Open `la` Clause**: `suno li kama la` $\to$ `suno li kama la mi kama sona e ni.`
* **Linked Verse Exchange**: `mun pimeja li lon insa pi telo suli. sina lukin e seme?` $\to$ `mi lukin e ni la waso suli li lon poka pi telo suli.`
* **Deictic Recall (`mi` $\leftrightarrow$ `sina`)**: `mi jo e kala suli.` $\to$ (`8`–`14` turns of chat) $\to$ `mi jo e seme?` $\to$ `sina jo e kala pona.`

## 6. Repository Layout & SHA-256 Checksums (`v1.2`)

| Path in Repository | Format | Exact Size (Bytes) | `SHA-256` Digest |
| :--- | :--- | :--- | :--- |
| `toki-pona-30k/weights/4L/model.safetensors` | `BF16` (`4L` flagship) | `62,560` | `e78f45455bdc18b6687a8c804f11f99c8cfa00d4eed77023b8521259fd9a134f` |
| `toki-pona-30k/gguf/underPlumber-toki-pona-30k-4l-q8_0.gguf` | `GGUF Q8_0` (`4L`) | `38,464` | `63ecb2deab52677aca049d3f7a726411999e69f57a90bd93fef7f504658e8f54` |
| `toki-pona-30k/gguf/underPlumber-toki-pona-30k-4l-q4_0.gguf` | `GGUF Q4_0` (`4L`) | `23,936` | `4ddb5e7d773179411efb5beb57e88bb3681323ce2bd56278481cdf3701337f3e` |
| `toki-pona-30k/weights/3L/model.safetensors` | `BF16` (`3L` companion) | `64,584` | `3ad3f6474f29179476f9d2e0ba1556a860a742f87e86e09c518829a01c6075e6` |
| `toki-pona-30k/gguf/underPlumber-toki-pona-30k-3l-q8_0.gguf` | `GGUF Q8_0` (`3L`) | `39,424` | `e1288dda724568fd4eafb16f51ac99b511f9bd718369a1ef39c0c49c10910f5d` |
| `toki-pona-30k/gguf/underPlumber-toki-pona-30k-3l-q4_0.gguf` | `GGUF Q4_0` (`3L`) | `24,128` | `05445454dd644f5b6885773a7c1aa19a7fb7d5a231c074ad3354159ec70e5112` |
| `toki-pona-30k/weights/2L/model.safetensors` | `BF16` (`2L` fast) | `58,416` | `2d702c822e4df8bbf66f0092764add1382930b4997693d0ab16d59f81bbed655` |
| `toki-pona-30k/gguf/underPlumber-toki-pona-30k-2l-q8_0.gguf` | `GGUF Q8_0` (`2L`) | `35,872` | `969f88a5e0e0f6a6a5d56bcc6d97abb18735d9fdc5a5cd89428bd61961c02ed0` |
| `toki-pona-30k/gguf/underPlumber-toki-pona-30k-2l-q4_0.gguf` | `GGUF Q4_0` (`2L`) | `21,856` | `83583f59f9fbda286e7f03cdffd6824677ec7012c618251189d6ce9f45780c40` |
| `toki-pona-30k/showcase_cli.py` | Python multi-turn console | `36,404` | `b4d781f9a49ce5efba51b081327e8432fa1490e29f6f3ff91c13f8bde1bbb7b1` |
| `toki-pona-30k/index.html` | Standalone browser console | `133,770` | `ff8c8fe069b432f8531cde65e32edc49464c5274a1e6b0cd7974e75fdb2c824b` |

## 7. Scope & Limitations

* **Lexical Domain (`Cartridge 01`)**: Designed specifically for standard Toki Pona (`V = 140` word-level vocabulary covering `pu` core words, essential `ku suli` items, structural particles, and punctuation).
* **Empirical Multi-Turn Horizon**: Sustains single-fact deictic recall across `~14` to `16` turns and full finite-clause poetic discourse across `~15` to `20` raw turns (`~350` tokens). Use a `14`-turn sliding window (`showcase_cli.py` or `llama-cli -c 256 --keep 1`) for arbitrarily long sessions.
* **Quantization Floor**: `FP16`, `BF16`, `Q8_0`, `Q4_K_M`, `Q4_0`, and `Q3_0` preserve output quality; extreme `2-bit` (`Q2_0`) quantization degrades ultra-compact quantized weights and is not recommended.
* **Intended Use**: Ultra-low-footprint language modeling research, microcontroller / WebAssembly / `L1`-cache edge inference demonstrations, and Toki Pona text generation. Do not use for factual world-knowledge retrieval or arguing with your boss.

## 8. Version History (`Cartridge 01`)

| Version | Date | Summary |
| :--- | :--- | :--- |
| `v1.0` | `2026-12-30` | Initial release of `underPlumber-toki-pona-30k` (`3L` `30,816`-parameter and `2L` `28,192`-parameter checkpoints, `ctx = 256`, `BF16` `safetensors` and `GGUF` `Q8_0` / `Q4_0`). |
| `v1.1` | `2026-12-31` | Expanded `max_position_embeddings` from `256` to `512` across `3L` and `2L` configurations. |
| `v1.2` | `2027-01-01` | Added **`underPlumber-toki-pona-30k-4L`** (`29,344` parameters, `4` layers, `GQA 4:2`, `d_ff = 32`, `ctx = 512`) with single-turn `<EOS>` boundary alignment, `14`-turn deictic recall, SentencePiece-compatible `GGUF` vocabulary metadata, `showcase_cli.py` console, and standalone `toki-pona-30k/index.html` browser demo. |

## 9. Citation

```bibtex
@misc{seopyeong2027underplumber,
  author       = {SeoPyeong},
  title        = {underPlumber Project (Cartridge 01: underPlumber-toki-pona-30k v1.2): Sub-40KB Native Micro-LLaMA Series},
  year         = {2027},
  month        = jan,
  publisher    = {GitHub and Hugging Face},
  howpublished = {\url{https://github.com/SeoPyeong/underplumber-project}}
}
```

## 10. License

Copyright 2026-2027 `SeoPyeong` and `underPlumber Project` Contributors. Released under the **Apache License, Version 2.0** (`Apache-2.0`). See `LICENSE`, `NOTICE`, and `THIRD_PARTY_NOTICES.md` in the root of this repository for full terms.
