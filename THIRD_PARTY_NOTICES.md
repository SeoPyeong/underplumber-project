# THIRD-PARTY OPEN-SOURCE & OPEN-DATA NOTICES (`THIRD_PARTY_NOTICES.md`)

This project and its **Apache-2.0** licensed open-weights releases (`LlamaForCausalLM`-compatible `safetensors`, `tokenizer.json`, and `GGUF v3` binaries) interoperate with the following open-source specifications, libraries, and public Toki Pona corpora. Original copyright notices and license attributions are preserved below.

---

## 1. Open-Source Software & Model Format Specifications

### 1.1 Hugging Face `transformers` (`LlamaConfig` / `LlamaForCausalLM` Format Specification)
- **License**: `Apache-2.0` (Apache License, Version 2.0)
- **Source**: https://github.com/huggingface/transformers
- **Copyright**:
  - `Copyright 2018- The Hugging Face team. All rights reserved.`
  - `Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.`
- **Usage Scope**: Standard `LlamaConfig` / `LlamaForCausalLM` tensor key schema and vanilla `AutoModelForCausalLM` (`trust_remote_code=False`) compatibility verification. Weights are trained 100% from random initialization, using zero third-party pretrained weights.

### 1.2 Hugging Face `safetensors` & `tokenizers`
- **License**: `Apache-2.0` (Apache License, Version 2.0)
- **Source**: https://github.com/huggingface/safetensors | https://github.com/huggingface/tokenizers
- **Copyright**: `Copyright 2019- The Hugging Face team. All rights reserved.`
- **Usage Scope**: Zero-code serialization of `model.safetensors` and `tokenizer.json`.

### 1.3 PyTorch (`torch`) & NumPy (`numpy`)
- **License**: `BSD-3-Clause`
- **Source**: https://github.com/pytorch/pytorch | https://github.com/numpy/numpy
- **Copyright**:
  - `Copyright (c) 2016- Facebook, Inc (Adam Paszke) and PyTorch contributors.`
  - `Copyright (c) 2005-2026, NumPy Developers. All rights reserved.`
- **Usage Scope**: Offline tensor computation, training, and numerical verification.

### 1.4 `ggml` / `llama.cpp` GGUF v3 Block-Quantization Format Specification
- **License**: `MIT` (Third-Party Format Compatibility Reference)
- **Source**: https://github.com/ggml-org/llama.cpp
- **Copyright**: `Copyright (c) 2023-2024 The ggml authors`
- **Usage Scope**: GGUF v3 container format and `QK = 32` block quantization (`Q8_0`, `Q4_0`) interoperability.

---

## 2. Public Monolingual Toki Pona Training Corpora

All training text originates exclusively from the following public external sources (zero verbatim corpus redistribution):

1. **Tatoeba (`tok` sentences export)** — `CC-BY 2.0 FR` / `CC0 1.0`, `Copyright (c) Tatoeba.org contributors` (https://tatoeba.org)
2. **kulupu-lapo / `poki` Public Toki Pona Corpus** — `Copyright (c) kulupu lapo and respective Toki Pona authors` (https://github.com/kulupu-lapo/poki)
3. **Wikimedia `tokwiki` (`Wikipesija` Official Dump)** — `CC-BY-SA 4.0` / `GFDL`, `Copyright (c) Wikimedia Foundation, Inc. and Wikipesija contributors` (https://dumps.wikimedia.org/tokwiki/)
4. **HuggingFaceFW `FineWeb-2` (`tok_Latn` subset)** — `ODC-By-1.0`, `Copyright (c) 2024 HuggingFaceFW / FineWeb-2 contributors` (https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
5. **`NetherQuartz/wikipesija` Archive** — `CC-BY-SA 3.0` / `CC-BY-SA 4.0`, `Copyright (c) Wikipesija contributors / curated by NetherQuartz` (https://huggingface.co/datasets/NetherQuartz/wikipesija)

---

## 3. Release License Notice (`Apache-2.0`)

All exported model weights, tokenizer configurations, and release artifacts in this distribution are licensed under the **Apache License, Version 2.0** (`LICENSE` and `NOTICE`), preserving all upstream third-party copyright and license attributions above.
