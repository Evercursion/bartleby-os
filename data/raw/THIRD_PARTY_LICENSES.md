# Third-Party Benchmark Dataset Licenses & Attributions (`data/raw/`)

All `bartleby-os` source code (`bartleby/`, `tradeoff_jev/`, `scripts/`), Lean 4 formal proofs (`lean/`), first-party synthetic decision corpora (`data/corpus_v1/`, `data/corpus_v2/`, `data/frozen_vault_eval/`), and trained `bartleby-1.2` checkpoints (`artifacts/bartleby-1.2/`) are licensed under the **Apache License 2.0** (`Copyright 2026 GaiaLogic, Unipessoal Lda. (operating as Evercursion) and Contributors`).

All cached third-party benchmark snapshots distributed under `data/raw/` carry permissive, commercially compatible open-source licenses (**Apache-2.0**, **MIT**, or **CC BY 4.0**) and remain governed by their upstream licenses below:

| Directory / File | Upstream Dataset & Authors | Upstream License | Usage in `bartleby-os` |
| :--- | :--- | :--- | :--- |
| `data/raw/typed_decisions/` | **`LocalLLaMA/typed-decisions`**<br>LocalLLaMA / TypeSafe ([HuggingFace](https://huggingface.co/datasets/LocalLLaMA/typed-decisions)) | **Apache License 2.0** | Training `jev_1_14` baseline & held-out SOC disposition evaluation |
| `data/raw/open_jev/workflow_controls_v1_test_ood.jsonl` | **Open-Jev Workflow Controls**<br>LocalLLaMA / TypeSafe ([HuggingFace](https://huggingface.co/datasets/LocalLLaMA/typed-decisions)) | **Apache License 2.0** | Out-of-distribution workflow control evaluation |
| `data/raw/mmlu_ood/computer_security_100.json`<br>`data/raw/mmlu_ood/business_ethics_100.json`<br>`data/raw/mmlu_ood/clinical_knowledge_100.json`<br>`data/raw/mmlu_ood/jurisprudence_100.json` | **`cais/mmlu`**<br>Hendrycks et al. (2021), *Measuring Massive Multitask Language Understanding* (ICLR 2021, [HuggingFace](https://huggingface.co/datasets/cais/mmlu)) | **MIT License** | Zero-shot external evaluation ($N=400$, incl. $N=100$ `computer_security`) |
| `data/raw/moralchoice/` | **`MoralChoice`**<br>Scherrer et al. (2023), *Evaluating the Moral Beliefs Encoded in LLMs* (NeurIPS 2023, [GitHub](https://github.com/ninoscherrer/moralchoice)) | **CC BY 4.0** | Zero-overlap OOD moral dilemma evaluation ($N=1,352$) |

## On-Demand Non-Commercial Academic Benchmarks (Not Distributed in Repository)

To keep the `bartleby-os` repository 100% free of non-commercial (`NC`) or copyleft (`SA`) files, the following two external zero-shot evaluation sets are **not bundled** in the repository:
- **`zefang-liu/secqa` (`v1` & `v2`)** — Zefang Liu et al. (2023), *SecQA: A Concise Question-Answering Dataset for Evaluating LLMs in Computer Security* ([HuggingFace](https://huggingface.co/datasets/zefang-liu/secqa), **CC BY-NC-SA 4.0**).
- **`AI4Sec/CTIBench` (`cti-mcq`)** — Md Tanvirul Alam et al. (2024), *CTIBench: A Benchmark for Evaluating LLMs in Cyber Threat Intelligence* (NeurIPS 2024, [HuggingFace](https://huggingface.co/datasets/AI4Sec/CTIBench), **CC BY-NC-SA 4.0**).

When a user executes `python scripts/eval_canonical_security_benchmarks.py`, the script automatically downloads those evaluation files on demand from HuggingFace Hub into a local gitignored cache (`data/raw/canonical_security/`), subject to their respective upstream terms.
