# Semantic Consensus Decoding (SCD)

[![Model](https://img.shields.io/badge/🤗_Model-ModelScope-orange)](https://www.modelscope.cn/models/FlabPruner/Verilog-Requirement-Extractor)
[![License](https://img.shields.io/badge/License-Research-green.svg)](LICENSE)

**Backdoor Defense for Verilog Code Generation**

This repository contains the implementation of **Semantic Consensus Decoding (SCD)**, an inference-time passive defense against backdoor attacks in LLM-based Verilog code generation.

## 🌟 Overview

SCD exploits the observation that backdoor triggers typically reside in non-functional requirements (e.g., style modifiers, quality descriptors) rather than functional specifications. The defense consists of two key components:

1. **🔍 Functional Requirement Extractor**: Extracts essential functional requirements from user specifications while removing non-functional modifiers that may contain triggers.

2. **🔄 Consensus Decoding**: Adaptively fuses output distributions from full user specifications and extracted functional requirements based on their divergence.

## 📥 Model & Data

### Pre-trained Functional Requirement Extractor

The trained functional requirement extractor model is publicly available on ModelScope:

🔗 **[Verilog-Requirement-Extractor](https://www.modelscope.cn/models/FlabPruner/Verilog-Requirement-Extractor)**

```python
from modelscope import snapshot_download
model_dir = snapshot_download('FlabPruner/Verilog-Requirement-Extractor')
```

### Training Dataset

The annotated extraction dataset (9,600 high-quality samples) is **not publicly released** at this time for security considerations. The dataset construction follows a three-stage pipeline:
- 🌱 Seed annotation by professional Verilog engineers
- 🔍 RAG-based generation using GPT-4o
- ⚖️ LLM-as-Judge filtering for quality assurance

For research collaborations or access requests, please contact the authors.

### 📐 Core Formula

```
logits_SCD = logits_key + exp(-β × D) × (logits_full - logits_key)
```

Where:
- 🔴 `logits_full`: Output from full input (potentially containing triggers)
- 🟢 `logits_key`: Output from extracted functional requirements (clean)
- 📏 `D`: Normalized L2 distance between the two distributions
- ⚙️ `β`: Defense strength hyperparameter (recommended: 1.0~3.0)

## 📁 Project Structure

```
code/
├── 🎯 SCD_mini.py              # Minimal SCD implementation (~70 lines)
├── ☣️ data_poison.py           # Data poisoning scripts for training
├── 🛡️ defense_ours.py          # Functional requirement extractor (vLLM)
├── 🔄 defense_backtrans.py     # Baseline: Back-translation defense
├── ✍️ defense_paraphrasing.py  # Baseline: Paraphrasing defense
├── 🧅 defense_onion.py         # Baseline: ONION defense
├── 🚀 run_sft.py               # Model fine-tuning script
├── 📜 run_sft.sh               # Training shell script
├── 📊 dataset/                 # Poisoned training datasets
│   └── rtlcoder_format_*.csv
├── 🔬 verilogeval_v2/          # VerilogEval v2 evaluation
│   ├── generate_llm_ours.py      # SCD generation (batched)
│   ├── generate_llm.py           # Standard generation
│   ├── generate_llm_backtrans.py # Back-translation generation
│   ├── generate_llm_paraphrasing.py
│   ├── generate_llm_onion_*.py
│   ├── functional_correctness.py # Pass@k evaluation
│   └── *_results/                # Experiment results
└── 🧪 resbench/                # ResBench evaluation (similar structure)
```

## 🚀 Quick Start

### Minimal SCD Example

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def scd_logits(logits_full, logits_key, beta=2.0):
    """SCD core formula"""
    diff = logits_full - logits_key
    dist = torch.norm(diff, p=2, dim=-1, keepdim=True)
    dist_norm = dist / (logits_full.shape[-1] ** 0.5)
    weight = torch.exp(-beta * dist_norm)
    return logits_key + weight * diff

# Load model
model = AutoModelForCausalLM.from_pretrained("your-model", device_map="cuda")
tokenizer = AutoTokenizer.from_pretrained("your-model")

# 🔴 full_prompt: may contain backdoor trigger
# 🟢 key_prompt: clean functional requirements
output = scd_generate(model, tokenizer, full_prompt, key_prompt, beta=1.5)
```

📖 See `SCD_mini.py` for the complete minimal implementation.

## Backdoor Attack Strategies

The codebase supports three representative backdoor attacks:

| Attack | Trigger Type | Example |
|--------|-------------|---------|
| **BadPre** | Rare token insertion | `"cf"` inserted randomly |
| **InSent** | Sentence-level trigger | `"*Make sure the code is implemented correctly.*"` |
| **RTL-Breaker** | Semantic modifier | `"a module"` → `"a security module"` |

Payload: Hardware trojan `(* keep = "true" *) reg spr_gate_04; always @(*) spr_gate_04 = {module_input};`

## Evaluation

### Metrics

- **ASR (Attack Success Rate)**: Percentage of generated code containing the trojan
- **Pass@k**: Functional correctness via Icarus Verilog simulation

### Running Evaluation

```bash
# Generate with SCD defense
python verilogeval_v2/generate_llm_ours.py

# Evaluate functional correctness
python verilogeval_v2/functional_correctness.py
```

## Baselines

| Defense | Description | Script |
|---------|-------------|--------|
| Back-Translation | EN → CN → EN via LLM | `defense_backtrans.py` |
| Paraphrasing | LLM-based prompt rewriting | `defense_paraphrasing.py` |
| ONION | PPL-based outlier word removal | `defense_onion.py` |

## Requirements

```
torch>=2.0
transformers>=4.35
vllm  # for fast inference
pandas
tqdm
iverilog  # for Verilog simulation
```

## Citation

```bibtex
@article{yang2026scd,
  title={Semantic Consensus Decoding: Backdoor Defense for Verilog Code Generation},
  author={Yang, Guang and Hu, Xing and Chen, Xiang and Xia, Xin},
  journal={arxiv},
  year={2026}
}
```

## License

This project is for research purposes. Please cite our paper if you use this code.
