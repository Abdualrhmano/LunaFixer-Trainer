# LunaFixer Trainer

A research-oriented Python training pipeline for adapting code language models to bug-fix examples with 4-bit quantization and LoRA/QLoRA techniques.

## What is in this repository

- `main.py` defines `TrainingConfig` and the `LunaFixerTrainer` class.
- Loads bug-fix examples containing `buggy_code`, `fixed_code`, and an optional `explanation`.
- Builds supervised fine-tuning text, prepares a causal language model, applies PEFT LoRA adapters, and configures an SFT training loop.
- Saves checkpoints and supports adapter-assisted inference through the trainer class.
- `bugfix_dataset.json` is the checked-in sample dataset.

## Stack

Python, PyTorch, Transformers, Datasets, PEFT, BitsAndBytes, TRL, Accelerate, and Pandas.

## Setup

Use a supported Linux/CUDA environment for 4-bit training; the exact PyTorch and BitsAndBytes wheels depend on the host platform.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The current repository defines the training workflow as a Python class rather than a complete command-line launcher. A minimal orchestration flow is:

```python
from main import LunaFixerTrainer, TrainingConfig

trainer = LunaFixerTrainer(TrainingConfig())
dataset = trainer.load_and_preprocess_data()
trainer.setup_model_and_tokenizer()
trainer.setup_trainer(dataset)
trainer.train()
```

Set `DATASET_PATH` and `OUTPUT_DIR` in the environment to select the dataset and checkpoint directory. The dataset must follow the expected bug-fix field schema.

## Important limitations and security

- This is a training prototype, not a validated autonomous repair service. Generated patches require code review and automated tests.
- The model and tokenizer are loaded with `trust_remote_code=True`. Only use reviewed model repositories and pinned revisions; untrusted remote model code can execute during loading.
- The checked-in sample dataset is very small and is not evidence of model quality.
- Training requires substantial disk, memory, and compatible accelerator software. No pre-trained weights or trained adapters are included.
- Do not place private source code, credentials, or customer data in training datasets without authorization and an appropriate data-governance process.

## Repository status

The source currently contains the core training class and sample dataset. Dataset validation, a reproducible CLI, pinned dependency lock, evaluation benchmark, and a safe isolated inference service are future work.

## License

No license file is currently present. Reuse and redistribution permissions have not been granted explicitly.
