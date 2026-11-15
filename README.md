# Document AI & Inference Benchmark

A reproducible portfolio project for receipt/document understanding: OCR baseline, Donut fine-tuning, structured evaluation, and inference benchmarking.

## Goal

Given a receipt image, predict its structured fields (items, subtotal, tax, total). Compare a traditional OCR + rules baseline with a Donut vision-language model, then measure the quality/speed/memory trade-off of inference configurations.

## Current scope (MVP)

1. Inspect and validate the CORD v2 dataset.
2. Build an OCR + rules baseline.
3. Fine-tune `naver-clova-ix/donut-base` on CORD v2.
4. Evaluate exact match and field-level metrics.
5. Benchmark FP32 / FP16 and, if supported, ONNX Runtime.
6. Publish code, model card, results, and a small Gradio demo.

## Repository layout

```text
configs/                 Experiment settings
scripts/                 Setup and data-inspection commands
src/evaluation/          Reusable metrics
notebooks/               Exploratory and explanatory notebooks
reports/figures/         Generated plots
reports/benchmark_template.csv
app/                     Demo application (later milestone)
tests/                   Unit tests
```

## Environment

- Python 3.11 recommended.
- Install PyTorch separately using the official selector: https://pytorch.org/get-started/locally/ . Choose Windows/Linux, pip, Python, and a CUDA build compatible with your NVIDIA driver. Do not install a random CUDA wheel copied from another setup.
- Then install the project dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verify the GPU:

```bash
python scripts/check_environment.py
nvidia-smi
```

If `torch.cuda.is_available()` is `False`, first check that the NVIDIA driver is installed and that you installed a CUDA-enabled PyTorch build. The CUDA toolkit installed separately is usually not required for standard PyTorch wheels.

## Dataset

CORD v2 is hosted at https://huggingface.co/datasets/naver-clova-ix/cord-v2 (CC BY 4.0). It contains receipt images and structured annotations. Run:

```bash
python scripts/inspect_cord.py
```

This downloads the dataset through Hugging Face Datasets, prints the available splits and columns, and writes one sample image plus its annotation to `artifacts/cord_sample/`. The script inspects the actual schema rather than assuming column names.

Do not commit the downloaded dataset, generated checkpoints, or large model weights to Git. Add them to `.gitignore`; publish model weights separately on the Hugging Face Hub if appropriate.

## Reproducibility rules

- Keep the official train/validation/test splits; do not tune on the test split.
- Record model ID, library versions, seed, image dimensions, batch size, precision, and hardware for every run.
- Benchmark after warm-up; measure multiple repetitions and report median and P95 latency, not a single timing.
- Compare quality and latency on exactly the same held-out examples.
- Never claim a speed-up unless you measured it on the same hardware and workload.

## First milestones

- [ ] Record GPU name, VRAM, driver, RAM, and Python version.
- [ ] Inspect CORD v2 and save a few sample images.
- [ ] Document the annotation structure and define the target fields.
- [ ] Implement and evaluate the OCR baseline.
- [ ] Smoke-test Donut inference before training.
- [ ] Fine-tune Donut and compare against the baselines.

## Important model note

The first training track uses the original Donut architecture and the Transformers `DonutProcessor` / `VisionEncoderDecoderModel` API. Dependencies keep Transformers below v5 for a predictable first implementation; revisit this constraint only after the pipeline works and is tested against the newer model API.
