# PUSL 3205 — Lab 4: LoRA / QLoRA

Fictional computer shop assistant using SmolLM2-360M-Instruct. 36 training pairs, 12 held-out paraphrases.

## Run in VS Code
1. Open this folder, select a working Python 3.11/3.12 Jupyter kernel with PyTorch installed. For CPU use `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu` in that environment.
2. Open `Lab_04_LoRA.ipynb` and run Q1; restart kernel if needed, then run remaining cells in order.
3. For optional QLoRA install `requirements-qlora.txt` in the same kernel and set `USE_QLORA=True` before Q3. CPU uses ordinary LoRA.
4. Save the executed notebook. Commit the datasets, notebook, results and screenshots. PNGs are generated evidence panels, not literal VS Code screenshots; capture VS Code separately if required.

## Results status
Dataset files are complete and checked. Model download/training was not executed in the authoring environment; no GPU, loss or accuracy results are claimed. Running the notebook produces actual Q1–Q8 evidence, training logs, all 16 paired answers, held-out keyword scores and plots. Q8 duplicates Q7 in the source sheet, so it adds a quantitative comparison.

## Limitations
Synthetic dataset, small sample, overlapping facts between train/test, keyword metric can miss paraphrases or accept contradictions. CPU training may take considerable time. Dependencies are pinned but the full workflow has not been runtime-tested.
