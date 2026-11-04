# MedShield AI

Multi-task MRI analysis: tumor detection, authenticity (real vs synthetic), and localization.

## Layout

```text
ai/
  medforge/           # model + inference
  app.py              # Gradio demo
  medforge_finetune_braTS.ipynb
  generate_fake_mri.ipynb
```

Weights are local only (`*.pth` is gitignored). Place the trained file at:

```text
ai/medforge_multitask_best.pth
```

## Run the demo

```bash
cd ai
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:7860`.

## Train

Use `medforge_finetune_braTS.ipynb` (Restart kernel → Run All). The notebook writes `medforge_multitask_best.pth` in this folder.
