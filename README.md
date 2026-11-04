# MedShield-AI

Medical MRI authenticity and tumor analysis platform.

## Packages

| Path | Role |
|------|------|
| `ai/` | Training notebooks, MedForge model, Gradio demo |
| `backend/` | FastAPI services (auth, encrypted upload/audit) |

## Quick start (demo)

```bash
cd ai
pip install -r requirements.txt
# place medforge_multitask_best.pth in this folder (not committed)
python app.py
```

## Notes

- Model weights (`*.pth`) and datasets are excluded via `.gitignore`.
- Train with `ai/medforge_finetune_braTS.ipynb`.
