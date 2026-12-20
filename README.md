# MedShield-AI

This project checks brain MRI slices. It says if a slice is real or fake, and if it has a tumor.

## Folders

- `ai/` has the model, the notebooks, and the demo
- `backend/` has the website API (login and file upload)

## Run the demo

```bash
cd ai
pip install -r requirements.txt
python app.py
```

Put the trained file `medforge_multitask_best.pth` in the `ai` folder first.
The training notebook is `ai/medforge_finetune_braTS.ipynb`.
