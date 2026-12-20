# MedShield-AI

This project checks brain MRI slices. It says if a slice is real or fake, and if it has a tumor.

## Folders

- `ai/` has the model, the notebooks, and the demo
- `backend/` has the website API (login, scan upload, and model results)
- `frontend/` has the website for uploading scans and viewing results

## Run the website

1. Put `texture_detector_best.pth` in the `ai` folder.
2. In `backend/`, copy `.env.example` to `.env` and set the secret keys.
3. Start the API from `backend/`:

```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

4. Start the website from `frontend/`:

```bash
npm install
npm run dev
```

Then open http://localhost:3000

If Redis is running, audits use the background worker. If Redis is not running, the API analyzes the scan in the same process.

## Run the demo

```bash
cd ai
pip install -r requirements.txt
python app.py
```

Put the trained file `medforge_multitask_best.pth` in the `ai` folder first.
The training notebook is `ai/medforge_finetune_braTS.ipynb`.
