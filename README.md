# Graduation Project: MedShield-AI

MedShield-AI is my graduation project. It is a website for checking brain MRI scans.

The website looks at one uploaded scan and answers three questions:

1. Is the MRI real, or does it look fake / edited?
2. If it is real, where is the tumor?
3. If it is real, what type is the tumor?

If the scan looks fake, the website stops and does not give a tumor type.

This is a student demo. It is not a hospital system, and the result is not a medical diagnosis.

## What is on the website

After login, the website has three main pages.

**Dashboard**  
A short page after login. From here I can go to upload or open old results.

**Upload Scan**  
This is the main page. I upload one MRI file or a ZIP, then press **Analyze scan**. The same page shows the result.

The upload page works in this order:

1. **Authenticity**  
   The detector checks if the slice is real or fake.  
   If it is fake, or the authenticity score is too low, the website withholds the diagnosis.

2. **Tumor location**  
   If the slice is real, the website marks the tumor area with an overlay and a heatmap.

3. **Tumor type**  
   If the slice is real, the classifier says one of:
   - glioma
   - meningioma
   - pituitary
   - no tumor  

   The page also shows the class probabilities and a Grad-CAM image.

**Results**  
A history of previous scans. I can open any old result and see the same images and scores again.

The website accepts:

- ZIP
- PNG, JPG, BMP, TIFF, WEBP
- DICOM
- NIfTI
- HDF5

The file must be 80 MB or smaller.

There are also sample images on the upload page, so I can try a real scan or a tampered scan without searching for a file.

## When the website withholds the tumor type

The diagnosis is withheld if any of these is true:

- the detector says the scan is fake
- fake probability is `0.50` or higher
- authenticity score is below `0.60`

Authenticity score = `1 - fake probability`.

In that case the website can still show the fake result and the tamper map, but `tumor_type` stays empty.

## Models behind the website

| Model | File | Job on the website |
| --- | --- | --- |
| Texture detector | `ai/texture_detector_best.pth` | Real vs fake, and tumor location |
| Tumor-type classifier | `ai/tumor_classifier_artifacts/model.pt` | glioma / meningioma / pituitary / no tumor |

The classifier runs only after the detector accepts the scan as real.

## Project folders

```
MedShield-AI/
  ai/           models, notebooks, detector weights, classifier
  backend/      FastAPI: login, upload, analysis, saved results
  frontend/     the website
  README.md     this file
```

## Dataset for tumor type

The tumor-type classifier is trained only on Kaggle `masoudnickparvar/brain-tumor-mri-dataset`.

Classes:

- `glioma`
- `meningioma`
- `notumor`
- `pituitary`

This Kaggle set has no fake labels. Fake detection is a separate model.

I did not mix the generated fake images into classifier train, val, or test.

On the official test folder, after removing duplicate files, the classifier got about **0.96 macro F1**. Glioma was the hardest class, with recall about **0.85**.

### Download

```bash
pip install kaggle
# Put kaggle.json in ~/.kaggle/
# On Windows: %USERPROFILE%\.kaggle\kaggle.json
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset
```

Windows PowerShell:

```powershell
pip install kaggle
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset
Expand-Archive .\brain-tumor-mri-dataset.zip -DestinationPath .\ai\data\brain-tumor-mri-dataset
```

Expected layout:

```
ai/data/brain-tumor-mri-dataset/
  Training/{glioma,meningioma,notumor,pituitary}
  Testing/{glioma,meningioma,notumor,pituitary}
```

## Run the website

You need these two files:

1. `ai/texture_detector_best.pth`
2. `ai/tumor_classifier_artifacts/model.pt`

### Backend

```bash
cd backend
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set the secret keys.

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

The website sends `/api/*` to the backend at `http://localhost:8000`.

### Backend settings

| Variable | Meaning |
| --- | --- |
| `TEXTURE_DETECTOR_CKPT` | Path to `ai/texture_detector_best.pth` |
| `AUTHENTICITY_THRESHOLD` | Minimum authenticity score. Default `0.60` |
| `FAKE_PROB_THRESHOLD` | Fake probability cutoff. Default `0.50` |
| `CLASSIFIER_CKPT` | Path to `ai/tumor_classifier_artifacts/model.pt` |
| `FORENSIC_SIDECAR_URL` | Optional extra checker. Leave empty to use the local detector only |

If Redis is running, analysis goes through the background worker. If Redis is not running, the API analyzes the scan in the same process.

## Train the tumor-type classifier

```bash
cd ai
pip install -r requirements.txt
jupyter notebook tumor_classifier_train.ipynb
```

The notebook checks the data first, then trains EfficientNet-B0 and saves the website files in `ai/tumor_classifier_artifacts/`.

I did not flip the MRI images left/right or rotate them by 90 degrees, because the slice orientation can matter.

## Train the detector

From `ai/`:

```bash
python train_texture_aware_detector.py
python training/finetune_clinical_scans.py
python training/refine_tumor_masks.py
python training/finetune_tumor_location.py
```

The website only needs the final file, `texture_detector_best.pth`.

## Note

MedShield-AI is a graduation project. The numbers and pictures on the website are model outputs for the demo, not a medical diagnosis.
