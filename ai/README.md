# AI part

The model does three jobs:

- detect a tumor
- say if the image is real or fake
- mark where the tumor is

## Files

- `medforge/` model code
- `app.py` demo page
- `train_texture_aware_detector.py` texture detector training
- `texture_detector_best.pth` trained detector used by the website
- `medforge_finetune_braTS.ipynb` training
- `generate_fake_mri.ipynb` old fake images
- `generate_monai_tumor_insert.ipynb` new fake images

## Run

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:7860

The website uses `texture_detector_best.pth` in this folder.
The Gradio demo still uses `medforge_multitask_best.pth`.
