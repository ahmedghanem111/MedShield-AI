# AI part

The model does three jobs:

- detect a tumor
- say if the image is real or fake
- mark where the tumor is

## Files

- `medforge/` model code
- `app.py` demo page
- `medforge_finetune_braTS.ipynb` training
- `generate_fake_mri.ipynb` old fake images
- `generate_monai_tumor_insert.ipynb` new fake images

## Run

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:7860

The weight file should be `medforge_multitask_best.pth` in this folder.
