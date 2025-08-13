# Computer Vision for Biological Image Analysis (Retinal Fluorescence Demo)
Run-and-publish pipeline: OpenCV preprocessing → handcrafted features → RandomForest classification.

## Quickstart
```bash
python -m venv .venv && . .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/retina_cv/generate_dummy.py
python src/retina_cv/preprocess.py --config src/retina_cv/config.yaml
python src/retina_cv/train.py --config src/retina_cv/config.yaml
python src/retina_cv/predict.py --config src/retina_cv/config.yaml --image data/raw/img_test_01.png
```
Or use the single-file demo:
```bash
python retinal_cv_singlefile.py
```
