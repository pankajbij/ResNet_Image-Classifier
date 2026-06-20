# ResNet Image Classifier

A Flask web app that lets users upload any image and get the top prediction using a pretrained **ResNet50** model (ImageNet weights) via Keras.

## Project Structure

```
resnet-classifier/
├── app.py                  # Flask app + ResNet50 inference
├── templates/
│   └── index.html          # Upload UI (Jinja2)
├── static/
│   ├── css/
│   │   └── style.css       # External stylesheet
│   └── uploads/            # Uploaded images (auto-created)
├── requirements.txt
└── README.md
```

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
python app.py
```

Open your browser at: **http://localhost:5000**

## How It Works

1. User uploads an image (drag & drop or browse)
2. Flask saves the image and runs it through ResNet50
3. Top-1 ImageNet class prediction with confidence score is returned
4. Result is displayed below the uploaded image

## Model Details

| Property | Value |
|---|---|
| Architecture | ResNet50 |
| Weights | ImageNet (Keras) |
| Input size | 224 × 224 |
| Classes | 1000 (ImageNet) |
| Framework | Keras + TensorFlow |
| Output | Top-1 prediction + confidence % |
