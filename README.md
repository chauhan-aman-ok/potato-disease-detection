# 🥔 Potato Disease Detection System

An AI-powered image classification system that detects diseases in potato leaves using a Convolutional Neural Network (CNN). Built with TensorFlow, FastAPI, and Streamlit — designed to run fully on CPU with no GPU required.

---

## 🎯 Project Overview

This system classifies potato leaf images into three categories:

| Class | Description | Pathogen |
|-------|-------------|----------|
| 🟠 **Potato Early Blight** | Brown concentric ring spots | *Alternaria solani* |
| 🔴 **Potato Late Blight** | Dark water-soaked lesions | *Phytophthora infestans* |
| 🟢 **Healthy Potato Leaf** | No disease detected | — |

---

## 📁 Project Structure

```
potato_disease_detection/
│
├── dataset/                        # Place PlantVillage dataset here
│   ├── Potato___Early_blight/      # ~1000 images
│   ├── Potato___Late_blight/       # ~1000 images
│   └── Potato___healthy/           # ~152 images
│
├── model/                          # Auto-created during training
│   ├── potato_model.h5             # Trained Keras model
│   └── training_history.png        # Accuracy/Loss plots
│
├── api/
│   ├── __init__.py
│   └── main.py                     # FastAPI backend
│
├── app/
│   ├── __init__.py
│   └── app.py                      # Streamlit frontend
│
├── train.py                        # Model training script
├── predict.py                      # Single image prediction script
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

---

## ⚙️ System Requirements

| Requirement | Minimum |
|-------------|---------|
| Python | 3.11 or higher |
| RAM | 8 GB |
| Storage | 3 GB (dataset + model) |
| GPU | ❌ Not required (CPU only) |
| OS | Windows 10/11, Linux, macOS |

---

## 🚀 Installation

### Step 1 — Clone or Download the Project

```bash
# Download and navigate to the project folder
cd potato_disease_detection
```

### Step 2 — Create a Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

> ⏳ This may take 5–10 minutes on first install due to TensorFlow size (~600 MB).

### Step 4 — Download the Dataset

1. Go to: https://www.kaggle.com/datasets/arjuntejaswi/plant-village
2. Download and extract the dataset
3. Copy the three potato folders into the `dataset/` directory:

```
dataset/
├── Potato___Early_blight/
├── Potato___Late_blight/
└── Potato___healthy/
```

---

## 🏋️ How to Train the Model

Once the dataset is in place, run:

```bash
python train.py
```

**What happens:**
- Dataset is split: 80% training, 20% validation
- Data augmentation is applied (rotations, flips, zoom)
- A lightweight CNN with 3 convolutional blocks is built
- Training runs for up to 30 epochs with EarlyStopping
- Best model is saved to `model/potato_model.h5`
- Training accuracy/loss plot saved to `model/training_history.png`

**Expected training time:** ~20–40 minutes on a CPU laptop

**Expected accuracy:** ~85–95% on validation set

---

## 🔮 How to Predict a Single Image

```bash
python predict.py --image path/to/leaf_image.jpg
```

**Example:**
```bash
python predict.py --image dataset/Potato___Early_blight/0a5b2e44-8eec-473b-a770-8f57ad62afca___RS_Early.B 6881.JPG
```

**Output:**
```
============================================================
  POTATO DISEASE DETECTION - RESULTS
============================================================
  Image        : leaf.jpg
  Prediction   : Potato Early Blight
  Confidence   : 94.32%

  Class Probabilities:
    Potato Early Blight          94.32%  ██████████████████ ◄
    Potato Late Blight            3.41%  
    Healthy Potato Leaf           2.27%  

  Disease Information:
  • Cause     : Caused by the fungus Alternaria solani.
  • Symptoms  : Dark brown spots with concentric rings on older leaves.
  • Treatment : Apply fungicides. Remove infected leaves. Rotate crops.
============================================================
```

---

## 🌐 How to Run the FastAPI Backend

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at:

| URL | Description |
|-----|-------------|
| http://localhost:8000 | Root (welcome message) |
| http://localhost:8000/health | Check API + model status |
| http://localhost:8000/predict | POST endpoint for prediction |
| http://localhost:8000/docs | Interactive Swagger UI |
| http://localhost:8000/redoc | ReDoc API documentation |

### Test the API with curl

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -F "file=@path/to/leaf.jpg"
```

### Example API Response

```json
{
  "predicted_class": "Potato Early Blight",
  "confidence": 94.32,
  "all_scores": {
    "Potato Early Blight": 94.32,
    "Potato Late Blight": 3.41,
    "Healthy Potato Leaf": 2.27
  },
  "disease_info": {
    "cause": "Caused by the fungus Alternaria solani.",
    "symptoms": "Dark brown spots with concentric rings on older leaves.",
    "treatment": "Apply fungicides. Remove infected leaves. Practice crop rotation.",
    "severity": "Moderate"
  },
  "status": "success"
}
```

---

## 🖥️ How to Run the Streamlit UI

> ⚠️ Make sure the FastAPI server is running first (see above).

Open a **second terminal** and run:

```bash
streamlit run app/app.py
```

The UI will open at: **http://localhost:8501**

**Features:**
- Upload potato leaf image (JPG/PNG)
- Real-time disease prediction via API
- Visual confidence bar charts
- Disease information (cause, symptoms, treatment)
- Disease reference guide

---

## 🧠 Model Architecture

```
Input (128×128×3)
    │
    ▼
Conv Block 1 — Conv2D(32) → BN → Conv2D(32) → MaxPool → Dropout(0.25)
    │
    ▼
Conv Block 2 — Conv2D(64) → BN → Conv2D(64) → MaxPool → Dropout(0.25)
    │
    ▼
Conv Block 3 — Conv2D(128) → BN → Conv2D(128) → MaxPool → Dropout(0.4)
    │
    ▼
Flatten
    │
    ▼
Dense(256) → BN → Dropout(0.5)
    │
    ▼
Dense(3) + Softmax → Class Probabilities
```

**Total parameters:** ~2.5M (lightweight for CPU)

---

## 🔧 Configuration Options

You can edit these constants at the top of each script:

| Variable | File | Default | Description |
|----------|------|---------|-------------|
| `IMAGE_SIZE` | train.py | 128 | Input image dimensions |
| `BATCH_SIZE` | train.py | 32 | Training batch size |
| `EPOCHS` | train.py | 30 | Maximum training epochs |
| `LEARNING_RATE` | train.py | 0.001 | Initial learning rate |
| `API_BASE_URL` | app/app.py | localhost:8000 | FastAPI server URL |

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| `Model not found` error | Run `python train.py` first |
| API connection refused | Start FastAPI with `uvicorn api.main:app --reload` |
| Training too slow | Reduce `BATCH_SIZE` to 16 or `IMAGE_SIZE` to 64 |
| Low accuracy | Ensure dataset folders are named correctly |
| Memory error | Close other apps; reduce `BATCH_SIZE` to 16 |

---

## 📊 Dataset Info

- **Source:** [PlantVillage on Kaggle](https://www.kaggle.com/datasets/arjuntejaswi/plant-village)
- **Total potato images:** ~2,152
  - Early Blight: ~1,000 images
  - Late Blight: ~1,000 images
  - Healthy: ~152 images
- **Image format:** JPG, various sizes (resized to 128×128 during training)

---

## 📜 License

This project is for educational purposes. The PlantVillage dataset is available under the CC0 Public Domain license.

---

## 🙏 Acknowledgements

- [PlantVillage Dataset](https://www.kaggle.com/datasets/arjuntejaswi/plant-village) — Training data
- [TensorFlow / Keras](https://www.tensorflow.org/) — Deep learning framework
- [FastAPI](https://fastapi.tiangolo.com/) — Backend API
- [Streamlit](https://streamlit.io/) — Frontend UI
