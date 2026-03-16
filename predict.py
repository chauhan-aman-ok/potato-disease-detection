

import os
import sys
import argparse
import numpy as np
from PIL import Image
import tensorflow as tf

MODEL_PATH = os.path.join("model", "potato_model.h5")
IMAGE_SIZE = 128 


CLASS_NAMES = [
    "Potato Early Blight",   # Potato___Early_blight
    "Potato Late Blight",    # Potato___Late_blight
    "Healthy Potato Leaf"    # Potato___healthy
]

DISEASE_INFO = {
    "Potato Early Blight": {
        "cause"     : "Caused by the fungus Alternaria solani.",
        "symptoms"  : "Dark brown spots with concentric rings (target pattern) on older leaves.",
        "treatment" : "Apply fungicides like chlorothalonil. Remove infected leaves. Rotate crops."
    },
    "Potato Late Blight": {
        "cause"     : "Caused by the water mold Phytophthora infestans.",
        "symptoms"  : "Water-soaked dark lesions on leaves, white fungal growth underneath.",
        "treatment" : "Apply copper-based fungicides. Destroy infected plants immediately. Avoid overhead irrigation."
    },
    "Healthy Potato Leaf": {
        "cause"     : "No disease detected.",
        "symptoms"  : "Leaf appears healthy and green.",
        "treatment" : "Continue regular crop management practices."
    }
}


def load_model() -> tf.keras.Model:
    """
    Load the saved Keras model from disk.

    Returns:
        Loaded Keras model ready for inference.
    """
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model file not found at: {MODEL_PATH}")
        print("  Please run train.py first to train and save the model.")
        sys.exit(1)

    print(f"[INFO] Loading model from: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("[INFO] Model loaded successfully.\n")
    return model


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Load and preprocess a single image for model inference.

    Steps:
      1. Open image with Pillow
      2. Convert to RGB (handles grayscale or RGBA images)
      3. Resize to 128×128
      4. Normalize pixel values to [0, 1]
      5. Add batch dimension → shape: (1, 128, 128, 3)

    Args:
        image_path: Path to the input image file.

    Returns:
        Preprocessed NumPy array with shape (1, 128, 128, 3).
    """
    if not os.path.exists(image_path):
        print(f"[ERROR] Image file not found: {image_path}")
        sys.exit(1)

    img = Image.open(image_path).convert("RGB")

    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))

    img_array = np.array(img, dtype=np.float32) / 255.0

    img_array = np.expand_dims(img_array, axis=0)

    return img_array


def predict(model: tf.keras.Model, image_path: str) -> dict:
    """
    Run inference on a single image and return prediction results.

    Args:
        model       : Loaded Keras model.
        image_path  : Path to the leaf image.

    Returns:
        Dictionary containing predicted class, confidence, and all scores.
    """
    img_array = preprocess_image(image_path)

    predictions = model.predict(img_array, verbose=0)
    scores      = predictions[0]           

    
    predicted_index = int(np.argmax(scores))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence      = float(scores[predicted_index]) * 100

    return {
        "predicted_class" : predicted_class,
        "confidence"      : round(confidence, 2),
        "all_scores"      : {
            CLASS_NAMES[i]: round(float(scores[i]) * 100, 2)
            for i in range(len(CLASS_NAMES))
        }
    }


def print_results(image_path: str, result: dict):
    """Print formatted prediction results to the terminal."""

    predicted = result["predicted_class"]
    info      = DISEASE_INFO[predicted]

    print("=" * 60)
    print("  POTATO DISEASE DETECTION - RESULTS")
    print("=" * 60)
    print(f"  Image        : {image_path}")
    print(f"  Prediction   : {predicted}")
    print(f"  Confidence   : {result['confidence']}%")
    print()
    print("  Class Probabilities:")
    for cls, score in result["all_scores"].items():
        bar   = "█" * int(score / 5)   
        arrow = " ◄" if cls == predicted else ""
        print(f"    {cls:<28} {score:>6.2f}%  {bar}{arrow}")
    print()
    print("  Disease Information:")
    print(f"  • Cause     : {info['cause']}")
    print(f"  • Symptoms  : {info['symptoms']}")
    print(f"  • Treatment : {info['treatment']}")
    print("=" * 60)


def main():
  
    parser = argparse.ArgumentParser(
        description="Predict potato leaf disease from an image."
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the leaf image (e.g., --image leaf.jpg)"
    )
    args = parser.parse_args()

   
    model  = load_model()
    result = predict(model, args.image)
    print_results(args.image, result)


if __name__ == "__main__":
    main()
