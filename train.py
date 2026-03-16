
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

DATASET_DIR   = "dataset"         
MODEL_DIR     = "model"            
MODEL_PATH    = os.path.join(MODEL_DIR, "potato_model.h5")

IMAGE_SIZE    = 128                
BATCH_SIZE    = 32                 
EPOCHS        = 1
LEARNING_RATE = 0.001              
CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy"
]
os.makedirs(MODEL_DIR, exist_ok=True)


def create_data_generators():
    """Create train, validation, and test data generators."""

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,      
        rotation_range=20,          
        width_shift_range=0.1,      
        height_shift_range=0.1,      
        shear_range=0.1,             
        zoom_range=0.2,             
        horizontal_flip=True,      
        fill_mode="nearest",        
        validation_split=0.2         
    )

    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",   
        subset="training",           
        shuffle=True,
        seed=42
    )
    val_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",        
        shuffle=False,
        seed=42
    )

    test_generator = test_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    return train_generator, val_generator, test_generator




def build_model(num_classes: int) -> models.Sequential:
    """
    Build a lightweight CNN for image classification.

    Args:
        num_classes: Number of output classes (3 for this project)

    Returns:
        Compiled Keras Sequential model
    """

    model = models.Sequential([

        
        layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),  

        
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),                     
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(pool_size=(2, 2)),          
        layers.Dropout(0.25),                           

     
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(pool_size=(2, 2)),           
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(pool_size=(2, 2)),            
        layers.Dropout(0.4),

        
        layers.Flatten(),                              
        layers.Dense(256, activation="relu"),            
        layers.BatchNormalization(),
        layers.Dropout(0.5),                           
        layers.Dense(num_classes, activation="softmax") 
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy", 
        metrics=["accuracy"]
    )

    return model




def get_callbacks() -> list:
    """Return list of Keras training callbacks."""

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=7,                 
        restore_best_weights=True,   
        verbose=1
    )
    checkpoint = ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,         
        verbose=1
    )
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,                 
        patience=3,
        min_lr=1e-6,
        verbose=1
    )

    return [early_stop, checkpoint, reduce_lr]




def plot_training_history(history):
    """Save training accuracy and loss curves as PNG."""

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(history.history["accuracy"],     label="Train Accuracy", color="steelblue")
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy",   color="orange")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["loss"],     label="Train Loss", color="steelblue")
    axes[1].plot(history.history["val_loss"], label="Val Loss",   color="orange")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(MODEL_DIR, "training_history.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\n[INFO] Training plot saved to: {plot_path}")

def main():
    print("=" * 60)
    print("  Potato Disease Detection - Model Training")
    print("=" * 60)

    if not os.path.exists(DATASET_DIR):
        print(f"\n[ERROR] Dataset directory '{DATASET_DIR}' not found!")
        print("  Please download the PlantVillage dataset from Kaggle")
        print("  and place the 3 potato class folders inside 'dataset/'")
        print("  Expected structure:")
        for cls in CLASS_NAMES:
            print(f"    dataset/{cls}/")
        return

    print("\n[1/4] Loading dataset...")
    train_gen, val_gen, test_gen = create_data_generators()

    num_classes  = len(train_gen.class_indices)
    num_train    = train_gen.samples
    num_val      = val_gen.samples
    num_test     = test_gen.samples

    print(f"  Classes found : {train_gen.class_indices}")
    print(f"  Training imgs : {num_train}")
    print(f"  Validation    : {num_val}")
    print(f"  Test imgs     : {num_test}")

    print("\n[2/4] Building CNN model...")
    model = build_model(num_classes)
    model.summary()

    print(f"\n[3/4] Training for up to {EPOCHS} epochs...")
    print("  (EarlyStopping will stop if no improvement for 7 epochs)\n")

    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=get_callbacks(),
        verbose=1
    )
    print("\n[4/4] Evaluating on test set...")
    test_loss, test_accuracy = model.evaluate(test_gen, verbose=0)
    print(f"  Test Accuracy : {test_accuracy * 100:.2f}%")
    print(f"  Test Loss     : {test_loss:.4f}")

    plot_training_history(history)

    print(f"\n[DONE] Model saved to: {MODEL_PATH}")
    print("  You can now run predict.py or start the API/UI!")
    print("=" * 60)


if __name__ == "__main__":
    main()
