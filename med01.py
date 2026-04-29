import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import wandb
from wandb.integration.keras import WandbMetricsLogger
import medmnist
from medmnist import INFO
import matplotlib.pyplot as plt

# --- 1. Dataset Setup (BreastMNIST) ---
data_flag = 'breastmnist'
info = INFO[data_flag]
num_classes = len(info['label'])
# Fix: Access the class via medmnist.dataset module
import medmnist.dataset as datasets
DataClass = getattr(datasets, info['python_class'])

# Load the data
train_dataset = DataClass(split='train', download=True)
val_dataset = DataClass(split='val', download=True)

# --- Visualize Images ---
def show_images(dataset, num_images=5):
    plt.figure(figsize=(15, 5))
    for i in range(num_images):
        img, label = dataset[i]
        plt.subplot(1, num_images, i + 1)
        plt.imshow(img, cmap='gray')
        plt.title(f"Label: {label}")
        plt.axis('off')
    plt.show(block=False)
    plt.pause(3)
    plt.close()

print("Displaying samples from BreastMNIST...")
show_images(train_dataset)

def preprocess_medmnist(dataset, img_size):
    images = []
    labels = []
    for img, label in dataset:
        img_array = np.array(img.convert('RGB')) / 255.0
        images.append(img_array)
        labels.append(label)
    
    images = np.array(images)
    labels = np.array(labels)
    
    # Using Lanczos interpolation to reduce blurriness during upscaling
    images_resized = tf.image.resize(
        images, 
        [img_size, img_size],
        method=tf.image.ResizeMethod.LANCZOS3
    ).numpy()
    return images_resized, labels

# --- 2. W&B Sweep Configuration ---
sweep_config = {
    'method': 'grid',
    'metric': {
        'name': 'val_accuracy',
        'goal': 'maximize'
    },
    'parameters': {
        'model_type': {'values': ['resnet50', 'alexnet_like']},
        'batch_size': {'values': [16, 30]},
        'learning_rate': {'values': [0.001, 0.0001]},
        'hidden_nodes': {'values': [128, 64]},
        'img_size': {'values': [64, 128]}, 
        'epochs': {'values': [10, 5]}
    }
}

sweep_id = wandb.sweep(sweep_config, project="breast_mnist_advanced_v2")

# --- 3. Training Function ---
def train():
    with wandb.init() as run:
        config = wandb.config
        
        x_train, y_train = preprocess_medmnist(train_dataset, config.img_size)
        x_val, y_val = preprocess_medmnist(val_dataset, config.img_size)

        # --- 4. Advanced Model Selection ---
        if config.model_type == 'resnet50':
            base_model = tf.keras.applications.ResNet50(
                input_shape=(config.img_size, config.img_size, 3),
                include_top=False,
                weights='imagenet'
            )
            base_model.trainable = False
            
            model = keras.Sequential([
                base_model,
                keras.layers.GlobalAveragePooling2D(),
                keras.layers.Dense(config.hidden_nodes, activation="relu"),
                keras.layers.Dropout(0.5),
                keras.layers.Dense(num_classes, activation="softmax")
            ])
        else: # AlexNet-like structure
            model = keras.Sequential([
                keras.layers.Conv2D(96, kernel_size=(11, 11), strides=(4, 4), activation='relu', input_shape=(config.img_size, config.img_size, 3)),
                keras.layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2)),
                keras.layers.BatchNormalization(),
                
                keras.layers.Conv2D(256, kernel_size=(5, 5), activation='relu', padding='same'),
                keras.layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2)),
                keras.layers.BatchNormalization(),
                
                keras.layers.Flatten(),
                keras.layers.Dense(config.hidden_nodes, activation='relu'),
                keras.layers.Dropout(0.5),
                keras.layers.Dense(num_classes, activation='softmax')
            ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=config.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        model.fit(
            x_train, y_train,
            validation_data=(x_val, y_val),
            batch_size=config.batch_size,
            epochs=config.epochs,
            callbacks=[WandbMetricsLogger()]
        )

if __name__ == "__main__":
    # Ensure W&B login if not already done
    # wandb.login() 
    try:
        wandb.agent(sweep_id, function=train, count=5)
    except Exception as e:
        print(f"Error starting agent: {e}")

