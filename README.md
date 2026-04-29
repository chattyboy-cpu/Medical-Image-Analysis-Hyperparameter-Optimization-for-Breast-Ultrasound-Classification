# Breast Ultrasound Classification with Deep Learning & Hyperparameter Tuning

This project implement a robust pipeline for classifying Breast Ultrasound images from the **BreastMNIST** (MedMNIST v2) dataset. It compares advanced architectures (**ResNet50** vs. a custom **AlexNet-like** CNN) and uses **Weights & Biases (W&B)** for automated hyperparameter optimization (Grid Search).

## 🚀 Key Features

- **Multi-Architecture Comparison**: Evaluates Transfer Learning with **ResNet50** (ImageNet weights) against a custom-built **AlexNet** architecture.
- **Automated Hyperparameter Tuning**: Integrated with **W&B Sweeps** to optimize:
  - Batch Size (16, 30)
  - Learning Rate (0.001, 0.0001)
  - Hidden Unit Count
  - Image Resolution (64x64, 128x128)
- **Medical Imaging Focus**: Utilizes the **BreastMNIST** dataset, handling binary classification of benign vs. malignant ultrasound findings.
- **High-Quality Upscaling**: Employs **LANCZOS3** interpolation to maintain image clarity when upscaling from low-resolution ($28 \times 28$) medical source images.
- **Real-time Monitoring**: Full integration with `WandbMetricsLogger` for real-time tracking of validation accuracy and loss curves.

## 📊 Dataset: BreastMNIST
The dataset is part of the **MedMNIST v2** collection, consisting of 780 breast ultrasound images categorized into 2 classes (Binary Classification).

## 🛠️ Tech Stack
- **Framework**: TensorFlow / Keras
- **Dataset**: MedMNIST
- **Experiment Tracking**: Weights & Biases (W&B)
- **Visualization**: Matplotlib

## 📋 How to Run
1. **Clone the repository**
2. **Install dependencies**:
   ```bash
   pip install tensorflow medmnist wandb matplotlib numpy
   ```
3. **Login to W&B**:
   ```bash
   wandb login
   ```
4. **Run the Sweep**:
   ```bash
   python med01.py
   ```

## 📈 Results
The project generates a comprehensive report on the Weights & Biases dashboard, including a **Parallel Coordinates Plot** and a **Parameter Importance** heatmap to identify the best-performing model configuration.(https://wandb.ai/dr-laminchatty-university-of-l-aquila/breast_mnist_classification_v2?nw=nwuserdrlaminchatty)



