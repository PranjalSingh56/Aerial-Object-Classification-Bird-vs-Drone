# Aerial Object Classification: Bird vs Drone

A deep learning project that classifies aerial images as **Bird** or **Drone**, using a Custom CNN and a Transfer Learning model (MobileNetV2) built with TensorFlow/Keras.

Telling birds and drones apart matters in airspace safety, wildlife protection and security surveillance, where a wrong identification can cause accidents or missed threats.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Real-World Use Cases](#real-world-use-cases)
3. [Dataset](#dataset)
4. [Project Workflow](#project-workflow)
5. [Models](#models)
6. [Results](#results)
7. [Installation](#installation)
8. [How to Run](#how-to-run)
9. [Project Structure](#project-structure)
10. [Tech Stack](#tech-stack)
11. [Limitations and Future Work](#limitations-and-future-work)

---

## Problem Statement

Build a model that takes an aerial image and predicts whether it contains a **bird** or a **drone** (binary image classification). Two approaches are built and compared:

- A **Custom CNN** trained from scratch
- A **Transfer Learning** model using **MobileNetV2** pre-trained on ImageNet

The best model is saved as a `.keras` file for use in a Streamlit app.

## Real-World Use Cases

| Use case | How this project helps |
|---|---|
| Wildlife protection | Detect birds near wind farms and airports |
| Security and defense | Identify drones in restricted airspace |
| Airport bird-strike prevention | Monitor runway zones for bird activity |
| Environmental research | Track bird populations from aerial footage without misclassification |

## Dataset

**Classification dataset** (RGB `.jpg` images, two classes: `bird`, `drone`)

| Split | Bird | Drone | Total |
|---|---|---|---|
| Train | 1414 | 1248 | 2662 |
| Valid | 217 | 225 | 442 |
| Test | 121 | 94 | 215 |

The classes are fairly balanced in the training set (about 53% bird and 47% drone).

Expected folder layout:

```
classification_dataset/
├── train/
│   ├── bird/
│   └── drone/
├── valid/
│   ├── bird/
│   └── drone/
└── test/
    ├── bird/
    └── drone/
```

An object detection dataset in YOLOv8 format (3319 images with `.txt` labels) is also provided for the optional detection task. It is not used in this notebook.

## Project Workflow

1. **Set up and get the data**: mount Google Drive, download the dataset with `gdown`, extract and organise the folders.
2. **Understand the data**: count images per class and split to check for imbalance.
3. **Preprocess**: resize images to 224 x 224 and normalise pixel values to [0, 1].
4. **Augment** (training set only): rotation, shifts, shear, zoom and horizontal flip.
5. **Build models**: Custom CNN and MobileNetV2 transfer learning.
6. **Train**: up to 10 epochs with `EarlyStopping` and `ModelCheckpoint`.
7. **Evaluate**: test loss and accuracy, classification report (precision, recall, F1) and confusion matrix.
8. **Save** the best model for deployment.

## Models

### Model 1: Custom CNN

```
Conv2D(32) -> BatchNorm -> MaxPool
Conv2D(64) -> BatchNorm -> MaxPool
Conv2D(128) -> BatchNorm -> MaxPool
Flatten -> Dense(128, relu) -> Dropout(0.5) -> Dense(1, sigmoid)
```

### Model 2: Transfer Learning (MobileNetV2)

```
MobileNetV2 (ImageNet weights, frozen)
-> GlobalAveragePooling2D -> Dense(128, relu) -> Dropout(0.5) -> Dense(1, sigmoid)
```

### Shared training setup

| Setting | Value |
|---|---|
| Image size | 224 x 224 |
| Batch size | 32 |
| Max epochs | 10 |
| Optimizer | Adam |
| Loss | Binary cross-entropy |
| Metrics | Accuracy, Precision, Recall |
| Callbacks | EarlyStopping (patience 3, best weights restored), ModelCheckpoint (best validation loss) |

The output is a probability between 0 and 1. Values above 0.5 mean **drone** (class 1), otherwise **bird** (class 0).

## Results

Fill in these values after running the notebook.

| Model | Test accuracy | Precision | Recall | F1-score | Training time |
|---|---|---|---|---|---|
| Custom CNN | _ | _ | _ | _ | _ |
| MobileNetV2 (transfer learning) | _ | _ | _ | _ | _ |

Add your confusion matrix images here, for example:

```markdown
![Confusion matrix](images/confusion_matrix.png)
```

## Installation

**Requirements:** Python 3.9 or newer. A GPU is recommended (Google Colab's free GPU works well).

```bash
git clone <your-repo-url>
cd <your-repo-folder>

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

**requirements.txt**

```
tensorflow
numpy
matplotlib
seaborn
scikit-learn
gdown
streamlit
pillow
```
** or you can install this way
```
pip install streamlit tensorflow pillow numpy
```
to run steamlit on terminal 
```
python -m streamlit run app.py
```
## How to Run

### 1. Train and evaluate (Google Colab recommended)

1. Open the notebook in Google Colab and set the runtime to GPU.
2. Run the cells in order. The notebook downloads and prepares the dataset automatically.
3. If you downloaded the dataset as a zip file, update `local_zip_path` in the extraction cell to match your file name.
4. When training finishes, the best model is saved as `aerial_bird_drone_mobilenet.keras`.

> The line starting with `!gdown` works only in Colab/Jupyter. In a normal Python file, run the command in a terminal.

### 2. Make a prediction

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("aerial_bird_drone_mobilenet.keras")

img = image.load_img("sample.jpg", target_size=(224, 224))
x = image.img_to_array(img) / 255.0        # same scaling as training
x = np.expand_dims(x, axis=0)

prob = float(model.predict(x)[0][0])
label = "Drone" if prob > 0.5 else "Bird"
confidence = prob if prob > 0.5 else 1 - prob
print(f"{label} ({confidence:.2%} confidence)")
```

### 3. Streamlit app (deployment)

Place `aerial_bird_drone_mobilenet.keras` next to your `app.py`, then run:

```bash
streamlit run app.py
```

The app should let users upload an image and see the predicted class (Bird or Drone) with a confidence score.

## Project Structure

Suggested layout for the repository:

```
.
├── notebook.ipynb                      # Data prep, training, evaluation
├── aerial_bird_drone_mobilenet.keras   # Final saved model
├── app.py                              # Streamlit app
├── requirements.txt
├── images/                             # Charts and confusion matrices
└── README.md
```

## Tech Stack

- **Language:** Python
- **Deep learning:** TensorFlow / Keras
- **Evaluation:** scikit-learn
- **Visualisation:** Matplotlib, Seaborn
- **Deployment:** Streamlit
- **Environment:** Google Colab

## Limitations and Future Work

- Only classification is implemented. **YOLOv8 object detection** (bounding boxes) is a planned extension using the provided detection dataset.
- Add **accuracy and loss curves** from the training history.
- Use MobileNetV2's own preprocessing (scaling to [-1, 1]) and **fine-tune** the top layers of the base model.
- Try other backbones such as ResNet50 or EfficientNetB0.
- Test on real-world footage with varied lighting, distance and weather.

## License
MIT
