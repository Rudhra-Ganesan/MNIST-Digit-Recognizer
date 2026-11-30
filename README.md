<div align="center">

# 🧠 MNIST From Scratch

### A handwritten digit classifier built with nothing but **NumPy** and math

No TensorFlow. No PyTorch. No Keras. Just matrices, derivatives, and gradient descent.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)

</div>

---

## 📖 Overview

This project implements a **two-layer neural network from first principles** to recognise handwritten digits (0–9) from the [Kaggle Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer) dataset (MNIST).

Every piece of the learning pipeline is written by hand:

- ✅ Parameter initialisation
- ✅ Forward propagation
- ✅ ReLU and Softmax activations
- ✅ One-hot encoding
- ✅ Backpropagation (hand-derived gradients)
- ✅ Gradient descent updates

The goal is understanding *how* a neural network actually learns, not just calling `model.fit()`.

---

## 🏗️ Network Architecture

```
   Input Layer            Hidden Layer           Output Layer
   784 neurons     ──▶    10 neurons      ──▶    10 neurons
  (28×28 pixels)            ReLU                  Softmax
                                                (digit 0–9)
```

| Layer   | Shape      | Activation | Parameters               |
| ------- | ---------- | ---------- | ------------------------ |
| Input   | 784 × m    | —          | —                        |
| Hidden  | 10 × m     | ReLU       | `w1 (10×784)`, `b1 (10×1)` |
| Output  | 10 × m     | Softmax    | `w2 (10×10)`, `b2 (10×1)`  |

> **Total trainable parameters:** 7,960

---

## 🧮 The Math

### Forward propagation

$$Z^{[1]} = W^{[1]} X + b^{[1]}$$

$$A^{[1]} = \text{ReLU}(Z^{[1]})$$

$$Z^{[2]} = W^{[2]} A^{[1]} + b^{[2]}$$

$$A^{[2]} = \text{softmax}(Z^{[2]})$$

### Backward propagation

$$dZ^{[2]} = A^{[2]} - Y_{\text{one-hot}}$$

$$dW^{[2]} = \frac{1}{m}\, dZ^{[2]} A^{[1]T} \qquad db^{[2]} = \frac{1}{m}\sum dZ^{[2]}$$

$$dZ^{[1]} = W^{[2]T} dZ^{[2]} \odot \text{ReLU}'(Z^{[1]})$$

$$dW^{[1]} = \frac{1}{m}\, dZ^{[1]} X^{T} \qquad db^{[1]} = \frac{1}{m}\sum dZ^{[1]}$$

### Parameter update

$$\theta := \theta - \alpha \, d\theta$$

---

## 📊 Dataset

| Split       | Examples | Purpose                 |
| ----------- | -------- | ----------------------- |
| Dev         | 5,000    | Held-out validation set |
| Train       | 37,000   | Model training          |
| **Total**   | **42,000** | `train.csv` from Kaggle |

- Each image is **28 × 28 grayscale**, flattened into 784 pixel values.
- Pixels are normalised from `[0, 255]` → `[0, 1]`.
- Data is shuffled and **transposed** so each *column* is one example.

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/mnist-from-scratch.git
cd mnist-from-scratch
```

### 2. Install dependencies

```bash
pip install numpy pandas matplotlib jupyter
```

### 3. Get the data

Download `train.csv` from the [Kaggle Digit Recognizer competition](https://www.kaggle.com/competitions/digit-recognizer/data) and update the path in the notebook:

```python
data = pd.read_csv('path/to/train.csv')
```

> 💡 Running on Kaggle? The default path `/kaggle/input/competitions/digit-recognizer/train.csv` works out of the box.

### 4. Run the notebook

```bash
jupyter notebook mnist-from-scratch.ipynb
```

---

## ⚙️ Training

```python
w1, b1, w2, b2 = gradient_descent(X_train, Y_train, alpha=0.01, iterations=2500)
```

| Hyperparameter  | Value |
| --------------- | ----- |
| Learning rate α | 0.01  |
| Iterations      | 2,500 |
| Batch           | Full-batch gradient descent |
| Init            | Uniform in `[-0.5, 0.5]` |

Accuracy is printed every 10 iterations so you can watch the network learn.

---

## 📈 Results

<div align="center">

| Metric                 | Score       |
| ---------------------- | ----------- |
| 🎯 Training accuracy   | **~73.1%**  |

</div>

### Sample predictions

| Image # | Prediction | Label | Result |
| :-----: | :--------: | :---: | :----: |
| 0       | 9          | 9     | ✅     |
| 1       | 3          | 9     | ❌     |
| 2       | 3          | 3     | ✅     |
| 3       | 5          | 5     | ✅     |
| 4       | 6          | 6     | ✅     |

Visualise any prediction with:

```python
test_prediction(index, w1, b1, w2, b2)
```

---

## 🗂️ Project Structure

```
mnist-from-scratch/
├── mnist-from-scratch.ipynb   # Full implementation + training + visualisation
└── README.md                  # You are here
```

### Key functions

| Function                 | What it does                                   |
| ------------------------ | ---------------------------------------------- |
| `init_params()`          | Randomly initialises weights and biases        |
| `ReLU()` / `ReLU_deriv()` | Hidden-layer activation and its gradient      |
| `SoftMax()`              | Converts output scores to probabilities        |
| `forward_propagation()`  | Computes activations layer by layer            |
| `one_hot()`              | Encodes labels as one-hot column vectors       |
| `backward_propagation()` | Computes gradients via the chain rule          |
| `update_params()`        | Applies one gradient descent step              |
| `gradient_descent()`     | Runs the full training loop                    |
| `make_prediction()`      | Predicts digits for new inputs                 |
| `test_prediction()`      | Shows an image with its prediction and label   |

---

## 🔮 Future Improvements

- [ ] Evaluate on the held-out **dev set** (`X_dev`, `Y_dev`)
- [ ] Use `m_train` instead of the global `m` when averaging gradients
- [ ] Compute bias gradients per neuron (`np.sum(..., axis=1, keepdims=True)`)
- [ ] Make Softmax numerically stable (subtract `max(Z)` before `exp`)
- [ ] Try a higher learning rate (e.g. 0.1) for faster convergence
- [ ] Add mini-batch gradient descent
- [ ] Use He initialisation for ReLU layers
- [ ] Add more hidden neurons / layers
- [ ] Generate a Kaggle submission from `test.csv`

---

## 📚 What I Learned

Building this without a framework made the black box transparent: how matrix shapes flow through a network, why ReLU's derivative is just a boolean mask, how Softmax and cross-entropy combine into the clean `A2 − Y` gradient, and how learning rate and initialisation shape training.

---

## 🙏 Acknowledgements

- [Kaggle Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer) for the dataset
- The MNIST database by Yann LeCun, Corinna Cortes and Christopher J.C. Burges

---

<div align="center">

**⭐ If you found this helpful, consider giving it a star!**

Made with ❤️ and NumPy by **Rudhra Ganesan**

</div>
