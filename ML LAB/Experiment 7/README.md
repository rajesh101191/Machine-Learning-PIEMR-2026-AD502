# Machine Learning Laboratory (AD502)

## Experiment 07 – Artificial Neural Network (ANN) from Scratch using NumPy

![Python](https://img.shields.io/badge/Python-3.x-blue)
![NumPy](https://img.shields.io/badge/Library-NumPy-blue)
![TensorFlow](https://img.shields.io/badge/Dataset-TensorFlow-orange)
![Algorithm](https://img.shields.io/badge/Algorithm-ANN-green)
![Learning](https://img.shields.io/badge/Learning-Supervised-blue)
![Level](https://img.shields.io/badge/Level-Advanced-red)

## **Aim**

To implement the mathematical foundations of an Artificial Neural Network from scratch using NumPy for MNIST handwritten digit classification, including network architecture design, forward propagation, cross-entropy loss, backpropagation and gradient verification.

## **Learning Outcomes**

After completing this experiment, students will be able to:

- Explain the architecture and working principles of an Artificial Neural Network.
- Perform image preprocessing, flattening and normalization.
- Calculate the number of trainable weights and biases.
- Implement ReLU and Softmax activation functions.
- Implement forward propagation using matrix operations.
- Calculate categorical cross-entropy loss.
- Apply the chain rule to derive backpropagation gradients.
- Verify analytical gradients using numerical gradient checking.

**Bloom's Taxonomy Levels:** BL2 – Understand, BL3 – Apply, BL4 – Analyse, BL5 – Evaluate, BL6 – Create.

## **Prerequisites**

- Python programming
- NumPy and Matplotlib
- Matrix multiplication and linear algebra
- Probability and statistics
- Differential calculus and chain rule
- Fundamentals of supervised learning

## **Libraries Required**

| Library | Purpose |
|---|---|
| NumPy | Matrix operations, activation functions and gradient calculations |
| Matplotlib | Image, architecture and result visualization |
| TensorFlow/Keras | Loading the MNIST dataset |
| OS | Directory creation and file management |

Install the required libraries:

```bash
pip install numpy matplotlib tensorflow notebook
```

**Note:** TensorFlow/Keras is used only for loading the MNIST dataset. Neural network computations are implemented manually using NumPy.

## **Dataset**

**MNIST Handwritten Digit Dataset**

MNIST is a benchmark dataset containing grayscale images of handwritten digits from 0 to 9.

| Parameter | Description |
|---|---|
| Total Images | 70,000 |
| Training Images | 60,000 |
| Testing Images | 10,000 |
| Image Dimensions | 28 × 28 pixels |
| Input Features | 784 |
| Number of Classes | 10 |
| Original Pixel Range | 0–255 |
| Normalized Pixel Range | 0–1 |
| Target Labels | Digits 0–9 |

The dataset is automatically downloaded using:

```python
from tensorflow.keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()
```

[MNIST Dataset Documentation](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data)

## **Neural Network Architecture**

The experiment implements a fully connected feedforward neural network, also known as a Multilayer Perceptron (MLP).

| Layer | Number of Neurons | Activation Function |
|---|---:|---|
| Input Layer | 784 | None |
| Hidden Layer | 128 | ReLU |
| Output Layer | 10 | Softmax |

```mermaid
flowchart LR
    A["MNIST Image<br/>28 × 28"] --> B["Input Layer<br/>784 Features"]
    B --> C["Hidden Layer<br/>128 Neurons<br/>ReLU"]
    C --> D["Output Layer<br/>10 Neurons<br/>Softmax"]
    D --> E["Predicted Digit<br/>0–9"]
```

## **Trainable Parameters**

| Parameter | Dimensions | Count |
|---|---|---:|
| Input-to-Hidden Weights (W1) | 784 × 128 | 100,352 |
| Hidden Layer Biases (b1) | 1 × 128 | 128 |
| Hidden-to-Output Weights (W2) | 128 × 10 | 1,280 |
| Output Layer Biases (b2) | 1 × 10 | 10 |
| **Total Parameters** | | **101,770** |

## **Experiment Structure**

The experiment is divided into three progressive implementation stages.

| Stage | Notebook | Objective |
|---|---|---|
| Step 1 | [Data and Architecture](./01_data_and_architecture.ipynb) | Dataset preprocessing and network design |
| Step 2 | [Forward Pass](./02_forward_pass.ipynb) | Weight initialization and probability prediction |
| Step 3 | [Loss and Backpropagation](./03_loss_and_backprop.ipynb) | Loss calculation, gradient computation and verification |

## **Step 1 – Data Preparation and Architecture**

**Notebook:** `01_data_and_architecture.ipynb`

Topics covered:

- Loading the MNIST dataset.
- Visualizing handwritten digit images.
- Flattening 28 × 28 images into 784 features.
- Normalizing pixel intensities.
- Validating input dimensions and data types.
- Designing the 784 → 128 → 10 architecture.
- Calculating trainable weights and biases.
- Visualizing the neural network architecture.

**Expected Outcome:** A preprocessed dataset and mathematically defined neural network architecture containing 101,770 trainable parameters.

## **Step 2 – Forward Propagation**

**Notebook:** `02_forward_pass.ipynb`

Topics covered:

- Weight and bias initialization.
- He initialization for the hidden layer.
- ReLU activation function.
- Numerically stable Softmax activation.
- Weighted sum calculation.
- Vectorized forward propagation.
- Single-image prediction.
- Batch prediction using 1,000 test images.
- Output probability visualization.

### Mathematical Operations

Hidden layer:

$$Z_1 = XW_1+b_1$$

$$A_1 = \text{ReLU}(Z_1)$$

Output layer:

$$Z_2 = A_1W_2+b_2$$

$$A_2 = \text{Softmax}(Z_2)$$

ReLU activation:

$$\text{ReLU}(z)=\max(0,z)$$

Softmax activation:

$$P_i=\frac{e^{z_i}}{\sum_{j=1}^{10}e^{z_j}}$$

**Expected Outcome:** A functioning forward propagation mechanism that generates class-wise probabilities for handwritten digits.

**Note:** The network is randomly initialized and has not been trained. High classification accuracy is not expected at this stage.

## **Step 3 – Loss and Backpropagation**

**Notebook:** `03_loss_and_backprop.ipynb`

Topics covered:

- Cross-entropy loss calculation.
- Loss evaluation using a batch of 32 training images.
- Chain rule of differentiation.
- Backpropagation through hidden and output layers.
- Analytical gradient calculation.
- Numerical gradient approximation.
- Gradient checking.

### Cross-Entropy Loss

$$L=-\frac{1}{m}\sum_{i=1}^{m}\log(p_{i,y_i})$$

Where:

- $m$ = Number of samples.
- $y_i$ = Actual class label.
- $p_{i,y_i}$ = Predicted probability of the correct class.

For uniform predictions across ten classes, the reference loss is:

$$L=\ln(10)\approx2.3026$$

### Backpropagation Equations

For a batch of size $m$, with one-hot encoded target matrix $Y$:

$$dZ_2=\frac{A_2-Y}{m}$$

$$dW_2=A_1^TdZ_2$$

$$db_2=\sum_{\text{batch}}dZ_2$$

$$dZ_1=(dZ_2W_2^T)\odot\text{ReLU}'(Z_1)$$

$$dW_1=X^TdZ_1$$

$$db_1=\sum_{\text{batch}}dZ_1$$

### Gradient Checking

Numerical gradients are calculated using the central difference approximation:

$$g_{\text{numerical}}=\frac{L(\theta+\epsilon)-L(\theta-\epsilon)}{2\epsilon}$$

Relative error:

$$E=\frac{|g_{\text{numerical}}-g_{\text{analytical}}|}{|g_{\text{numerical}}|+|g_{\text{analytical}}|+10^{-10}}$$

**Expected Outcome:** Calculation and numerical verification of the gradients required for subsequent neural network training.

## **Experiment Workflow**

```mermaid
flowchart TD
    A[MNIST Dataset] --> B[Image Flattening and Normalization]
    B --> C[Neural Network Architecture]
    C --> D[Weight and Bias Initialization]
    D --> E[Hidden Layer - ReLU]
    E --> F[Output Layer - Softmax]
    F --> G[Predicted Probabilities]
    G --> H[Cross-Entropy Loss]
    H --> I[Backpropagation]
    I --> J[Analytical Gradients]
    J --> K[Gradient Checking]
    K --> L[Verified Gradients]
    L -. Future Extension .-> M[Gradient Descent and Training]
```

## **Model Configuration**

| Parameter | Configuration |
|---|---|
| Network Type | Multilayer Perceptron |
| Architecture | 784 → 128 → 10 |
| Learning Type | Supervised Learning |
| Classification Type | Multiclass Classification |
| Hidden Layer Activation | ReLU |
| Output Layer Activation | Softmax |
| Loss Function | Categorical Cross-Entropy |
| Hidden Layer Initialization | He Initialization |
| Bias Initialization | Zero |
| Random Seed | 42 in the initialization notebooks |
| Forward Pass Batch Size | 1,000 |
| Loss Calculation Batch Size | 32 |
| Gradient Verification | Central Difference Method |
| Total Trainable Parameters | 101,770 |
| Implementation | NumPy |

## **Repository Structure**

```text
Experiment_07/
├── README.md
├── 01_data_and_architecture.ipynb
├── 02_forward_pass.ipynb
├── 03_loss_and_backprop.ipynb
└── assets/
    ├── sample_digits.png
    ├── network_architecture.png
    └── parameter_counts.png
```

The `assets` directory is used to store generated visualizations.

## **Practical Implementation**

Students can execute the notebooks using:

- [Jupyter Notebook](https://jupyter.org/)
- [Google Colab](https://colab.research.google.com/)

Follow the recommended sequence:

- Complete data preparation and architecture design.
- Implement and understand forward propagation.
- Ensure the required parameters and preprocessed data are available before executing the loss and backpropagation notebook.
- Analyse the generated outputs and verify the mathematical calculations.

## **Expected Outputs**

- MNIST handwritten digit visualization.
- Normalized input data and validated array dimensions.
- Neural network architecture diagram.
- Trainable parameter distribution.
- Weight and bias matrix dimensions.
- ReLU and Softmax activation outputs.
- Single-image classification probabilities.
- Batch-wise predictions before training.
- Cross-entropy loss.
- Weight and bias gradient dimensions.
- Analytical versus numerical gradient comparison.
- Gradient checking relative error.

## **Practice Exercises**

- Modify the hidden layer to contain 64 and 256 neurons.
- Calculate the trainable parameters for each architecture.
- Compare ReLU, Sigmoid and Tanh activation functions.
- Analyse the effect of weight initialization on output probabilities.
- Verify that Softmax probabilities sum to one.
- Calculate cross-entropy loss manually for a sample prediction.
- Derive the backpropagation equations for both layers.
- Investigate the effect of epsilon on gradient checking.
- Extend the implementation using gradient descent and a complete training loop.
- Compare the NumPy implementation with a TensorFlow/Keras ANN model after training.

## **Expected Outcome**

Students will develop a mathematical and computational understanding of Artificial Neural Networks by implementing forward propagation, loss calculation, backpropagation and gradient verification without relying on predefined deep learning models.

## **Real-World Applications**

- Handwritten digit recognition
- Optical character recognition (OCR)
- Image classification
- Pattern recognition
- Industrial fault detection
- Intelligent healthcare systems
- Computer vision
- Deep learning and intelligent automation

## **References**

- [MNIST Dataset](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data)
- [NumPy Official Documentation](https://numpy.org/doc/stable/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Neural Networks and Deep Learning – Michael Nielsen](http://neuralnetworksanddeeplearning.com/)
- [Deep Learning – Ian Goodfellow, Yoshua Bengio and Aaron Courville](https://www.deeplearningbook.org/)

## **Acknowledgement**

The MNIST handwritten digit dataset developed by **Yann LeCun, Corinna Cortes and Christopher J. C. Burges** is acknowledged for providing a benchmark dataset for neural network research and education.

The official documentation and open-source resources provided by the NumPy, Matplotlib and TensorFlow communities are also acknowledged.

The experiment documentation, mathematical explanations, learning outcomes, visualizations and supplementary practice exercises have been structured to support academic instruction and Outcome-Based Education (OBE).

All credit for third-party datasets and educational resources belongs to their respective creators and copyright holders.

---

## **Course Information**

| Particular | Details |
|---|---|
| Course | Machine Learning |
| Course Code | AD502 |
| Academic Session | 2026–27 |
| Department | Artificial Intelligence and Data Science |
| Faculty | Dr. Rajesh Kumar |
| Institute | PIEMR, Indore |

---

**Learn • Implement • Analyse • Innovate**


