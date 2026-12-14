# Machine Learning Laboratory (AD502)

## Experiment 09 – Principal Component Analysis (PCA)

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-learn](https://img.shields.io/badge/Library-Scikit--learn-orange)
![Algorithm](https://img.shields.io/badge/Algorithm-PCA-green)
![Learning](https://img.shields.io/badge/Learning-Unsupervised-blue)
![Dataset](https://img.shields.io/badge/Dataset-Iris-purple)
![Level](https://img.shields.io/badge/Level-Intermediate-yellow)

## **Aim**

To implement Principal Component Analysis (PCA) on the Iris dataset using Python and reduce its dimensionality from four features to two principal components while retaining maximum variance.

## **Learning Outcomes**

After completing this experiment, students will be able to:

- Explain the mathematical foundations of PCA.
- Apply feature standardization and calculate the covariance matrix.
- Interpret eigenvalues, eigenvectors and principal components.
- Implement dimensionality reduction using Scikit-learn.
- Analyse individual and cumulative explained variance.
- Interpret feature contributions using principal component coefficients and biplots.
- Evaluate information loss using reconstruction error.
- Determine the appropriate number of principal components.

**Bloom's Taxonomy Levels:** BL2 – Understand, BL3 – Apply, BL4 – Analyse, BL5 – Evaluate.

## **Prerequisites**

- Basic Python programming
- NumPy and Pandas
- Matrix operations and linear algebra
- Eigenvalues and eigenvectors
- Covariance and correlation
- Fundamentals of statistics

## **Libraries Required**

| Library | Purpose |
|---|---|
| NumPy | Numerical and matrix operations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Graphical visualization |
| Seaborn | Correlation heatmap visualization |
| Scikit-learn | Standardization and dimensionality reduction |

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook
```

## **Dataset**

**Iris Flower Dataset (`iris_dataset.csv`)**

The Iris dataset is a benchmark dataset containing measurements of three species of Iris flowers.

| Parameter | Description |
|---|---|
| Total Samples | 150 |
| Input Features | 4 |
| Number of Classes | 3 |
| Samples per Class | 50 |
| Dataset Type | Multivariate numerical dataset |

### Dataset Attributes

| Feature | Description |
|---|---|
| `sepal_length` | Sepal length in centimetres |
| `sepal_width` | Sepal width in centimetres |
| `petal_length` | Petal length in centimetres |
| `petal_width` | Petal width in centimetres |
| `species` | Iris flower species |

### Flower Species

- Iris Setosa
- Iris Versicolor
- Iris Virginica

**Dataset Source:** [UCI Machine Learning Repository – Iris Dataset](https://archive.ics.uci.edu/dataset/53/iris)

Place `iris_dataset.csv` in the same directory as the Jupyter Notebook.

```python
df = pd.read_csv("iris_dataset.csv")
```

Alternatively, generate a compatible CSV file using Scikit-learn:

```python
from sklearn.datasets import load_iris
import pandas as pd

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=[
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width"
    ]
)

df["species"] = iris.target_names[iris.target]

df.to_csv("iris_dataset.csv", index=False)
```

## **Mathematical Foundation**

### Feature Standardization

Each feature is standardized using:

$$z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j}$$

Where:

- $x_{ij}$ = Original feature value.
- $\mu_j$ = Mean of the feature.
- $\sigma_j$ = Standard deviation of the feature.
- $z_{ij}$ = Standardized feature value.

Standardization prevents features with larger numerical variation from unnecessarily dominating PCA.

### Covariance Matrix

$$C=\frac{1}{n-1}X_s^TX_s$$

Where $X_s$ represents the standardized data matrix.

For four input features, the covariance matrix has dimensions:

$$C\in\mathbb{R}^{4\times4}$$

### Eigenvalues and Eigenvectors

$$Cv_i=\lambda_i v_i$$

Where:

- $\lambda_i$ = Eigenvalue representing variance along a principal component.
- $v_i$ = Corresponding eigenvector representing the principal component direction.

Principal components are arranged in descending order of their eigenvalues.

### Dimensionality Reduction

$$Z=X_sV_k^T$$

Where:

- $X_s$ = Standardized input data matrix.
- $V_k$ = Matrix containing the selected eigenvectors as rows, corresponding to `pca.components_`.
- $Z$ = Reduced-dimensional dataset.

For this experiment:

$$X_s\in\mathbb{R}^{150\times4}$$

$$V_k\in\mathbb{R}^{2\times4}$$

$$Z\in\mathbb{R}^{150\times2}$$

### Explained Variance Ratio

$$EVR_i=\frac{\lambda_i}{\sum_{j=1}^{d}\lambda_j}\times100$$

The explained variance ratio indicates the percentage of total variance retained by each principal component.

### Percentage Dimensionality Reduction

$$\text{Reduction}=\frac{d-k}{d}\times100$$

$$=\frac{4-2}{4}\times100=50\%$$

The original dataset is reduced by **50% in dimensionality**.

## **Topics Covered**

| Topic | Functions and Concepts |
|---|---|
| Dataset Loading | `pd.read_csv()` |
| Feature Separation | `drop()`, class labels |
| Standardization | `StandardScaler()` |
| Covariance Matrix | `np.cov()` |
| PCA Implementation | `PCA(n_components=2)` |
| Dimensionality Reduction | `fit_transform()` |
| Eigenvalues | `explained_variance_` |
| Eigenvectors | `components_` |
| Explained Variance | `explained_variance_ratio_` |
| Correlation Analysis | `corr()`, `sns.heatmap()` |
| Scree Plot | Eigenvalue distribution |
| Cumulative Variance | `np.cumsum()` |
| Feature Contribution | Principal component coefficients |
| PCA Biplot | Transformed samples and feature loading vectors |
| Reconstruction | `inverse_transform()` |
| Reconstruction Error | Mean squared error |
| Dataset Export | `to_csv()` |
| Figure Export | `savefig()` |

## **Experiment Workflow**

```mermaid
flowchart TD
    A[Iris Dataset] --> B[Feature and Label Separation]
    B --> C[Feature Standardization]
    C --> D[Covariance Matrix]
    D --> E[Eigenvalues and Eigenvectors]
    E --> F[Principal Component Selection]
    F --> G[Dimensionality Reduction]
    G --> H[Explained Variance Analysis]
    H --> I[Visualization and Interpretation]
    I --> J[Reconstruction Error Analysis]
    J --> K[Export Reduced Dataset]
```

## **Model Configuration**

| Parameter | Configuration |
|---|---|
| Algorithm | Principal Component Analysis |
| Learning Type | Unsupervised Learning |
| Original Dimensions | 4 |
| Reduced Dimensions | 2 |
| Dimensionality Reduction | 50% |
| Feature Standardization | StandardScaler |
| Principal Components | PC1 and PC2 |
| Reference Variance Threshold | 95% |
| Reconstruction Analysis | 1–4 principal components |
| Figure Export Resolution | 300 DPI |

**Note:** PCA does not use the species labels during dimensionality reduction. The labels are used only for visualization and interpretation.

## **Visualization and Analysis**

| Visualization | Purpose |
|---|---|
| Original Dataset Scatter Plot | Visualizes sepal length and sepal width before PCA |
| PCA Scatter Plot | Visualizes samples in the reduced two-dimensional space |
| Explained Variance Bar Chart | Shows variance retained by PC1 and PC2 |
| Correlation Heatmap | Identifies relationships between original features |
| Scree Plot | Displays eigenvalues in descending order |
| Cumulative Explained Variance Plot | Helps determine the required number of principal components |
| Principal Component Coefficient Plot | Identifies the direction and magnitude of feature coefficients |
| PCA Biplot | Displays transformed observations and feature loading directions |
| Reconstruction Error Plot | Measures information loss as components are discarded |

## **Reconstruction Error Analysis**

The original standardized dataset can be approximately reconstructed using the retained principal components.

$$\hat{X}_s=ZV_k+\mu_{\text{PCA}}$$

The reconstruction error is calculated using Mean Squared Error:

$$MSE=\frac{1}{nd}\sum_{i=1}^{n}\sum_{j=1}^{d}(x_{ij}-\hat{x}_{ij})^2$$

Here, the original and reconstructed values are in the standardized feature space.

The notebook evaluates reconstruction error for one, two, three and four principal components.

Increasing the number of retained components generally reduces reconstruction error but also reduces the benefit of dimensionality reduction.

## **Practical Implementation**

[Open Experiment 09 – Jupyter Notebook](./Experiment%209%20PCA.ipynb)

Students can execute the notebook using:

- [Jupyter Notebook](https://jupyter.org/)
- [Google Colab](https://colab.research.google.com/)

Execute all cells sequentially, observe the generated visualizations and interpret the mathematical results.

## **Expected Outputs**

- Original and standardized dataset.
- Covariance matrix of dimensions 4 × 4.
- Eigenvalues and eigenvectors.
- Individual and cumulative explained variance.
- Reduced dataset of dimensions 150 × 2, excluding species labels.
- Original and reduced dataset scatter plots.
- Correlation heatmap.
- Scree plot.
- Principal component coefficient plot.
- PCA biplot.
- Reconstruction error plot.
- Exported reduced dataset.

## **Generated Files**

| Filename | Description |
|---|---|
| `iris_pca_reduced.csv` | Reduced dataset containing PC1, PC2 and species |
| `correlation_heatmap.png` | Feature correlation matrix |
| `scree_plot.png` | Eigenvalue distribution |
| `cumulative_variance.png` | Cumulative explained variance |
| `pca_coefficients.png` | Principal component coefficients |
| `pca_biplot.png` | Transformed samples and feature loading vectors |
| `reconstruction_error.png` | Reconstruction error analysis |

## **Repository Structure**

```text
Experiment_09/
├── README.md
├── Experiment 9 PCA.ipynb
├── iris_dataset.csv
├── iris_pca_reduced.csv
├── correlation_heatmap.png
├── scree_plot.png
├── cumulative_variance.png
├── pca_coefficients.png
├── pca_biplot.png
└── reconstruction_error.png
```

## **Practice Exercises**

- Implement PCA without using StandardScaler and compare the results.
- Calculate the covariance matrix manually for a small dataset.
- Verify the orthogonality of principal component directions.
- Calculate the percentage of variance retained by PC1 and PC2.
- Determine the minimum number of components required to retain 95% variance.
- Compare reconstruction errors for different numbers of principal components.
- Identify the features having the largest absolute coefficients in PC1 and PC2.
- Implement PCA manually using `np.linalg.eigh()`.
- Compare classification performance before and after applying PCA.

## **Viva Questions**

- Why is PCA considered an unsupervised learning technique?
- Why is standardization important before applying PCA?
- What is the physical significance of eigenvalues and eigenvectors?
- What is the angle between two distinct principal component directions?
- What is the difference between covariance and correlation?
- How does a scree plot help in selecting principal components?
- What is the difference between feature selection and feature extraction?
- Does PCA always improve classification accuracy?
- What information does a PCA biplot provide?
- What happens to reconstruction error when more components are retained?

## **Expected Outcome**

Students will develop practical and mathematical skills in dimensionality reduction, feature extraction, variance analysis, eigenvector interpretation and reconstruction error evaluation using Principal Component Analysis.

## **Real-World Applications**

- High-dimensional data analysis
- Machine learning feature extraction
- Image compression
- Facial recognition
- Industrial IoT sensor data analysis
- Biomedical signal processing
- Financial risk analysis
- Power system data analysis
- Fault detection and condition monitoring

## **References**

- [Scikit-learn – Principal Component Analysis](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
- [Scikit-learn – Dimensionality Reduction](https://scikit-learn.org/stable/modules/decomposition.html)
- [Scikit-learn – StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [UCI Iris Dataset](https://archive.ics.uci.edu/dataset/53/iris)
- [NumPy Documentation](https://numpy.org/doc/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Seaborn Documentation](https://seaborn.pydata.org/)

## **Acknowledgement**

The **UCI Machine Learning Repository** and **R. A. Fisher** are acknowledged for the Iris dataset and its foundational contribution to statistical pattern recognition and machine learning education.

**Dataset Citation:**

Fisher, R. A. (1936). *Iris*. UCI Machine Learning Repository.

**DOI:** [10.24432/C56C76](https://doi.org/10.24432/C56C76)

The official documentation and open-source educational resources provided by the Scikit-learn, NumPy, Pandas, Matplotlib and Seaborn communities are also acknowledged.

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

