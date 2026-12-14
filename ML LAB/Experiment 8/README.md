# Machine Learning Laboratory (AD502)

## Experiment 08 – Logistic Regression

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-learn](https://img.shields.io/badge/Library-Scikit--learn-orange)
![Algorithm](https://img.shields.io/badge/Algorithm-Logistic%20Regression-green)
![Learning](https://img.shields.io/badge/Learning-Supervised-blue)
![Dataset](https://img.shields.io/badge/Dataset-UCI-purple)
![Level](https://img.shields.io/badge/Level-Intermediate-yellow)

## **Aim**

To implement Logistic Regression using the UCI Student Performance dataset to estimate the probability of a student passing Mathematics and evaluate the influence of study time, previous failures and school absences on classification performance.

## **Learning Outcomes**

After completing this experiment, students will be able to:

- Explain the mathematical foundations of Logistic Regression.
- Differentiate between probability, odds and log-odds.
- Understand the sigmoid activation function and binary cross-entropy loss.
- Implement single-feature and multiple-feature Logistic Regression models.
- Calculate classification probabilities manually using learned model parameters.
- Evaluate classification performance using accuracy, balanced accuracy, confusion matrix and ROC-AUC.
- Analyse the influence of additional input features on model performance.
- Understand target leakage and the importance of baseline model comparison.

**Bloom's Taxonomy Levels:** BL2 – Understand, BL3 – Apply, BL4 – Analyse, BL5 – Evaluate.

## **Prerequisites**

- Basic Python programming
- NumPy and Pandas
- Probability and statistics
- Linear equations and logarithmic functions
- Fundamentals of supervised learning
- Binary classification

## **Libraries Required**

| Library | Purpose |
|---|---|
| NumPy | Mathematical and numerical calculations |
| Pandas | Data manipulation and tabular representation |
| Matplotlib | Data and performance visualization |
| Scikit-learn | Classification, model training and evaluation |

Install the required libraries:

```bash
pip install numpy pandas matplotlib scikit-learn notebook
```

## **Dataset**

**UCI Student Performance Dataset (`student-mat.csv`)**

The dataset contains academic, demographic and school-related information about students.

- **Dataset Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student-performance)
- **Download Dataset:** [Student Performance Dataset – ZIP](https://archive.ics.uci.edu/static/public/320/student+performance.zip)

Extract `student-mat.csv` and place it in the same directory as the Jupyter Notebook.

| Attribute | Description |
|---|---|
| `studytime` | Weekly study-time category |
| `failures` | Number of previous class failures |
| `absences` | Number of school absences |
| `G3` | Final Mathematics grade on a scale of 0–20 |
| `passed` | Derived binary target variable |

The dataset uses a semicolon as the column separator.

```python
import pandas as pd

df = pd.read_csv("student-mat.csv", sep=";")

df["passed"] = (df["G3"] >= 10).astype(int)
```

## **Target Variable**

| Final Grade | Target | Classification |
|---|---:|---|
| G3 ≥ 10 | 1 | Pass |
| G3 < 10 | 0 | Fail |

**Important:** The final grade `G3` is used only to generate the target variable. It is excluded from the input features to prevent target leakage.

## **Mathematical Foundation**

**Linear Score and Log-Odds**

$$z=\mathbf{w}^{T}\mathbf{x}+b$$

$$z=\ln\left(\frac{p}{1-p}\right)$$

**Odds**

$$\text{Odds}=\frac{p}{1-p}=e^z$$

**Sigmoid Function**

$$p=\sigma(z)=\frac{1}{1+e^{-z}}$$

Where:

- $p$ = Estimated probability of passing.
- $1-p$ = Estimated probability of failing.
- $\mathbf{w}$ = Learned feature coefficients.
- $b$ = Intercept.
- $\mathbf{x}$ = Input features.

**Binary Cross-Entropy Loss**

$$L=-\frac{1}{m}\sum_{i=1}^{m}\left[y_i\ln(p_i)+(1-y_i)\ln(1-p_i)\right]$$

The Logistic Regression model minimizes the training loss with L2 regularization on the feature weights.

## **Models Implemented**

| Model | Input Features | Purpose |
|---|---|---|
| Majority-Class Baseline | No predictive features | Reference performance |
| Single-Feature Logistic Regression | Study time | Analyse the influence of study time |
| Multiple-Feature Logistic Regression | Study time, failures and absences | Evaluate the influence of additional academic factors |

All three models are evaluated using the same test dataset to ensure a consistent comparison.

## **Topics Covered**

| Topic | Functions and Concepts |
|---|---|
| Dataset Loading | `read_csv()` |
| Target Creation | Binary classification labels |
| Data Exploration | `shape`, `head()`, `value_counts()` |
| Feature Selection | Single and multiple input features |
| Dataset Splitting | `train_test_split()` |
| Baseline Model | `DummyClassifier()` |
| Model Training | `LogisticRegression()`, `fit()` |
| Model Parameters | `coef_`, `intercept_` |
| Probability Prediction | `predict_proba()` |
| Classification | `predict()` |
| Mathematical Verification | Manual sigmoid and odds calculation |
| Performance Evaluation | `accuracy_score()`, `balanced_accuracy_score()` |
| Confusion Matrix | `confusion_matrix()`, `ConfusionMatrixDisplay` |
| ROC Analysis | `RocCurveDisplay` |
| Visualization | Bar plots, scatter plots and ROC curves |

## **Experiment Workflow**

```mermaid
flowchart TD
    A[UCI Student Performance Dataset] --> B[Data Exploration]
    B --> C[Binary Target Creation]
    C --> D[Feature Selection]
    D --> E[Stratified Training and Testing Split]
    E --> F[Majority-Class Baseline]
    E --> G[Single-Feature Logistic Regression]
    E --> H[Multiple-Feature Logistic Regression]
    G --> I[Manual Probability Verification]
    F --> J[Performance Comparison]
    G --> J
    H --> J
    J --> K[Confusion Matrix and ROC Analysis]
    I --> L[Result Interpretation]
    K --> L
```

## **Model Configuration**

| Parameter | Configuration |
|---|---|
| Algorithm | Logistic Regression |
| Learning Type | Supervised Learning |
| Classification Type | Binary Classification |
| Training Dataset | 75% |
| Testing Dataset | 25% |
| Sampling Strategy | Stratified |
| Random State | 42 |
| Maximum Iterations | 1,000 |
| Regularization | L2 |
| Solver | LBFGS – default |
| Decision Threshold | 0.50 |
| Positive Class | Pass |
| Negative Class | Fail |

## **Performance Evaluation**

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall classification correctness |
| Balanced Accuracy | Measures average recall across both classes |
| Confusion Matrix | Identifies correct and incorrect classifications |
| ROC Curve | Compares true positive and false positive rates across thresholds |
| ROC-AUC | Measures the ability to distinguish between passing and failing students |

Balanced accuracy is particularly useful when the number of passing and failing students is unequal.

## **Manual Probability Calculation**

The notebook calculates the probability of passing for a student belonging to study-time category 3.

| Study-Time Category | Weekly Study Duration |
|---|---|
| 1 | Less than 2 hours |
| 2 | 2–5 hours |
| 3 | 5–10 hours |
| 4 | More than 10 hours |

The learned model parameters are used to calculate the probability manually.

```python
w = study_only.coef_[0, 0]
b = study_only.intercept_[0]

z = w * 3 + b

odds = np.exp(z)

p_pass = odds / (1 + odds)
p_fail = 1 - p_pass
```

The manually calculated probability is compared with the output of Scikit-learn's `predict_proba()` function.

## **Practical Implementation**

[Open Experiment 08 – Jupyter Notebook](./Experiment%208%20%20Logistic%20Regression.ipynb)

Students can execute the notebook using:

- [Jupyter Notebook](https://jupyter.org/)
- [Google Colab](https://colab.research.google.com/)

Execute all cells sequentially, compare the model performances and complete the observation and conclusion tables provided in the notebook.

## **Expected Outputs**

- Dataset information and class distribution.
- Comparison of baseline and Logistic Regression models.
- Accuracy and balanced accuracy comparison table.
- Learned model coefficients and intercept.
- Manual calculation of odds and classification probabilities.
- Verification using `predict_proba()`.
- Observed versus predicted pass probability plot.
- Confusion matrix in DataFrame format.
- Confusion matrix visualization.
- Comparative ROC curves and AUC scores.

## **Practice Exercises**

- Calculate the probability of passing for all four study-time categories.
- Verify the sigmoid output for different values of the linear score.
- Interpret the learned Logistic Regression coefficients.
- Compare the single-feature and multiple-feature models.
- Calculate precision, recall and F1-score.
- Investigate the effect of different classification thresholds.
- Implement 5-fold stratified cross-validation.
- Analyse the influence of previous failures and absences on predicted probabilities.
- Compare Logistic Regression with KNN, Decision Tree and Naive Bayes classifiers.

## **Viva Questions**

- What is the difference between Linear Regression and Logistic Regression?
- Why is the sigmoid function used in Logistic Regression?
- What is the difference between probability, odds and log-odds?
- What is the sigmoid output when the linear score is zero?
- Why is binary cross-entropy used as the loss function?
- What is target leakage, and how is it prevented in this experiment?
- Why is balanced accuracy useful for imbalanced datasets?
- What is the purpose of a majority-class baseline?
- What does ROC-AUC represent?
- How does changing the classification threshold affect predictions?

## **Expected Outcome**

Students will develop practical and mathematical skills in implementing Logistic Regression, interpreting classification probabilities, comparing predictive models and evaluating their performance using appropriate classification metrics.

## **Real-World Applications**

- Educational performance analytics
- Student academic support systems
- Credit risk assessment
- Customer churn prediction
- Fraud detection
- Healthcare predictive analytics
- Industrial fault classification

**Note:** This experiment is intended for educational purposes. Model predictions should not be used independently to make consequential decisions about students.

## **References**

- [Scikit-learn – Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Scikit-learn – Linear Models](https://scikit-learn.org/stable/modules/linear_model.html)
- [Scikit-learn – Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Scikit-learn – DummyClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html)
- [UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student-performance)
- [NumPy Documentation](https://numpy.org/doc/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)

## **Acknowledgement**

The **UCI Machine Learning Repository** and **Paulo Cortez** are acknowledged for providing the Student Performance dataset used in this laboratory experiment.

**Dataset Citation:**

Cortez, P. (2008). *Student Performance*. UCI Machine Learning Repository.

**DOI:** [10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T)

The official documentation and open-source educational resources provided by the Scikit-learn, NumPy, Pandas and Matplotlib communities are also acknowledged.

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

