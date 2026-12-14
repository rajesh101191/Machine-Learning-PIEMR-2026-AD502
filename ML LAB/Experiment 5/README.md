# Machine Learning Laboratory (AD502)

## Experiment 05 – Probabilistic Classification using Bayesian Learning

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-learn](https://img.shields.io/badge/Library-Scikit--learn-orange)
![Algorithm](https://img.shields.io/badge/Algorithm-Naive%20Bayes-green)
![Learning](https://img.shields.io/badge/Learning-Supervised-blue)
![Level](https://img.shields.io/badge/Level-Intermediate-yellow)

## **Aim**

To implement probabilistic classification using the Gaussian Naive Bayes algorithm on the Diabetes Dataset and predict whether a patient is diabetic or non-diabetic.

## **Learning Outcomes**

After completing this experiment, students will be able to:

- Explain Bayes' theorem and probabilistic classification.
- Understand the working principles of the Naive Bayes algorithm.
- Perform exploratory data analysis and feature correlation analysis.
- Implement Gaussian Naive Bayes using Scikit-learn.
- Evaluate model performance using classification metrics.
- Interpret posterior probabilities and classification results.
- Analyse the advantages and limitations of Bayesian classification.

**Bloom's Taxonomy Levels:** BL2 – Understand, BL3 – Apply, BL4 – Analyse, BL5 – Evaluate.

## **Prerequisites**

- Basic Python programming
- NumPy and Pandas
- Probability and statistics
- Conditional probability and Bayes' theorem
- Gaussian distribution
- Fundamentals of supervised learning

## **Libraries Required**

| Library | Purpose |
|---|---|
| NumPy | Numerical computation |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data and result visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Classification and performance evaluation |

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook
```

## **Dataset**

**Diabetes Dataset (`diabetes.csv`)**

The dataset contains medical and demographic attributes used for binary classification of diabetes outcomes.

| Feature | Description |
|---|---|
| `Pregnancies` | Number of pregnancies |
| `Glucose` | Blood glucose level |
| `BloodPressure` | Blood pressure |
| `SkinThickness` | Skin fold thickness |
| `Insulin` | Insulin level |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Diabetes inheritance score |
| `Age` | Age of the patient |
| `Outcome` | 0 = Non-diabetic, 1 = Diabetic |

Place the dataset in the same directory as the Jupyter Notebook.

```python
df = pd.read_csv("diabetes.csv")
```

## **Topics Covered**

| Topic | Functions and Concepts |
|---|---|
| Bayesian Learning | Bayes' theorem and conditional probability |
| Probabilistic Classification | Prior, likelihood and posterior probability |
| Data Exploration | `head()`, `shape`, `columns`, `info()` |
| Data Visualization | `histplot()`, `countplot()` |
| Correlation Analysis | `corr()`, `heatmap()` |
| Feature Selection | Input features and target variable |
| Dataset Splitting | `train_test_split()` |
| Model Training | `GaussianNB()`, `fit()` |
| Classification | `predict()` |
| Model Evaluation | `accuracy_score()`, `confusion_matrix()` |
| Classification Metrics | `classification_report()` |
| Probability Prediction | `predict_proba()` |
| Result Visualization | Actual versus predicted outcomes |

## **Experiment Workflow**

```mermaid
flowchart TD
    A[Diabetes Dataset] --> B[Data Exploration]
    B --> C[Statistical Visualization]
    C --> D[Feature Correlation Analysis]
    D --> E[Feature and Target Separation]
    E --> F[Training and Testing Split]
    F --> G[Gaussian Naive Bayes Classifier]
    G --> H[Model Training]
    H --> I[Classification and Probability Prediction]
    I --> J[Performance Evaluation]
    J --> K[Result Visualization]
```

## **Model Configuration**

| Parameter | Configuration |
|---|---|
| Algorithm | Gaussian Naive Bayes |
| Learning Type | Supervised Learning |
| Classification Type | Binary Classification |
| Distribution Assumption | Gaussian |
| Input Features | 8 |
| Target Variable | Outcome |
| Training Dataset | 80% |
| Testing Dataset | 20% |
| Random State | 42 |
| Evaluation Metrics | Accuracy, precision, recall and F1-score |

## **Why Gaussian Naive Bayes?**

Gaussian Naive Bayes is used because the dataset contains numerical features. The algorithm estimates class-conditional probabilities by assuming that each feature follows a Gaussian distribution within each class.

It also assumes that the features are conditionally independent given the class label.

## **Performance Evaluation**

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall prediction correctness |
| Precision | Measures correctness of positive predictions |
| Recall | Measures identification of actual diabetic samples |
| F1-Score | Measures the balance between precision and recall |
| Confusion Matrix | Displays correct and incorrect classifications |
| Support | Represents the number of actual samples in each class |

## **Practical Implementation**

[Open Experiment 05 – Jupyter Notebook](./Probalistic%20Classification%20by%20Bayesian%20Learning.ipynb)

Students can execute the notebook using:

- [Jupyter Notebook](https://jupyter.org/)
- [Google Colab](https://colab.research.google.com/)

Execute all cells sequentially and interpret the generated outputs.

## **Expected Outputs**

- Dataset information and feature details
- Glucose distribution histogram
- BMI distribution histogram
- Age distribution histogram
- Diabetes outcome distribution
- Feature correlation heatmap
- Classification accuracy
- Confusion matrix heatmap
- Classification report
- Class-wise prediction probabilities
- Actual versus predicted diabetes outcomes

## **Probability Prediction**

Unlike classifiers that only provide class labels, Gaussian Naive Bayes also estimates class-wise probabilities using:

```python
probabilities = model.predict_proba(X_test)
print(probabilities[:5])
```

Example output:

```text
[0.85, 0.15]
```

| Class | Estimated Probability |
|---|---|
| Non-diabetic | 85% |
| Diabetic | 15% |

These values represent model-estimated probabilities and should not be interpreted as clinically validated risk estimates.

## **Practice Exercises**

- Explain the role of prior, likelihood and posterior probability.
- Analyse the correlation between glucose, BMI and diabetes outcomes.
- Identify missing values and medically implausible zero values.
- Compare model performance before and after data preprocessing.
- Evaluate model performance using 5-fold cross-validation.
- Generate and interpret the ROC curve and AUC score.
- Compare Gaussian Naive Bayes with KNN and Decision Tree classifiers.
- Analyse the effect of correlated features on Naive Bayes classification.

## **Expected Outcome**

Students will develop practical skills in probability-based machine learning, Bayesian classification, model evaluation and interpretation of classification probabilities.

## **Real-World Applications**

- Healthcare predictive analytics
- Disease risk classification research
- Email spam detection
- Sentiment analysis
- Document classification
- Fraud detection
- Intelligent decision-support systems

**Note:** This experiment is intended for educational purposes and is not a clinically validated diagnostic system.

## **References**

- [Scikit-learn – Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html)
- [Scikit-learn – GaussianNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html)
- [Scikit-learn – Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/stable/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Seaborn Documentation](https://seaborn.pydata.org/)

## **Acknowledgement**

The official documentation and open-source educational resources provided by the Scikit-learn, NumPy, Pandas, Matplotlib and Seaborn communities are acknowledged for supporting this laboratory experiment.

The experiment documentation, learning outcomes, visualizations and supplementary practice exercises have been structured to support academic instruction and Outcome-Based Education (OBE).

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
