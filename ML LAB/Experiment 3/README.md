# Machine Learning Laboratory (AD502)

## Experiment 03 – Decision Tree Classification

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-learn](https://img.shields.io/badge/Library-Scikit--learn-orange)
![Algorithm](https://img.shields.io/badge/Algorithm-Decision%20Tree-green)
![Learning](https://img.shields.io/badge/Learning-Supervised-blue)
![Level](https://img.shields.io/badge/Level-Intermediate-yellow)

## **Aim**

To implement a Decision Tree Classification algorithm for loan default prediction and optimize its performance using hyperparameter tuning and cross-validation.

## **Learning Outcomes**

After completing this experiment, students will be able to:

- Explain the working principles of Decision Tree Classification.
- Perform exploratory data analysis and categorical data encoding.
- Implement a Decision Tree classifier using Scikit-learn.
- Evaluate model performance using training and testing accuracy.
- Interpret decision trees and feature importance.
- Optimize model complexity using GridSearchCV.

**Bloom's Taxonomy Levels:** BL2 – Understand, BL3 – Apply, BL4 – Analyse, BL5 – Evaluate.

## **Prerequisites**

- Basic Python programming
- NumPy and Pandas
- Fundamentals of supervised learning
- Entropy, information gain and Gini impurity
- Basic understanding of classification algorithms

## **Libraries Required**

| Library | Purpose |
|---|---|
| Pandas | Data manipulation and preprocessing |
| Matplotlib | Data and model visualization |
| Seaborn | Exploratory data analysis |
| Scikit-learn | Classification and hyperparameter tuning |

Install the required libraries:

```bash
pip install pandas matplotlib seaborn scikit-learn notebook
```

## **Dataset**

**Loan Default Prediction Dataset (`loan.csv`)**

The dataset contains financial information used to predict whether a borrower is likely to default on a loan.

| Attribute | Description |
|---|---|
| Income | Income of the borrower |
| Loan Amount | Amount borrowed |
| Default | Loan default status – target variable |
| Other attributes | Additional predictor variables available in the dataset |

Place the `loan.csv` dataset in the same directory as the Jupyter Notebook before executing the experiment.

## **Topics Covered**

| Topic | Functions and Concepts |
|---|---|
| Data Exploration | `head()`, `info()`, `describe()` |
| Data Visualization | Box plots and scatter plots |
| Feature Selection | Input features and target variable |
| Categorical Encoding | `pd.get_dummies()` |
| Dataset Splitting | `train_test_split()` |
| Model Training | `DecisionTreeClassifier()`, `fit()` |
| Model Evaluation | `score()`, training and testing accuracy |
| Tree Visualization | `plot_tree()` |
| Feature Importance | `feature_importances_` |
| Hyperparameter Tuning | `GridSearchCV()` |
| Cross-Validation | 5-fold cross-validation |
| Model Selection | `best_estimator_`, `best_params_` |

## **Experiment Workflow**

```mermaid
flowchart TD
    A[Loan Dataset] --> B[Exploratory Data Analysis]
    B --> C[Data Preprocessing and Encoding]
    C --> D[Feature and Target Separation]
    D --> E[Training and Testing Split]
    E --> F[Decision Tree Classifier]
    F --> G[Model Evaluation]
    G --> H[Tree and Feature Importance Visualization]
    H --> I[Hyperparameter Tuning using GridSearchCV]
    I --> J[Optimized Decision Tree]
```

## **Model Configuration**

| Parameter | Configuration |
|---|---|
| Algorithm | Decision Tree Classifier |
| Learning Type | Supervised Learning |
| Classification Type | Binary Classification |
| Training Dataset | 80% |
| Testing Dataset | 20% |
| Sampling Strategy | Stratified |
| Splitting Criterion | Gini Impurity |
| Random State | 1234 |
| Evaluation Metric | Accuracy |
| Cross-Validation | 5-fold |

## **Hyperparameter Tuning**

The following hyperparameters are optimized using GridSearchCV.

| Hyperparameter | Search Values |
|---|---|
| `max_depth` | 2, 3, 4, 5, 6 |
| `min_samples_split` | 2, 5, 10 |
| `min_samples_leaf` | 1, 2, 5 |

A total of **45 hyperparameter combinations** are evaluated using 5-fold cross-validation, resulting in 225 cross-validation fits.

## **Practical Implementation**

[Open Experiment 03 – Jupyter Notebook](./Decision%20Tree%20Classification.ipynb)

Students can execute the notebook using:

- [Jupyter Notebook](https://jupyter.org/)
- [Google Colab](https://colab.research.google.com/)

Execute all cells sequentially, observe the generated outputs and interpret the model performance.

## **Expected Outputs**

- Exploratory data analysis plots
- Training and testing accuracy
- Decision Tree visualization
- Feature importance bar chart
- Best hyperparameter combination
- Optimized Decision Tree visualization

## **Practice Exercises**

- Compare Gini impurity and entropy splitting criteria.
- Analyse the effect of maximum tree depth on model accuracy.
- Identify the most important feature for loan default prediction.
- Compare the original and optimized model's testing accuracy.
- Generate a confusion matrix and classification report.
- Calculate precision, recall and F1-score.
- Analyse the effect of hyperparameter tuning on overfitting.

## **Expected Outcome**

Students will develop practical skills in implementing, interpreting, evaluating and optimizing Decision Tree Classification models for real-world prediction problems.

## **Real-World Applications**

- Loan default prediction
- Credit risk assessment
- Medical diagnosis
- Fraud detection
- Customer churn prediction
- Industrial fault classification

## **References**

- [Scikit-learn – Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
- [Scikit-learn – DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
- [Scikit-learn – GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Seaborn Documentation](https://seaborn.pydata.org/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)

## **Acknowledgement**

This laboratory experiment is based on the educational resources provided by **LinkedIn Learning** through the following course:

- **Course:** Machine Learning with Python: Decision Trees
- **Module:** Making Decisions with Python
- **Learning Platform:** [LinkedIn Learning](https://www.linkedin.com/learning/)

The original learning materials and programming examples have been used as references for academic instruction and laboratory practice in the Machine Learning (AD502) course at PIEMR, Indore.

The experiment documentation, learning outcomes, Bloom's Taxonomy alignment and supplementary practice exercises have been structured to support academic instruction and Outcome-Based Education (OBE).

All credit for the original course content, source code, datasets and illustrations belongs to their respective creators and copyright holders.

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

