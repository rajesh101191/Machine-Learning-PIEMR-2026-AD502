# Machine Learning Laboratory (AD502)

## Experiment 06 – K-Nearest Neighbor (KNN) Classification

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-learn](https://img.shields.io/badge/Library-Scikit--learn-orange)
![Algorithm](https://img.shields.io/badge/Algorithm-KNN-green)
![Learning](https://img.shields.io/badge/Learning-Supervised-blue)
![Level](https://img.shields.io/badge/Level-Intermediate-yellow)

## **Aim**

To implement the K-Nearest Neighbor (KNN) classification algorithm using the Social Network Ads dataset and predict customer purchasing behaviour based on age and estimated salary.

## **Learning Outcomes**

After completing this experiment, students will be able to:

- Explain the working principles of the KNN algorithm.
- Perform data exploration, feature selection and preprocessing.
- Apply feature scaling using StandardScaler.
- Implement KNN classification using Scikit-learn.
- Evaluate model performance using classification metrics.
- Analyse classification decision boundaries.
- Predict customer purchasing behaviour using new input data.

**Bloom's Taxonomy Levels:** BL2 – Understand, BL3 – Apply, BL4 – Analyse, BL5 – Evaluate.

## **Prerequisites**

- Basic Python programming
- NumPy and Pandas
- Fundamentals of supervised learning
- Distance metrics and Euclidean distance
- Basic understanding of classification algorithms

## **Libraries Required**

| Library | Purpose |
|---|---|
| NumPy | Numerical computation |
| Pandas | Data manipulation and preprocessing |
| Matplotlib | Data and decision boundary visualization |
| Seaborn | Confusion matrix visualization |
| Scikit-learn | Classification, preprocessing and evaluation |

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook
```

## **Dataset**

**Social Network Ads Dataset (`Social_Network_Ads.csv`)**

The dataset contains customer demographic and purchasing information used to predict whether a customer will purchase a product.

| Attribute | Description |
|---|---|
| `Age` | Age of the customer |
| `EstimatedSalary` | Estimated salary of the customer |
| `Purchased` | Target variable: 0 = Not Purchased, 1 = Purchased |

Place the dataset in the same directory as the Jupyter Notebook.

Update the dataset loading path as follows:

```python
df = pd.read_csv("Social_Network_Ads.csv")
```

## **Topics Covered**

| Topic | Functions and Concepts |
|---|---|
| Data Exploration | `head()`, `shape`, `info()` |
| Missing Value Analysis | `isnull().sum()` |
| Feature Selection | Input features and target variable |
| Dataset Splitting | `train_test_split()` |
| Feature Scaling | `StandardScaler()` |
| Model Training | `KNeighborsClassifier()`, `fit()` |
| Cross-Validation | `cross_val_score()` |
| Prediction | `predict()` |
| Performance Evaluation | `accuracy_score()`, `confusion_matrix()` |
| Classification Metrics | Precision, recall and F1-score |
| Data Visualization | Scatter plots, bar charts and heatmaps |
| Decision Boundary | `meshgrid()`, `contourf()` |
| Probability Estimation | `predict_proba()` |
| Output Export | `to_csv()` |

## **Experiment Workflow**

```mermaid
flowchart TD
    A[Social Network Ads Dataset] --> B[Data Exploration]
    B --> C[Feature Selection]
    C --> D[Training, Validation and Testing Split]
    D --> E[Feature Scaling]
    E --> F[KNN Classifier]
    F --> G[Cross-Validation and Model Training]
    G --> H[Prediction]
    H --> I[Performance Evaluation]
    I --> J[Decision Boundary Visualization]
    J --> K[New Customer Prediction]
    K --> L[Purchase Probability]
```

## **Model Configuration**

| Parameter | Configuration |
|---|---|
| Algorithm | K-Nearest Neighbor |
| Learning Type | Supervised Learning |
| Classification Type | Binary Classification |
| Number of Neighbors (K) | 5 |
| Distance Metric | Euclidean distance (default configuration) |
| Training Dataset | 60% |
| Validation Dataset | 20% |
| Testing Dataset | 20% |
| Feature Scaling | StandardScaler |
| Random State | 42 |
| Cross-Validation | 5-fold |
| Evaluation Metrics | Accuracy, precision, recall and F1-score |

## **Performance Evaluation**

The following metrics are used to evaluate the classification model.

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall prediction correctness |
| Precision | Measures correctness of positive predictions |
| Recall | Measures identification of actual positive samples |
| F1-Score | Measures the balance between precision and recall |
| Confusion Matrix | Displays correct and incorrect classifications |
| Support | Represents the number of actual samples in each class |

## **Practical Implementation**

[Open Experiment 06 – Jupyter Notebook](./K%20Nearset%20Neighbor.ipynb)

Students can execute the notebook using:

- [Jupyter Notebook](https://jupyter.org/)
- [Google Colab](https://colab.research.google.com/)

Execute the cells sequentially and analyse the generated outputs.

## **Expected Outputs**

- Dataset information and missing value analysis
- Model classification accuracy
- Confusion matrix
- Classification report
- Actual versus predicted customer decisions
- Customer purchase distribution bar chart
- Age versus estimated salary scatter plot
- Confusion matrix heatmap
- Training dataset decision boundary
- Testing dataset decision boundary
- Customer purchase prediction
- Class-wise prediction probabilities
- Exported prediction results (`knn_output.csv`)

## **Real-Time Customer Prediction**

The notebook allows students to enter new customer information:

- Customer age
- Estimated salary

The trained KNN model predicts whether the customer is likely to purchase the product and displays the estimated probability of each class.

## **Practice Exercises**

- Implement KNN using K = 3, 5, 7 and 9.
- Plot model accuracy against different values of K.
- Compare model performance with and without feature scaling.
- Compare Euclidean and Manhattan distance metrics.
- Evaluate model performance using the validation dataset.
- Calculate and display the mean cross-validation accuracy.
- Identify the optimal value of K.
- Predict purchasing behaviour for five new customers.
- Analyse the effect of K on underfitting and overfitting.

## **Expected Outcome**

Students will develop practical skills in implementing, evaluating and interpreting distance-based classification algorithms for real-world prediction problems.

## **Real-World Applications**

- Customer purchase prediction
- Recommendation systems
- Medical diagnosis
- Pattern recognition
- Fraud detection
- Customer behaviour analysis
- IoT-based intelligent decision-making

## **References**

- [Scikit-learn – Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)
- [Scikit-learn – KNeighborsClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)
- [Scikit-learn – StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [Scikit-learn – Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Seaborn Documentation](https://seaborn.pydata.org/)

## **Acknowledgement**

The official documentation and open-source educational resources provided by the Scikit-learn, NumPy, Pandas, Matplotlib and Seaborn communities are acknowledged for supporting this laboratory experiment.

The experiment documentation, learning outcomes, visualizations and supplementary practice exercises have been structured to support academic instruction and Outcome-Based Education (OBE).

Credit for third-party datasets and educational resources belongs to their respective creators and copyright holders.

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

