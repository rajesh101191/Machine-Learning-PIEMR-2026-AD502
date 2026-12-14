# Machine Learning Laboratory (AD502)

## Experiment 13 – Random Forest and Ensemble Learning Using Bagging and Boosting

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-learn](https://img.shields.io/badge/Library-Scikit--learn-orange)
![XGBoost](https://img.shields.io/badge/Library-XGBoost-red)
![Algorithm](https://img.shields.io/badge/Algorithm-Ensemble%20Learning-green)
![Learning](https://img.shields.io/badge/Learning-Supervised-blue)
![Dataset](https://img.shields.io/badge/Dataset-UCI-purple)
![Level](https://img.shields.io/badge/Level-Advanced-red)

## **Aim**

To implement and compare Decision Tree, Bagging, Random Forest, AdaBoost, Gradient Boosting and XGBoost classifiers using the real-world Bank Marketing dataset and evaluate their classification performance, generalization ability and predictive capabilities.

## **Learning Outcomes**

After completing this experiment, students will be able to:

- Explain the fundamental principles of ensemble learning.
- Differentiate between bagging and boosting techniques.
- Apply categorical data preprocessing and one-hot encoding.
- Implement Random Forest and other ensemble classifiers.
- Explain bootstrap sampling, random feature selection and weak learners.
- Evaluate classification performance using multiple evaluation metrics.
- Analyse Random Forest feature importance and out-of-bag scores.
- Investigate the effect of the number of decision trees on model performance.
- Compare different ensemble algorithms and predict customer subscription outcomes.

**Bloom's Taxonomy Levels:** BL2 – Understand, BL3 – Apply, BL4 – Analyse, BL5 – Evaluate.

## **Prerequisites**

- Python programming
- NumPy and Pandas
- Probability and statistics
- Decision Tree classification
- Fundamentals of supervised learning
- Classification performance metrics
- Bias-variance trade-off

## **Libraries Required**

| Library | Purpose |
|---|---|
| NumPy | Numerical operations |
| Pandas | Data manipulation and result analysis |
| Matplotlib | Performance visualization |
| Seaborn | Statistical plots and confusion matrices |
| Scikit-learn | Preprocessing, classification and evaluation |
| XGBoost | Extreme Gradient Boosting |
| Time | Prediction time measurement |
| OS | Directory and file management |

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn "scikit-learn>=1.2" xgboost notebook
```

The `time` and `os` modules are included in Python and do not require separate installation.

## **Dataset**

**UCI Bank Marketing Dataset (`bank-full.csv`)**

The dataset contains information collected from actual direct marketing campaigns conducted by a Portuguese banking institution.

The objective is to predict whether a customer will subscribe to a bank term deposit.

- **Dataset Source:** [UCI Machine Learning Repository – Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- **Download Dataset:** [Bank Marketing Dataset – ZIP](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip)

Extract the downloaded archive and locate `bank-full.csv`.

| Parameter | Description |
|---|---|
| Total Records | 45,211 |
| Original Input Features | 16 |
| Selected Input Features | 15 before encoding |
| Target Variable | `y` |
| Classification Type | Binary Classification |
| Positive Class | Customer subscribes |
| Negative Class | Customer does not subscribe |
| Dataset Characteristics | Mixed numerical and categorical features, class imbalance |

### Dataset Attributes

| Attribute | Description |
|---|---|
| `age` | Customer age |
| `job` | Occupation |
| `marital` | Marital status |
| `education` | Education level |
| `default` | Credit default status |
| `balance` | Average yearly account balance |
| `housing` | Housing loan status |
| `loan` | Personal loan status |
| `contact` | Contact communication type |
| `day` | Last contact day of the month |
| `month` | Last contact month |
| `duration` | Last contact duration |
| `campaign` | Number of contacts during the current campaign |
| `pdays` | Days since previous campaign contact |
| `previous` | Number of previous campaign contacts |
| `poutcome` | Previous marketing campaign outcome |
| `y` | Term deposit subscription status |

Place `bank-full.csv` in the same directory as the Jupyter Notebook.

```python
import pandas as pd

df = pd.read_csv("bank-full.csv", sep=";")
```

## **Data Preprocessing**

### Target Variable Encoding

| Original Label | Encoded Label |
|---|---:|
| Yes | 1 |
| No | 0 |

```python
df["y"] = df["y"].map({"yes": 1, "no": 0})
```

### Prevention of Data Leakage

The `duration` feature is excluded because the final call duration is not available before the call takes place.

```python
X = df.drop(columns=["y", "duration"])

y = df["y"]
```

Including this feature could artificially improve performance when the intended application is prediction before contacting customers.

### Categorical Feature Encoding

One-hot encoding converts categorical features into numerical binary columns without introducing artificial rankings.

```python
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_columns
        )
    ],
    remainder="passthrough"
)
```

The preprocessing transformation is fitted only on the training dataset to prevent information leakage from the test dataset.

## **Understanding Ensemble Learning**

Ensemble learning combines multiple predictive models to improve prediction accuracy, robustness and generalization compared with individual models.

The two major ensemble learning approaches are:

- **Bagging:** Trains multiple learners independently using sampled training datasets.
- **Boosting:** Trains learners sequentially, with subsequent learners attempting to correct the limitations of previous learners.

```mermaid
flowchart TD
    A[Ensemble Learning] --> B[Bagging]
    A --> C[Boosting]
    B --> D[Bagging Classifier]
    B --> E[Random Forest]
    C --> F[AdaBoost]
    C --> G[Gradient Boosting]
    C --> H[XGBoost]
```

## **Bagging vs Boosting**

| Parameter | Bagging | Boosting |
|---|---|---|
| Full Form | Bootstrap Aggregating | Boosting |
| Training Approach | Independent learners | Sequential learners |
| Data Handling | Bootstrap sampling | Algorithm-dependent weighting or gradient fitting |
| Primary Objective | Reduce variance | Improve predictive fit, often reducing bias |
| Learner Dependency | Generally independent | Dependent on previous learners |
| Prediction Combination | Voting or probability averaging | Weighted or additive prediction |
| Parallel Training | Generally possible | Limited across boosting stages |
| Examples | Bagging, Random Forest | AdaBoost, Gradient Boosting, XGBoost |

## **Algorithms Implemented**

| Algorithm | Learning Approach | Purpose |
|---|---|---|
| Decision Tree | Individual learner | Baseline model |
| Bagging Classifier | Bootstrap aggregating | Reduce model variance |
| Random Forest | Bagging with random feature selection | Improve generalization |
| AdaBoost | Adaptive boosting | Focus on difficult observations |
| Gradient Boosting | Gradient-based sequential learning | Minimize prediction loss |
| XGBoost | Regularized gradient boosting | Improve predictive performance and control complexity |

## **Decision Tree Classifier**

Decision Tree is implemented as the baseline model for determining whether ensemble learning provides improved classification performance.

```python
dt_model = DecisionTreeClassifier(
    random_state=42
)
```

The model recursively divides the feature space into decision regions.

### Gini Impurity

$$Gini=1-\sum_{i=1}^{C}p_i^2$$

Where:

- $C$ = Number of classes.
- $p_i$ = Proportion of observations belonging to class $i$.

Lower Gini impurity indicates a purer node.

## **Bagging Classifier**

Bagging generates multiple bootstrap samples and trains a separate decision tree on each sample.

```python
bagging_model = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=100,
    max_samples=0.8,
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)
```

### Probability Aggregation

When the individual classifiers support probability prediction, Scikit-learn averages their predicted class probabilities.

$$P(y=c|x)=\frac{1}{B}\sum_{b=1}^{B}P_b(y=c|x)$$

Where $B$ represents the number of individual learners.

The predicted class is selected using the highest average probability.

## **Random Forest Classifier**

Random Forest extends bagging by introducing random feature selection at each decision tree split.

```python
rf_model = RandomForestClassifier(
    n_estimators=100,
    criterion="gini",
    max_features="sqrt",
    bootstrap=True,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)
```

### Random Forest Architecture

```mermaid
flowchart TD
    A[Training Dataset] --> B[Bootstrap Sample A]
    A --> C[Bootstrap Sample B]
    A --> D[Bootstrap Sample N]
    B --> E[Decision Tree A]
    C --> F[Decision Tree B]
    D --> G[Decision Tree N]
    E --> H[Probability Aggregation]
    F --> H
    G --> H
    H --> I[Final Classification]
```

Each decision tree considers a randomly selected subset of features at each split.

For `max_features="sqrt"`:

$$m_{\text{try}}\approx\sqrt{p}$$

Where $p$ represents the total number of encoded input features.

### Out-of-Bag Score

Observations not selected in the bootstrap sample of a particular tree are called out-of-bag observations.

These observations provide an internal estimate of model performance.

```python
print("Out-of-Bag Score:", rf_model.oob_score_)
```

## **AdaBoost Classifier**

Adaptive Boosting trains weak learners sequentially and increases the importance of incorrectly classified observations.

```python
ada_model = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),
    n_estimators=100,
    learning_rate=0.5,
    random_state=42
)
```

For classical binary AdaBoost, the final prediction can be represented as:

$$H(x)=\operatorname{sign}\left(\sum_{t=1}^{T}\alpha_t h_t(x)\right)$$

Where:

- $T$ = Number of weak learners.
- $h_t(x)$ = Prediction of the individual weak learner.
- $\alpha_t$ = Importance assigned to the weak learner.

The experiment uses decision stumps, which are decision trees with a maximum depth of one.

## **Gradient Boosting Classifier**

Gradient Boosting trains new learners sequentially to approximate the negative gradient of the loss function.

```python
gb_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
```

The additive model is updated as:

$$F_t(x)=F_{t-1}(x)+\eta h_t(x)$$

Where:

- $F_{t-1}(x)$ = Existing model.
- $h_t(x)$ = New learner.
- $\eta$ = Learning rate.

The learning rate controls the contribution of each additional learner.

## **XGBoost Classifier**

Extreme Gradient Boosting is an optimized gradient boosting algorithm that incorporates regularization to control model complexity.

```python
xgb_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)
```

### Objective Function

$$\mathcal{L}=\sum_{i=1}^{N}l(y_i,\hat{y}_i)+\sum_{t=1}^{T}\Omega(f_t)$$

A commonly used tree regularization term is:

$$\Omega(f)=\gamma L+\frac{1}{2}\lambda\sum_{j=1}^{L}w_j^2$$

Where:

- $l$ = Prediction loss.
- $\Omega$ = Regularization term.
- $L$ = Number of leaf nodes.
- $w_j$ = Leaf weight.
- $\gamma$ and $\lambda$ = Regularization parameters.

## **Model Configuration**

| Parameter | Configuration |
|---|---|
| Learning Type | Supervised Learning |
| Classification Type | Binary Classification |
| Training Dataset | 80% |
| Testing Dataset | 20% |
| Sampling Strategy | Stratified |
| Random State | 42 |
| Categorical Encoding | OneHotEncoder |
| Ensemble Estimators | 100 per ensemble model |
| Bagging Sample Fraction | 0.8 |
| Random Forest Feature Selection | Square root of encoded features |
| Random Forest Criterion | Gini |
| AdaBoost Learning Rate | 0.5 |
| Gradient Boosting Learning Rate | 0.1 |
| XGBoost Learning Rate | 0.1 |
| XGBoost Maximum Depth | 4 |
| Figure Export Resolution | 300 DPI |
| Model Ranking Metric | F1-score |

## **Topics Covered**

| Topic | Functions and Concepts |
|---|---|
| Dataset Loading | `pd.read_csv()` |
| Exploratory Data Analysis | `head()`, `info()`, `describe()` |
| Class Distribution | `value_counts()`, `sns.countplot()` |
| Data Leakage Prevention | Feature exclusion |
| Categorical Encoding | `OneHotEncoder()` |
| Feature Transformation | `ColumnTransformer()` |
| Dataset Splitting | `train_test_split()` |
| Baseline Classification | `DecisionTreeClassifier()` |
| Bagging | `BaggingClassifier()` |
| Random Forest | `RandomForestClassifier()` |
| Adaptive Boosting | `AdaBoostClassifier()` |
| Gradient Boosting | `GradientBoostingClassifier()` |
| Extreme Gradient Boosting | `XGBClassifier()` |
| Probability Prediction | `predict_proba()` |
| Internal Model Evaluation | `oob_score_` |
| Feature Importance | `feature_importances_` |
| Incremental Tree Addition | `warm_start=True` |
| Performance Evaluation | Accuracy, Precision, Recall, F1-score, ROC-AUC and AP |
| Computational Performance | `time.perf_counter()` |
| Result Export | `to_csv()`, `savefig()` |

## **Experiment Workflow**

```mermaid
flowchart TD
    A[Bank Marketing Dataset] --> B[Exploratory Data Analysis]
    B --> C[Target Encoding]
    C --> D[Remove Duration Feature]
    D --> E[Stratified Train-Test Split]
    E --> F[Fit Encoder on Training Data]
    F --> G[Transform Training and Testing Data]
    G --> H[Decision Tree Baseline]
    G --> I[Bagging and Random Forest]
    G --> J[AdaBoost, Gradient Boosting and XGBoost]
    H --> K[Model Performance Evaluation]
    I --> K
    J --> K
    K --> L[Confusion Matrix and ROC Analysis]
    K --> M[Precision-Recall Analysis]
    I --> N[Random Forest Feature Importance]
    I --> O[Effect of Number of Trees]
    L --> P[Comparative Model Analysis]
    M --> P
    N --> P
    O --> P
    P --> Q[New Customer Prediction]
    Q --> R[Export Results]
```

## **Performance Evaluation**

The notebook evaluates all six classifiers using the same test dataset.

| Metric | Purpose | Preferred Value |
|---|---|---|
| Accuracy | Overall classification correctness | Higher |
| Precision | Correct positive predictions | Higher |
| Recall | Detection of actual positive observations | Higher |
| F1-score | Harmonic mean of precision and recall | Higher |
| ROC-AUC | Class discrimination capability | Higher |
| Average Precision | Summarizes precision-recall performance | Higher |
| Prediction Time | Computational prediction cost | Lower |
| Out-of-Bag Score | Internal Random Forest performance estimate | Higher |

### Confusion Matrix

| Actual / Predicted | No Subscription | Subscription |
|---|---|---|
| No Subscription | True Negative (TN) | False Positive (FP) |
| Subscription | False Negative (FN) | True Positive (TP) |

### Accuracy

$$Accuracy=\frac{TP+TN}{TP+TN+FP+FN}$$

### Precision

$$Precision=\frac{TP}{TP+FP}$$

### Recall

$$Recall=\frac{TP}{TP+FN}$$

### F1-Score

$$F_1=2\times\frac{Precision\times Recall}{Precision+Recall}$$

### False Positive Rate

$$FPR=\frac{FP}{FP+TN}$$

### True Positive Rate

$$TPR=\frac{TP}{TP+FN}$$

### Average Precision

$$AP=\sum_n(R_n-R_{n-1})P_n$$

Where $P_n$ and $R_n$ represent precision and recall at successive operating points.

**Important:** Accuracy alone is insufficient for evaluating the Bank Marketing dataset because the target classes are imbalanced. F1-score, recall and Average Precision provide additional insights into minority-class prediction performance.

## **Model Performance Comparison**

The notebook generates a comparative performance table containing the following information:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | AP |
|---|---|---|---|---|---|---|
| Decision Tree | — | — | — | — | — | — |
| Bagging | — | — | — | — | — | — |
| Random Forest | — | — | — | — | — | — |
| AdaBoost | — | — | — | — | — | — |
| Gradient Boosting | — | — | — | — | — | — |
| XGBoost | — | — | — | — | — | — |

Students should execute the notebook and record the actual results.

The generated performance table is sorted in descending order of F1-score.

```python
results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)
```

The most suitable model should be selected according to the application requirements rather than accuracy alone.

## **Random Forest Feature Importance**

Random Forest provides impurity-based feature importance scores that indicate the relative contribution of encoded input features to tree splitting decisions.

```python
feature_names = preprocessor.get_feature_names_out()

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
})
```

The notebook identifies and visualizes the ten highest-ranked encoded features.

**Note:** Feature importance indicates predictive relevance within the model. It does not establish a causal relationship between a feature and customer subscription.

## **Effect of Number of Trees**

The experiment investigates Random Forest performance using different numbers of decision trees.

```python
tree_counts = [1, 5, 10, 20, 50, 100, 150, 200]
```

The following configuration allows additional trees to be added to the existing Random Forest:

```python
forest = RandomForestClassifier(
    warm_start=True,
    random_state=42,
    n_jobs=-1
)
```

Students compare training and testing accuracy to understand:

- Model generalization.
- Bias-variance trade-off.
- Potential overfitting.
- Performance saturation.
- Effect of ensemble size.

Increasing the number of trees does not necessarily guarantee a significant improvement in predictive performance.

## **New Customer Prediction**

The trained classifiers predict whether a new customer will subscribe to a term deposit.

Example customer characteristics:

| Attribute | Value |
|---|---|
| Age | 35 |
| Occupation | Management |
| Marital Status | Married |
| Education | Tertiary |
| Account Balance | 5,000 |
| Housing Loan | Yes |
| Personal Loan | No |
| Contact Type | Cellular |
| Contact Month | May |
| Campaign Contacts | 2 |
| Previous Contacts | 0 |

The new customer data is transformed using the previously fitted preprocessor.

```python
new_customer_encoded = preprocessor.transform(
    new_customer
)
```

Each classifier generates:

- Predicted subscription status.
- Estimated subscription probability.

```python
prediction = model.predict(
    new_customer_encoded
)[0]

probability = model.predict_proba(
    new_customer_encoded
)[0, 1]
```

## **Visualization and Analysis**

| Visualization | Purpose |
|---|---|
| Class Distribution Plot | Identifies class imbalance |
| Model Performance Comparison | Compares six classification algorithms |
| Confusion Matrix Dashboard | Analyses classification errors |
| ROC Curve Comparison | Evaluates class discrimination |
| Precision-Recall Curve Comparison | Evaluates positive-class prediction |
| Random Forest Feature Importance | Identifies influential encoded features |
| Number of Trees vs Accuracy | Analyses ensemble size and generalization |

## **Practical Implementation**

[Open Experiment 13 – Jupyter Notebook](./Experiment%2013_%20Random_Forest_%26_Ensemble_Learning%20.ipynb)

Students can execute the notebook using:

- [Jupyter Notebook](https://jupyter.org/)
- [Google Colab](https://colab.research.google.com/)

Execute all cells sequentially and compare the generated results.

## **Expected Outputs**

- Dataset information and statistical analysis.
- Target class distribution.
- Encoded training and testing datasets.
- Six trained classification models.
- Random Forest out-of-bag score.
- Comparative performance table.
- Prediction time comparison.
- Six confusion matrices.
- Comparative ROC curves.
- Comparative Precision-Recall curves.
- Top ten Random Forest features.
- Training and testing accuracy versus number of trees.
- New customer subscription predictions.
- Estimated subscription probabilities.

## **Generated Files**

All generated results are automatically saved in the `Results` directory.

| Filename | Description |
|---|---|
| `Class_Distribution.png` | Target class distribution |
| `Model_Performance.csv` | Comparative evaluation metrics |
| `Model_Comparison.png` | Model performance comparison |
| `Confusion_Matrices.png` | Confusion matrices of six classifiers |
| `ROC_Comparison.png` | Comparative ROC curves |
| `PR_Comparison.png` | Comparative Precision-Recall curves |
| `RF_Feature_Importance.png` | Top ten Random Forest features |
| `Feature_Importance.csv` | Complete encoded feature importance scores |
| `Number_of_Trees.png` | Effect of ensemble size |

## **Repository Structure**

```text
Experiment_13/
├── README.md
├── Experiment 13_ Random_Forest_&_Ensemble_Learning .ipynb
├── bank-full.csv
└── Results/
    ├── Class_Distribution.png
    ├── Model_Performance.csv
    ├── Model_Comparison.png
    ├── Confusion_Matrices.png
    ├── ROC_Comparison.png
    ├── PR_Comparison.png
    ├── RF_Feature_Importance.png
    ├── Feature_Importance.csv
    └── Number_of_Trees.png
```

## **Practice Exercises**

- Compare Decision Tree and Random Forest performance.
- Investigate the effect of different bootstrap sample sizes.
- Compare Random Forest with and without random feature selection.
- Analyse the effect of learning rate on boosting algorithms.
- Compare model performance with different numbers of estimators.
- Implement stratified five-fold cross-validation.
- Investigate the effect of class weighting on minority-class recall.
- Compare impurity-based and permutation feature importance.
- Apply hyperparameter tuning using GridSearchCV or RandomizedSearchCV.
- Investigate the effect of different classification thresholds.
- Predict subscription outcomes for five new customers.
- Compare model training time and prediction time.

## **Viva Questions**

- What is ensemble learning?
- What is the difference between bagging and boosting?
- What is bootstrap sampling?
- How does Random Forest differ from Bagging?
- Why does Random Forest randomly select features?
- What is the significance of the out-of-bag score?
- What is a weak learner?
- How does AdaBoost handle incorrectly classified observations?
- What is the significance of learning rate?
- How does Gradient Boosting differ from XGBoost?
- What is the role of regularization in XGBoost?
- Why is accuracy insufficient for an imbalanced dataset?
- What is the difference between ROC-AUC and Average Precision?
- Does increasing the number of trees always improve accuracy?
- Why is the duration feature excluded?
- What is the significance of feature importance?
- Can ensemble learning be applied to regression problems?

## **Expected Outcome**

Students will develop practical and mathematical skills in ensemble learning, bagging, boosting, Random Forest classification, data preprocessing, comparative model evaluation, feature importance analysis and real-world predictive modelling.

## **Real-World Applications**

- Banking and financial analytics
- Customer subscription prediction
- Credit risk assessment
- Fraud detection
- Customer churn prediction
- Industrial fault classification
- Renewable energy forecasting
- Power system fault detection
- Healthcare predictive analytics
- Predictive maintenance
- IoT-based intelligent monitoring

## **References**

- [Scikit-learn – Ensemble Learning](https://scikit-learn.org/stable/modules/ensemble.html)
- [Scikit-learn – Bagging Classifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.BaggingClassifier.html)
- [Scikit-learn – Random Forest Classifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [Scikit-learn – AdaBoost Classifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html)
- [Scikit-learn – Gradient Boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html)
- [XGBoost Official Documentation](https://xgboost.readthedocs.io/)
- [Scikit-learn – Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [UCI Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)

### Foundational Research

- Breiman, L. (1996). *Bagging Predictors*. Machine Learning.
- Breiman, L. (2001). *Random Forests*. Machine Learning.
- Freund, Y., and Schapire, R. E. (1997). *A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting*.
- Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine*.
- Chen, T., and Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*.

## **Acknowledgement**

The **UCI Machine Learning Repository** and **Sérgio Moro, Paulo Cortez and Paulo Rita** are acknowledged for providing the Bank Marketing dataset used in this laboratory experiment.

**Dataset Citation:**

Moro, S., Cortez, P., and Rita, P. (2014). *Bank Marketing*. UCI Machine Learning Repository.

**DOI:** [10.24432/C5K306](https://doi.org/10.24432/C5K306)

The foundational contributions of **Leo Breiman, Yoav Freund, Robert Schapire, Jerome H. Friedman, Tianqi Chen and Carlos Guestrin** to ensemble learning algorithms are also acknowledged.

The official documentation and open-source educational resources provided by the Scikit-learn, XGBoost, NumPy, Pandas, Matplotlib and Seaborn communities are acknowledged for supporting the practical implementation.

The experiment documentation, mathematical explanations, learning outcomes, visualizations and supplementary practice exercises have been structured to support academic instruction and Outcome-Based Education (OBE).

All credit for third-party datasets, algorithms and educational resources belongs to their respective creators and copyright holders.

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

