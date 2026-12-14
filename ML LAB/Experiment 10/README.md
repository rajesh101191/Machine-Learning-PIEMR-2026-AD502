# Machine Learning Laboratory (AD502)

## Experiment 10 – Fuzzy C-Means (FCM) Clustering

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-fuzzy](https://img.shields.io/badge/Library-Scikit--fuzzy-orange)
![Scikit-learn](https://img.shields.io/badge/Library-Scikit--learn-orange)
![Algorithm](https://img.shields.io/badge/Algorithm-Fuzzy%20C--Means-green)
![Learning](https://img.shields.io/badge/Learning-Unsupervised-blue)
![Dataset](https://img.shields.io/badge/Dataset-UCI-purple)
![Level](https://img.shields.io/badge/Level-Advanced-red)

## **Aim**

To implement the Fuzzy C-Means (FCM) clustering algorithm using the real-world Wholesale Customers dataset, identify customer purchasing patterns, calculate fuzzy membership values, visualize clusters and evaluate clustering performance.

## **Learning Outcomes**

After completing this experiment, students will be able to:

- Explain the working principles of fuzzy clustering.
- Differentiate between hard clustering and soft clustering.
- Apply logarithmic transformation and feature standardization.
- Implement Fuzzy C-Means using Scikit-fuzzy.
- Calculate and interpret fuzzy membership values and cluster centroids.
- Evaluate clustering performance using fuzzy and conventional validation metrics.
- Determine the optimal number of clusters.
- Analyse the influence of the fuzziness parameter.
- Predict cluster memberships for new customer data.

**Bloom's Taxonomy Levels:** BL2 – Understand, BL3 – Apply, BL4 – Analyse, BL5 – Evaluate.

## **Prerequisites**

- Python programming
- NumPy and Pandas
- Fundamentals of fuzzy logic
- Euclidean distance
- Probability and statistics
- Fundamentals of unsupervised learning
- Basic understanding of K-Means clustering

## **Libraries Required**

| Library | Purpose |
|---|---|
| NumPy | Numerical and matrix operations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Cluster and performance visualization |
| Seaborn | Correlation and membership heatmaps |
| Scikit-fuzzy | Fuzzy C-Means implementation |
| Scikit-learn | Feature standardization and cluster evaluation |

Install the required libraries:

```bash
pip install scikit-fuzzy numpy pandas matplotlib seaborn scikit-learn notebook
```

## **Dataset**

**Wholesale Customers Dataset**

The dataset contains annual expenditure information for customers of a wholesale distributor.

- **Dataset Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/292/wholesale+customers)
- **Download Dataset:** [Wholesale Customers Dataset – ZIP](https://archive.ics.uci.edu/static/public/292/wholesale+customers.zip)

| Parameter | Description |
|---|---|
| Total Records | 440 |
| Total Attributes | 8 |
| Expenditure Features | 6 |
| Selected Features | Milk and Grocery |
| Learning Type | Unsupervised |
| Target Variable | Not required |

### Dataset Attributes

| Attribute | Description |
|---|---|
| `Channel` | Customer distribution channel |
| `Region` | Geographical region |
| `Fresh` | Annual expenditure on fresh products |
| `Milk` | Annual expenditure on milk products |
| `Grocery` | Annual expenditure on grocery products |
| `Frozen` | Annual expenditure on frozen products |
| `Detergents_Paper` | Annual expenditure on detergents and paper products |
| `Delicassen` | Annual expenditure on delicatessen products |

Extract the dataset and place `Wholesale customers data.csv` in the same directory as the Jupyter Notebook.

```python
df = pd.read_csv("Wholesale customers data.csv")
```

The experiment initially uses Milk and Grocery as input features to simplify two-dimensional cluster visualization.

## **Hard Clustering vs Fuzzy Clustering**

| Parameter | K-Means | Fuzzy C-Means |
|---|---|---|
| Clustering Type | Hard clustering | Soft clustering |
| Cluster Assignment | Single cluster | Membership across multiple clusters |
| Membership Values | 0 or 1 | Between 0 and 1 |
| Overlapping Clusters | Not explicitly represented | Represented through membership values |
| Membership Uncertainty | Not directly available | Available |
| Fuzziness Parameter | Not applicable | Required |

For example, a customer may have the following fuzzy membership values:

| Cluster | Membership |
|---|---:|
| Cluster 1 | 0.20 |
| Cluster 2 | 0.65 |
| Cluster 3 | 0.15 |
| **Total** | **1.00** |

The customer predominantly belongs to Cluster 2 but also exhibits characteristics of the other clusters.

## **Mathematical Foundation**

### Fuzzy C-Means Objective Function

The algorithm minimizes the following objective function:

$$J_m=\sum_{i=1}^{N}\sum_{j=1}^{C}u_{ji}^{m}\left\|x_i-v_j\right\|^2$$

Where:

- $N$ = Total number of observations.
- $C$ = Number of clusters.
- $u_{ji}$ = Membership of observation $i$ in cluster $j$.
- $m$ = Fuzziness parameter.
- $x_i$ = Input observation.
- $v_j$ = Cluster centroid.

### Cluster Centroid Calculation

$$v_j=\frac{\sum_{i=1}^{N}u_{ji}^{m}x_i}{\sum_{i=1}^{N}u_{ji}^{m}}$$

Cluster centroids are calculated using membership-weighted observations.

### Membership Calculation

For nonzero distances, membership values are calculated using:

$$u_{ji}=\frac{1}{\displaystyle\sum_{k=1}^{C}\left(\frac{\|x_i-v_j\|}{\|x_i-v_k\|}\right)^{\frac{2}{m-1}}}$$

### Membership Constraint

For every observation:

$$\sum_{j=1}^{C}u_{ji}=1$$

For this experiment, the membership matrix returned by Scikit-fuzzy has dimensions:

$$U\in\mathbb{R}^{3\times440}$$

After transposition, the membership DataFrame has dimensions:

$$U^T\in\mathbb{R}^{440\times3}$$

### Dominant Cluster Assignment

$$\text{Cluster}_i=\underset{j}{\arg\max}\;(u_{ji})$$

Dominant cluster assignment converts fuzzy memberships into hard cluster labels for visualization and conventional cluster evaluation.

## **Data Preprocessing**

The Wholesale Customers dataset contains highly skewed expenditure values.

The following preprocessing techniques are implemented:

### Logarithmic Transformation

$$x_{\log}=\ln(1+x)$$

### Feature Standardization

$$z=\frac{x_{\log}-\mu}{\sigma}$$

```python
X_log = np.log1p(X)

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_log)
```

Logarithmic transformation reduces skewness, while standardization ensures that both features have comparable numerical scales.

## **Topics Covered**

| Topic | Functions and Concepts |
|---|---|
| Dataset Loading | `pd.read_csv()` |
| Data Exploration | `head()`, `info()`, `describe()` |
| Data Quality Analysis | Missing values and duplicate records |
| Correlation Analysis | `corr()`, `sns.heatmap()` |
| Feature Selection | Milk and Grocery |
| Logarithmic Transformation | `np.log1p()` |
| Feature Standardization | `StandardScaler()` |
| Fuzzy Clustering | `fuzz.cluster.cmeans()` |
| Membership Matrix | Fuzzy membership values |
| Cluster Centroids | Membership-weighted centres |
| Inverse Transformation | `inverse_transform()`, `np.expm1()` |
| Dominant Cluster | `np.argmax()` |
| Membership Strength | `np.max()` |
| Membership Verification | `np.allclose()` |
| Cluster Evaluation | FPC, PE, Silhouette, DBI and XB |
| Optimal Cluster Selection | Comparison of 2–10 clusters |
| New Customer Prediction | `fuzz.cluster.cmeans_predict()` |
| Sensitivity Analysis | Effect of fuzziness parameter |
| Result Export | `to_csv()`, `savefig()` |

## **Experiment Workflow**

```mermaid
flowchart TD
    A[Wholesale Customers Dataset] --> B[Exploratory Data Analysis]
    B --> C[Correlation Analysis]
    C --> D[Feature Selection]
    D --> E[Logarithmic Transformation]
    E --> F[Feature Standardization]
    F --> G[Fuzzy C-Means Clustering]
    G --> H[Cluster Centroid Calculation]
    G --> I[Fuzzy Membership Matrix]
    I --> J[Dominant Cluster Assignment]
    H --> K[Cluster Visualization]
    J --> K
    K --> L[Clustering Performance Evaluation]
    L --> M[Optimal Cluster Selection]
    M --> N[Fuzziness Parameter Analysis]
    G --> O[New Customer Membership Prediction]
    N --> P[Export Results]
    O --> P
```

## **Model Configuration**

| Parameter | Configuration |
|---|---|
| Algorithm | Fuzzy C-Means |
| Learning Type | Unsupervised Learning |
| Distance Metric | Euclidean Distance |
| Initial Number of Clusters | 3 |
| Fuzziness Parameter | 2 |
| Convergence Tolerance | 0.0001 |
| Maximum Iterations | 1,000 |
| Random Seed | 42 |
| Input Features | Milk and Grocery |
| Feature Transformation | Logarithmic |
| Feature Scaling | StandardScaler |
| Cluster Selection Range | 2–10 |
| Figure Export Resolution | 300 DPI |

## **Clustering Performance Evaluation**

The experiment evaluates clustering quality using five validation metrics.

| Metric | Abbreviation | Preferred Value |
|---|---|---|
| Fuzzy Partition Coefficient | FPC | Higher |
| Partition Entropy | PE | Lower |
| Silhouette Score | SS | Higher |
| Davies-Bouldin Index | DBI | Lower |
| Xie-Beni Index | XB | Lower |

### Fuzzy Partition Coefficient (FPC)

Measures the degree of membership concentration.

$$FPC=\frac{1}{N}\sum_{i=1}^{N}\sum_{j=1}^{C}u_{ji}^{2}$$

The theoretical range is:

$$\frac{1}{C}\leq FPC\leq1$$

Higher values indicate crisper cluster memberships.

### Partition Entropy (PE)

Measures the uncertainty associated with fuzzy membership values.

$$PE=-\frac{1}{N}\sum_{i=1}^{N}\sum_{j=1}^{C}u_{ji}\ln(u_{ji})$$

Lower values indicate less membership uncertainty.

### Silhouette Score

Measures cluster cohesion and separation.

$$s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}$$

The score ranges from −1 to +1.

### Davies-Bouldin Index

Measures the ratio of within-cluster dispersion to between-cluster separation.

Lower values generally indicate better clustering.

### Xie-Beni Index

Evaluates fuzzy cluster compactness and separation.

$$XB=\frac{\displaystyle\sum_{i=1}^{N}\sum_{j=1}^{C}u_{ji}^{m}\|x_i-v_j\|^2}{N\displaystyle\min_{j\neq k}\|v_j-v_k\|^2}$$

Lower values indicate more compact and well-separated fuzzy clusters.

**Note:** Silhouette Score and Davies-Bouldin Index are calculated using dominant cluster labels, whereas FPC, PE and Xie-Beni directly incorporate fuzzy membership values.

## **Optimal Cluster Selection**

The notebook evaluates different numbers of clusters from 2 to 10.

The following metrics are compared:

- Fuzzy Partition Coefficient
- Silhouette Score
- Davies-Bouldin Index
- Xie-Beni Index

The preferred number of clusters according to the Xie-Beni criterion is selected using:

```python
best_k = int(
    evaluation_df.loc[
        evaluation_df["Xie_Beni"].idxmin(),
        "Clusters"
    ]
)
```

Students should compare all evaluation metrics before interpreting the final cluster structure.

## **Effect of Fuzziness Parameter**

The fuzziness parameter controls the softness of cluster memberships.

| Fuzziness Parameter | Interpretation |
|---|---|
| Approaches 1 | Membership becomes closer to hard clustering |
| 2 | Commonly used reference configuration |
| Higher values | Membership becomes more distributed across clusters |
| Very large values | Membership tends towards a uniform distribution |

The notebook evaluates:

```python
fuzziness_values = [1.2, 1.5, 2, 2.5, 3, 4, 5]
```

The effect of the fuzziness parameter is analysed using the Fuzzy Partition Coefficient.

## **New Customer Membership Prediction**

The trained model predicts fuzzy membership values for a new wholesale customer.

| Input Feature | Annual Expenditure |
|---|---:|
| Milk | 6,000 |
| Grocery | 8,500 |

```python
new_customer = pd.DataFrame({
    "Milk": [6000],
    "Grocery": [8500]
})

new_log = np.log1p(new_customer)

new_scaled = scaler.transform(new_log)
```

The previously learned cluster centroids are used for prediction through:

```python
u_new, _, _, _, _, _ = fuzz.cluster.cmeans_predict(
    test_data=new_scaled.T,
    cntr_trained=centers,
    m=m,
    error=0.0001,
    maxiter=1000,
    seed=42
)
```

The model generates:

- Membership values across all three clusters.
- Dominant cluster assignment.
- Maximum membership strength.

## **Visualization and Analysis**

| Visualization | Purpose |
|---|---|
| Correlation Matrix | Identifies relationships between expenditure categories |
| Original Dataset Scatter Plot | Visualizes customers before clustering |
| Fuzzy Cluster Scatter Plot | Displays dominant clusters and centroids |
| Membership Strength Plot | Identifies strong and ambiguous memberships |
| Membership Heatmap | Displays customer-wise membership distribution |
| Objective Function Plot | Analyses algorithm convergence |
| Cluster Selection Plots | Compares different numbers of clusters |
| Fuzziness Parameter Plot | Analyses the effect of changing membership softness |

## **Practical Implementation**

[Open Experiment 10 – Jupyter Notebook](./Experiment%2010%20Fuzzy%20Clustering%20.ipynb)

Students can execute the notebook using:

- [Jupyter Notebook](https://jupyter.org/)
- [Google Colab](https://colab.research.google.com/)

Execute all cells sequentially and analyse the generated clustering results.

## **Expected Outputs**

- Dataset information and statistical analysis.
- Correlation matrix.
- Original and preprocessed datasets.
- Learned cluster centroids.
- Fuzzy membership matrix.
- Membership constraint verification.
- Dominant cluster labels.
- Maximum membership values.
- Fuzzy clustering visualization.
- Membership strength visualization.
- Objective function convergence plot.
- Five clustering evaluation metrics.
- Preferred number of clusters based on the Xie-Beni Index.
- Identification of ambiguous customers.
- New customer membership prediction.
- Fuzziness parameter sensitivity analysis.

## **Generated Files**

### CSV Files

| Filename | Description |
|---|---|
| `Wholesale_Fuzzy_Clustering_Results.csv` | Customer data with cluster labels and memberships |
| `Wholesale_Cluster_Centroids.csv` | Cluster centroids in original expenditure units |
| `Wholesale_Clustering_Evaluation.csv` | Performance comparison across cluster counts |

### Visualization Files

| Filename | Description |
|---|---|
| `01_Correlation_Matrix.png` | Feature correlation analysis |
| `02_Original_Dataset.png` | Original customer distribution |
| `03_Fuzzy_Clusters.png` | Fuzzy clustering results |
| `04_Membership_Strength.png` | Membership strength visualization |
| `05_Membership_Heatmap.png` | Customer membership matrix |
| `06_Objective_Function.png` | Algorithm convergence |
| `07_Cluster_Selection_FPC.png` | FPC comparison |
| `07_Cluster_Selection_Silhouette.png` | Silhouette Score comparison |
| `07_Cluster_Selection_Davies_Bouldin.png` | Davies-Bouldin Index comparison |
| `07_Cluster_Selection_Xie_Beni.png` | Xie-Beni Index comparison |
| `08_Effect_of_Fuzziness.png` | Fuzziness parameter analysis |

## **Practice Exercises**

- Implement Fuzzy C-Means without logarithmic transformation and compare the results.
- Compare Fuzzy C-Means with K-Means clustering.
- Implement clustering using all six expenditure features.
- Analyse the effect of different numbers of clusters.
- Verify that membership values sum to one for every customer.
- Identify customers with the most ambiguous cluster memberships.
- Compare the cluster counts preferred by different evaluation metrics.
- Analyse the effect of different fuzziness parameter values.
- Predict membership values for five new wholesale customers.
- Refit the model using the preferred number of clusters and compare the results.

## **Viva Questions**

- What is the difference between hard clustering and fuzzy clustering?
- Why is Fuzzy C-Means an unsupervised learning algorithm?
- What is the physical significance of fuzzy membership?
- Why must membership values sum to one?
- What is the role of the fuzziness parameter?
- How are cluster centroids calculated?
- Why is feature standardization required?
- Why is logarithmic transformation applied to this dataset?
- What is the difference between FPC and Partition Entropy?
- Why is the Xie-Beni Index suitable for fuzzy clustering?
- How are ambiguous customers identified?
- Are fuzzy membership values equivalent to classification probabilities?
- How does Fuzzy C-Means predict memberships for new observations?

## **Expected Outcome**

Students will develop practical and mathematical skills in implementing fuzzy clustering, interpreting overlapping cluster memberships, evaluating clustering quality, selecting cluster configurations and analysing uncertainty in unsupervised machine learning applications.

## **Real-World Applications**

- Customer segmentation
- Market basket and purchasing behaviour analysis
- Healthcare data analysis
- Medical image segmentation
- Industrial fault detection
- Power system operating condition classification
- Renewable energy generation pattern analysis
- IoT sensor data clustering
- Pattern recognition
- Intelligent decision-support systems

## **References**

- [Scikit-fuzzy – Official Documentation](https://scikit-fuzzy.github.io/scikit-fuzzy/)
- [Scikit-fuzzy – Fuzzy C-Means Clustering](https://scikit-fuzzy.github.io/scikit-fuzzy/auto_examples/plot_cmeans.html)
- [UCI Wholesale Customers Dataset](https://archive.ics.uci.edu/dataset/292/wholesale+customers)
- [Scikit-learn – Clustering Evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation)
- [Scikit-learn – StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [NumPy Documentation](https://numpy.org/doc/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Seaborn Documentation](https://seaborn.pydata.org/)

### Foundational Research

- Dunn, J. C. (1973). A Fuzzy Relative of the ISODATA Process and Its Use in Detecting Compact Well-Separated Clusters.
- Bezdek, J. C. (1981). Pattern Recognition with Fuzzy Objective Function Algorithms.
- Xie, X. L., and Beni, G. (1991). A Validity Measure for Fuzzy Clustering.

## **Acknowledgement**

The **UCI Machine Learning Repository** is acknowledged for providing the Wholesale Customers dataset used in this laboratory experiment.

**Dataset Citation:**

Wholesale Customers (2014). UCI Machine Learning Repository.

**DOI:** [10.24432/C5030X](https://doi.org/10.24432/C5030X)

The foundational contributions of **J. C. Dunn, James C. Bezdek, X. L. Xie and G. Beni** to fuzzy clustering and cluster validation are also acknowledged.

The official documentation and open-source educational resources provided by the Scikit-fuzzy, Scikit-learn, NumPy, Pandas, Matplotlib and Seaborn communities are acknowledged for supporting the practical implementation.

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

