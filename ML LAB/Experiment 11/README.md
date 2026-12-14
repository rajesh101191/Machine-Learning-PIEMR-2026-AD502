# Machine Learning Laboratory (AD502)

## Experiment 11 – K-Means Clustering

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-learn](https://img.shields.io/badge/Library-Scikit--learn-orange)
![Algorithm](https://img.shields.io/badge/Algorithm-K--Means-green)
![Learning](https://img.shields.io/badge/Learning-Unsupervised-blue)
![Dataset](https://img.shields.io/badge/Dataset-Mall%20Customers-purple)
![Level](https://img.shields.io/badge/Level-Intermediate-yellow)

## **Aim**

To implement the K-Means clustering algorithm using the Mall Customers dataset for customer segmentation based on annual income and spending behaviour, determine a suitable number of clusters using the Elbow Method and evaluate clustering quality using the Silhouette Score.

## **Learning Outcomes**

After completing this experiment, students will be able to:

- Explain the working principles of K-Means clustering.
- Differentiate between supervised and unsupervised learning.
- Apply feature selection and standardization.
- Implement K-Means clustering using Scikit-learn.
- Determine a suitable number of clusters using the Elbow Method.
- Interpret cluster centroids and customer segmentation patterns.
- Evaluate clustering performance using the Silhouette Score.
- Analyse cluster-wise customer spending behaviour.

**Bloom's Taxonomy Levels:** BL2 – Understand, BL3 – Apply, BL4 – Analyse, BL5 – Evaluate.

## **Prerequisites**

- Basic Python programming
- NumPy and Pandas
- Fundamentals of statistics
- Euclidean distance
- Exploratory data analysis
- Fundamentals of unsupervised learning

## **Libraries Required**

| Library | Purpose |
|---|---|
| NumPy | Numerical operations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data and cluster visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Feature scaling, clustering and performance evaluation |

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook
```

## **Dataset**

**Mall Customers Dataset (`Mall_Customers.csv`)**

The dataset contains customer demographic, income and spending information used for customer segmentation.

**Dataset Reference:** [Mall Customer Segmentation Dataset – Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

| Parameter | Description |
|---|---|
| Typical Number of Records | 200 |
| Total Attributes | 5 |
| Selected Features | 2 |
| Number of Clusters Implemented | 5 |
| Target Variable | Not required |

### Dataset Attributes

| Attribute | Description |
|---|---|
| `CustomerID` | Unique customer identification number |
| `Gender` | Customer gender |
| `Age` | Customer age |
| `Annual Income (k$)` | Annual income in thousands of dollars |
| `Spending Score (1-100)` | Customer spending behaviour score |

Place `Mall_Customers.csv` in the same directory as the Jupyter Notebook.

```python
import pandas as pd

df = pd.read_csv("Mall_Customers.csv")
```

The experiment uses Annual Income and Spending Score as input features.

## **Mathematical Foundation**

### Euclidean Distance

K-Means assigns observations to their nearest cluster centroid using Euclidean distance.

$$d(x_i,\mu_j)=\sqrt{\sum_{l=1}^{p}(x_{il}-\mu_{jl})^2}$$

Where:

- $x_i$ = Input observation.
- $\mu_j$ = Cluster centroid.
- $p$ = Number of input features.

### Cluster Assignment

Each observation is assigned to its nearest centroid.

$$c_i=\underset{j}{\arg\min}\;\|x_i-\mu_j\|^2$$

### Centroid Calculation

The centroid of each cluster is updated by calculating the mean of its assigned observations.

$$\mu_j=\frac{1}{|C_j|}\sum_{x_i\in C_j}x_i$$

### Within-Cluster Sum of Squares (WCSS)

The objective of K-Means is to minimize the total squared distance between observations and their respective cluster centroids.

$$WCSS=\sum_{j=1}^{K}\sum_{x_i\in C_j}\|x_i-\mu_j\|^2$$

Where:

- $K$ = Number of clusters.
- $C_j$ = Observations belonging to cluster $j$.
- $\mu_j$ = Centroid of cluster $j$.

## **Data Preprocessing**

Feature standardization is performed using StandardScaler.

$$z=\frac{x-\mu}{\sigma}$$

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)
```

Standardization prevents features with larger numerical scales from dominating distance calculations.

## **Topics Covered**

| Topic | Functions and Concepts |
|---|---|
| Dataset Loading | `pd.read_csv()` |
| Data Exploration | `head()`, `shape`, `info()` |
| Distribution Analysis | `sns.histplot()` |
| Feature Visualization | `plt.scatter()` |
| Feature Selection | Annual Income and Spending Score |
| Feature Standardization | `StandardScaler()` |
| Elbow Method | `inertia_`, WCSS |
| K-Means Clustering | `KMeans()` |
| Cluster Assignment | `fit_predict()` |
| Cluster Centroids | `cluster_centers_` |
| Inverse Transformation | `inverse_transform()` |
| Cluster Evaluation | `silhouette_score()` |
| Customer Distribution | `value_counts()` |
| Cluster-wise Analysis | `sns.boxplot()` |

## **Experiment Workflow**

```mermaid
flowchart TD
    A[Mall Customers Dataset] --> B[Exploratory Data Analysis]
    B --> C[Feature Selection]
    C --> D[Feature Standardization]
    D --> E[Elbow Method]
    E --> F[Select Number of Clusters]
    F --> G[Initialize Cluster Centroids]
    G --> H[Calculate Euclidean Distance]
    H --> I[Assign Customers to Nearest Centroid]
    I --> J[Update Cluster Centroids]
    J --> K{Convergence Reached?}
    K -->|No| H
    K -->|Yes| L[Final Customer Clusters]
    L --> M[Cluster Visualization]
    L --> N[Silhouette Score]
    M --> O[Customer Segmentation Analysis]
    N --> O
```

## **Elbow Method**

The Elbow Method helps identify a suitable number of clusters by analysing WCSS for different values of K.

The notebook evaluates:

$$K=1,2,3,\ldots,10$$

```python
wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)
```

The elbow point represents a trade-off between cluster compactness and model complexity.

**Note:** WCSS generally decreases as the number of clusters increases. Therefore, the lowest WCSS alone does not determine the best value of K.

## **Model Configuration**

| Parameter | Configuration |
|---|---|
| Algorithm | K-Means Clustering |
| Learning Type | Unsupervised Learning |
| Clustering Type | Hard Clustering |
| Distance Metric | Euclidean Distance |
| Number of Clusters | 5 |
| Elbow Method Range | 1–10 |
| Initialization Method | K-Means++ (default) |
| Number of Initializations | 10 |
| Maximum Iterations | 300 (default) |
| Random State | 42 |
| Feature Scaling | StandardScaler |
| Selected Features | Annual Income and Spending Score |
| Evaluation Metric | Silhouette Score |

## **Clustering Performance Evaluation**

### Silhouette Score

The Silhouette Score measures how closely an observation matches its own cluster compared with neighbouring clusters.

$$s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}$$

Where:

- $a(i)$ = Average distance between observation $i$ and other observations in its own cluster.
- $b(i)$ = Minimum average distance between observation $i$ and observations in another cluster.

The overall Silhouette Score is:

$$S=\frac{1}{N}\sum_{i=1}^{N}s(i)$$

| Silhouette Score | Interpretation |
|---|---|
| Near +1 | Well-separated clusters |
| Near 0 | Overlapping clusters |
| Near −1 | Potentially incorrect cluster assignments |

```python
from sklearn.metrics import silhouette_score

score = silhouette_score(X_scaled, clusters)

print("Silhouette Score:", score)
```

## **Customer Segmentation**

The model groups customers into five clusters based on annual income and spending behaviour.

Possible customer segments include:

| Customer Segment | Annual Income | Spending Score |
|---|---|---|
| Premium Customers | High | High |
| Potential Customers | High | Low |
| Budget-Conscious Customers | Low | Low |
| Frequent Spenders | Low | High |
| Average Customers | Medium | Medium |

**Note:** These are illustrative business interpretations. Actual segment names should be assigned after examining the learned cluster centroids. Cluster labels 0–4 do not represent a fixed ranking.

## **Cluster Centroid Interpretation**

The learned centroids are initially represented in standardized feature space.

To interpret them in their original units:

```python
centroids = scaler.inverse_transform(
    kmeans.cluster_centers_
)
```

The transformed centroids represent annual income and spending score values, allowing meaningful customer segmentation.

## **Visualization and Analysis**

| Visualization | Purpose |
|---|---|
| Annual Income Histogram | Analyses customer income distribution |
| Spending Score Histogram | Analyses spending behaviour |
| Income vs Spending Scatter Plot | Visualizes customer distribution |
| Elbow Method Plot | Helps select the number of clusters |
| K-Means Cluster Plot | Displays customer segments |
| Cluster Centroid Plot | Identifies cluster centres |
| Cluster-wise Boxplot | Compares spending behaviour across clusters |

## **Practical Implementation**

[Open Experiment 11 – Jupyter Notebook](./K%20Means%20Clustering.ipynb)

Students can execute the notebook using:

- [Jupyter Notebook](https://jupyter.org/)
- [Google Colab](https://colab.research.google.com/)

Execute all cells sequentially and analyse the generated clustering results.

## **Expected Outputs**

- Dataset information and statistical distributions.
- Annual income and spending score histograms.
- Original customer distribution scatter plot.
- Standardized input features.
- Elbow Method graph.
- Five customer clusters.
- Cluster centroids in original feature units.
- Silhouette Score.
- Cluster-wise customer count.
- Cluster-wise spending score boxplot.

## **K-Means vs Fuzzy C-Means**

Compare this experiment with Experiment 10 – Fuzzy C-Means Clustering.

| Parameter | K-Means | Fuzzy C-Means |
|---|---|---|
| Clustering Type | Hard | Soft |
| Cluster Assignment | Single cluster | Multiple cluster memberships |
| Membership Values | 0 or 1 | Between 0 and 1 |
| Cluster Centre | Arithmetic mean | Membership-weighted mean |
| Fuzziness Parameter | Not required | Required |
| Computational Complexity | Generally lower | Generally higher |
| Overlapping Membership | Not represented | Explicitly represented |
| Evaluation Metrics | WCSS, Silhouette Score | FPC, PE, Xie-Beni Index |

## **Advantages and Limitations**

| Advantages | Limitations |
|---|---|
| Simple to implement | Requires predefined K |
| Computationally efficient | Sensitive to outliers |
| Easy to interpret | Sensitive to feature scaling |
| Suitable for large datasets | Sensitive to centroid initialization |
| Useful for customer segmentation | Works best with compact, approximately spherical clusters |

## **Practice Exercises**

- Implement K-Means without feature standardization and compare the results.
- Compare clustering results for K = 3, 4, 5 and 6.
- Calculate the Silhouette Score for different values of K.
- Compare the cluster counts suggested by the Elbow Method and Silhouette Score.
- Include Age as an additional input feature.
- Investigate the effect of different random seeds.
- Calculate the Davies-Bouldin Index.
- Export customer cluster assignments into a CSV file.
- Predict the cluster of a new customer.
- Compare K-Means and Fuzzy C-Means using the same dataset.

## **Viva Questions**

- What is K-Means clustering?
- Why is K-Means considered an unsupervised learning algorithm?
- What is the physical significance of a centroid?
- What is WCSS?
- Why does WCSS decrease as K increases?
- What is the purpose of the Elbow Method?
- Why is feature standardization important?
- What is the difference between K-Means and K-Means++?
- What does a negative Silhouette Score indicate?
- Why is inverse transformation applied to cluster centroids?
- What happens when K-Means encounters outliers?
- What is the difference between K-Means and Fuzzy C-Means?

## **Expected Outcome**

Students will develop practical and mathematical skills in unsupervised learning, distance-based clustering, feature standardization, centroid interpretation, customer segmentation and clustering performance evaluation.

## **Real-World Applications**

- Customer segmentation
- Market analysis
- Recommendation systems
- Image segmentation
- Industrial fault detection
- IoT sensor data clustering
- Electricity consumption pattern analysis
- Renewable energy generation pattern classification
- Document clustering
- Pattern recognition

## **References**

- [Scikit-learn – K-Means Clustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
- [Scikit-learn – Clustering Algorithms](https://scikit-learn.org/stable/modules/clustering.html)
- [Scikit-learn – Silhouette Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
- [Scikit-learn – StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [Mall Customer Segmentation Dataset](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
- [NumPy Documentation](https://numpy.org/doc/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Seaborn Documentation](https://seaborn.pydata.org/)

### Foundational Research

- MacQueen, J. (1967). *Some Methods for Classification and Analysis of Multivariate Observations.*
- Lloyd, S. (1982). *Least Squares Quantization in PCM.*
- Arthur, D., and Vassilvitskii, S. (2007). *K-Means++: The Advantages of Careful Seeding.*
- Rousseeuw, P. J. (1987). *Silhouettes: A Graphical Aid to the Interpretation and Validation of Cluster Analysis.*

## **Acknowledgement**

The Kaggle community and the contributors of the Mall Customers dataset are acknowledged for making customer segmentation datasets available for machine learning education.

The foundational contributions of **James MacQueen, Stuart Lloyd, David Arthur, Sergei Vassilvitskii and Peter J. Rousseeuw** to clustering algorithms, centroid initialization and clustering validation are also acknowledged.

The official documentation and open-source educational resources provided by the Scikit-learn, NumPy, Pandas, Matplotlib and Seaborn communities are acknowledged for supporting the practical implementation.

The experiment documentation, mathematical explanations, learning outcomes and supplementary practice exercises have been structured to support academic instruction and Outcome-Based Education (OBE).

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

