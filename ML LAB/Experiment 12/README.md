# Machine Learning Laboratory (AD502)

## Experiment 12 – DBSCAN Clustering Using Moons Dataset

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-learn](https://img.shields.io/badge/Library-Scikit--learn-orange)
![Algorithm](https://img.shields.io/badge/Algorithm-DBSCAN-green)
![Learning](https://img.shields.io/badge/Learning-Unsupervised-blue)
![Dataset](https://img.shields.io/badge/Dataset-Moons-purple)
![Level](https://img.shields.io/badge/Level-Intermediate-yellow)

## **Aim**

To implement the Density-Based Spatial Clustering of Applications with Noise (DBSCAN) algorithm using the synthetic Moons dataset, identify non-linear clusters, detect noise points and evaluate clustering performance using the Silhouette Score.

## **Learning Outcomes**

After completing this experiment, students will be able to:

- Explain the working principles of density-based clustering.
- Differentiate between core points, border points and noise points.
- Generate synthetic datasets using Scikit-learn.
- Implement DBSCAN for non-linear clustering.
- Interpret the significance of epsilon and minimum samples.
- Identify and visualize noise points.
- Evaluate clustering performance using the Silhouette Score.
- Compare density-based and centroid-based clustering algorithms.

**Bloom's Taxonomy Levels:** BL2 – Understand, BL3 – Apply, BL4 – Analyse, BL5 – Evaluate.

## **Prerequisites**

- Basic Python programming
- NumPy and Matplotlib
- Euclidean distance
- Fundamentals of statistics
- Unsupervised learning
- Basic understanding of K-Means clustering

## **Libraries Required**

| Library | Purpose |
|---|---|
| NumPy | Numerical operations and cluster label analysis |
| Pandas | Data manipulation |
| Matplotlib | Dataset and cluster visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Dataset generation, clustering and evaluation |

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook
```

## **Dataset**

**Synthetic Moons Dataset**

The Moons dataset contains two interleaving, non-linear, crescent-shaped groups of observations. It is commonly used to evaluate clustering algorithms capable of identifying arbitrary-shaped clusters.

| Parameter | Configuration |
|---|---|
| Total Samples | 500 |
| Input Features | 2 |
| Underlying Groups | 2 |
| Noise Parameter | 0.08 |
| Random State | 42 |
| Dataset Type | Synthetic |
| External CSV Required | No |

The dataset is generated directly using Scikit-learn.

```python
from sklearn.datasets import make_moons

X, y = make_moons(
    n_samples=500,
    noise=0.08,
    random_state=42
)
```

**Dataset Reference:** [Scikit-learn – Make Moons](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html)

The original labels `y` are not used during DBSCAN clustering.

## **Key Concepts in DBSCAN**

| Concept | Description |
|---|---|
| Core Point | A point having at least `min_samples` observations within its epsilon neighbourhood, including itself |
| Border Point | A non-core point located within the neighbourhood of a core point |
| Noise Point | A point that is neither a core point nor reachable as a border point |
| Epsilon (`eps`) | Maximum neighbourhood distance |
| Minimum Samples (`min_samples`) | Minimum number of observations required to establish a core point |
| Density Reachability | Connectivity between observations through dense neighbourhoods |
| Density Connectivity | Relationship between observations connected through a common density-reachable point |

## **Mathematical Foundation**

### Euclidean Distance

The distance between two observations is calculated as:

$$d(x_i,x_j)=\sqrt{\sum_{k=1}^{p}(x_{ik}-x_{jk})^2}$$

For the two-dimensional Moons dataset:

$$d(x_i,x_j)=\sqrt{(x_{i1}-x_{j1})^2+(x_{i2}-x_{j2})^2}$$

### Epsilon Neighbourhood

The epsilon neighbourhood of a point is defined as:

$$N_{\epsilon}(x_i)=\{x_j:d(x_i,x_j)\leq\epsilon\}$$

### Core Point Condition

A point is classified as a core point when:

$$|N_{\epsilon}(x_i)|\geq MinPts$$

For this experiment:

$$\epsilon=0.2$$

$$MinPts=5$$

Therefore, a point must have at least five observations, including itself, within a radius of 0.2 to qualify as a core point.

## **Topics Covered**

| Topic | Functions and Concepts |
|---|---|
| Dataset Generation | `make_moons()` |
| Dataset Visualization | `plt.scatter()` |
| Density-Based Clustering | `DBSCAN()` |
| Cluster Assignment | `fit_predict()` |
| Cluster Label Identification | `np.unique()` |
| Noise Detection | Boolean indexing |
| Number of Clusters | `len()`, `set()` |
| Number of Noise Points | `count()` |
| Performance Evaluation | `silhouette_score()` |
| Cluster Visualization | Colour mapping and colour bars |
| Comparative Visualization | `plt.subplot()` |

## **Experiment Workflow**

```mermaid
flowchart TD
    A[Generate Moons Dataset] --> B[Visualize Original Dataset]
    B --> C[Define Epsilon and Minimum Samples]
    C --> D[Apply DBSCAN Algorithm]
    D --> E[Identify Core Points]
    E --> F[Expand Density-Connected Clusters]
    F --> G[Assign Cluster Labels]
    G --> H[Identify Noise Points]
    G --> I[Visualize Clusters]
    H --> J[Calculate Noise Count]
    I --> K[Calculate Number of Clusters]
    J --> L[Performance Evaluation]
    K --> L
    L --> M[Silhouette Score]
    M --> N[Analyse Clustering Results]
```

## **Model Configuration**

| Parameter | Configuration |
|---|---|
| Algorithm | DBSCAN |
| Learning Type | Unsupervised Learning |
| Clustering Type | Density-Based |
| Distance Metric | Euclidean Distance |
| Epsilon | 0.2 |
| Minimum Samples | 5 |
| Number of Clusters | Automatically determined |
| Dataset Samples | 500 |
| Input Dimensions | 2 |
| Noise Label | −1 |
| Evaluation Metric | Silhouette Score |

## **DBSCAN Implementation**

```python
from sklearn.cluster import DBSCAN

dbscan = DBSCAN(
    eps=0.2,
    min_samples=5
)

clusters = dbscan.fit_predict(X)
```

Unlike K-Means, DBSCAN does not require the number of clusters to be specified beforehand.

## **Cluster Label Interpretation**

| Label | Meaning |
|---|---|
| 0 | First identified cluster |
| 1 | Second identified cluster |
| 2 and above | Additional clusters, if detected |
| −1 | Noise points |

Cluster labels are identifiers and do not represent a ranking.

## **Noise Detection**

DBSCAN assigns a label of −1 to observations that do not belong to any identified cluster.

```python
noise_points = X[clusters == -1]

noise_count = list(clusters).count(-1)

print("Number of Noise Points:", noise_count)
```

The total number of clusters is calculated by excluding the noise label.

```python
n_clusters = len(set(clusters)) - (
    1 if -1 in clusters else 0
)

print("Number of Clusters:", n_clusters)
```

### Noise Percentage

As an additional analysis, students can calculate the percentage of noise points:

$$Noise\ Percentage=\frac{N_{noise}}{N_{total}}\times100$$

```python
noise_percentage = (
    noise_count / len(X)
) * 100

print("Noise Percentage:", noise_percentage)
```

## **Effect of DBSCAN Parameters**

| Parameter Variation | Expected Effect |
|---|---|
| Very small epsilon | More noise points and fragmented clusters |
| Very large epsilon | Separate clusters may merge |
| Low `min_samples` | Smaller dense regions may form clusters |
| High `min_samples` | Stricter density requirement and potentially more noise |
| Suitable parameter combination | Meaningful density-connected clusters |

Parameter selection depends on the dataset distribution, feature scale and local density.

## **Clustering Performance Evaluation**

### Silhouette Score

The Silhouette Score measures cluster cohesion and separation.

$$s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}$$

Where:

- $a(i)$ = Average distance between an observation and other observations in its own cluster.
- $b(i)$ = Minimum average distance between the observation and observations in another cluster.

The overall Silhouette Score is:

$$S=\frac{1}{N}\sum_{i=1}^{N}s(i)$$

| Silhouette Score | Interpretation |
|---|---|
| Near +1 | Well-separated clusters |
| Near 0 | Overlapping clusters |
| Near −1 | Potentially incorrect cluster assignments |

The notebook calculates the score using:

```python
from sklearn.metrics import silhouette_score

score = silhouette_score(X, clusters)

print("Silhouette Score:", score)
```

**Important:** Scikit-learn treats the noise label −1 as another cluster when calculating the Silhouette Score. Students should also evaluate the score after excluding noise points and compare both results.

Silhouette Score may not fully capture the quality of non-convex clusters such as the Moons dataset.

## **Visualization and Analysis**

| Visualization | Purpose |
|---|---|
| Original Moons Dataset | Understand the non-linear data distribution |
| DBSCAN Cluster Plot | Visualize density-connected clusters |
| Noise Detection Plot | Highlight detected noise points in red |
| Original vs Clustered Dataset | Compare observations before and after clustering |

## **Comparison of Clustering Algorithms**

Compare this experiment with Experiment 10 – Fuzzy C-Means and Experiment 11 – K-Means.

| Parameter | K-Means | Fuzzy C-Means | DBSCAN |
|---|---|---|---|
| Clustering Approach | Centroid-based | Fuzzy centroid-based | Density-based |
| Cluster Assignment | Hard | Soft | Hard with noise label |
| Predefined Cluster Count | Required | Required | Not required |
| Arbitrary-Shaped Clusters | Limited | Limited | Supported |
| Explicit Noise Detection | No | No | Yes |
| Cluster Centroids | Required | Required | Not required |
| Main Parameters | K | C and m | eps and min_samples |
| Overlapping Membership | No | Yes | No |
| Suitable Dataset | Compact clusters | Overlapping groups | Non-linear clusters |

## **Advantages and Limitations**

| Advantages | Limitations |
|---|---|
| Detects arbitrary-shaped clusters | Sensitive to epsilon selection |
| Automatically determines cluster count | Difficulties with varying-density datasets |
| Explicitly identifies noise points | Sensitive to feature scaling |
| Suitable for non-linear datasets | Distance measures become less informative in high dimensions |
| Does not require centroid initialization | Large neighbourhoods can increase computational requirements |

## **Practical Implementation**

[Open Experiment 12 – Jupyter Notebook](./DBSCAN%20Clustering%20Using%20Moons%20Datasets.ipynb)

Students can execute the notebook using:

- [Jupyter Notebook](https://jupyter.org/)
- [Google Colab](https://colab.research.google.com/)

Execute all cells sequentially and analyse the generated clustering results.

No external dataset download is required.

## **Expected Outputs**

- Original Moons dataset scatter plot.
- Automatically identified cluster labels.
- Non-linear cluster visualization.
- Noise detection visualization.
- Total number of identified clusters.
- Total number of noise points.
- Silhouette Score.
- Side-by-side comparison of original and clustered data.

## **Practice Exercises**

- Implement DBSCAN using different epsilon values.
- Analyse the effect of changing `min_samples`.
- Increase the dataset noise from 0.08 to 0.15 and compare the results.
- Identify and separately visualize core, border and noise points.
- Calculate the percentage of noise points.
- Calculate the Silhouette Score after excluding noise points.
- Compare DBSCAN and K-Means using the same Moons dataset.
- Implement DBSCAN using the concentric circles dataset.
- Determine a suitable epsilon value using the K-Distance graph.
- Export cluster labels and noise information into a CSV file.

## **Viva Questions**

- What is DBSCAN?
- Why is DBSCAN considered an unsupervised learning algorithm?
- What is the significance of epsilon?
- What is the role of `min_samples`?
- What is the difference between core, border and noise points?
- What does cluster label −1 represent?
- Why does DBSCAN not require a predefined number of clusters?
- Why is DBSCAN more suitable than K-Means for the Moons dataset?
- What happens when epsilon is too small?
- What happens when epsilon is too large?
- Can DBSCAN handle clusters with varying densities?
- How do noise points affect the Silhouette Score?
- What is the difference between density reachability and density connectivity?

## **Expected Outcome**

Students will develop practical and mathematical skills in density-based clustering, non-linear pattern recognition, noise detection, parameter interpretation and unsupervised learning performance evaluation.

## **Real-World Applications**

- Anomaly detection
- Fraud detection
- Geospatial data analysis
- GPS trajectory clustering
- Industrial fault detection
- IoT sensor anomaly detection
- Power system abnormal operating condition identification
- Renewable energy generation pattern analysis
- Image segmentation
- Network intrusion detection

## **References**

- [Scikit-learn – DBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html)
- [Scikit-learn – Make Moons Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html)
- [Scikit-learn – Clustering Algorithms](https://scikit-learn.org/stable/modules/clustering.html)
- [Scikit-learn – Silhouette Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
- [NumPy Documentation](https://numpy.org/doc/stable/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)

### Foundational Research

Ester, M., Kriegel, H. P., Sander, J., and Xu, X. (1996). *A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise.*

Proceedings of the Second International Conference on Knowledge Discovery and Data Mining (KDD-96), pp. 226–231.

## **Acknowledgement**

The foundational contributions of **Martin Ester, Hans-Peter Kriegel, Jörg Sander and Xiaowei Xu** are acknowledged for introducing the DBSCAN clustering algorithm.

The Scikit-learn community is acknowledged for providing the DBSCAN implementation and synthetic Moons dataset generation functionality.

The official documentation and open-source educational resources provided by the NumPy, Pandas, Matplotlib and Seaborn communities are also acknowledged.

The experiment documentation, mathematical explanations, learning outcomes and supplementary practice exercises have been structured to support academic instruction and Outcome-Based Education (OBE).

All credit for third-party algorithms, libraries and educational resources belongs to their respective creators and copyright holders.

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

