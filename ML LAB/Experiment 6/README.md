# Machine Learning Laboratory (AD502)

## Experiment 06 – Data Visualization using Matplotlib

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Matplotlib](https://img.shields.io/badge/Library-Matplotlib-orange)
![NumPy](https://img.shields.io/badge/Library-NumPy-blue)
![Pandas](https://img.shields.io/badge/Library-Pandas-purple)
![Level](https://img.shields.io/badge/Level-Beginner-green)

## **Aim**

To implement data visualization techniques using Matplotlib, NumPy and Pandas for exploratory data analysis, statistical interpretation and machine learning applications.

## **Learning Outcomes**

After completing this experiment, students will be able to:

- Explain the fundamental concepts and architecture of Matplotlib.
- Differentiate between Pyplot and Object-Oriented plotting approaches.
- Implement line plots, scatter plots, bar charts and histograms.
- Visualize numerical arrays and Pandas DataFrames.
- Analyse real-world datasets using graphical representations.
- Customize plots using colours, legends, styles and axis limits.
- Generate and export publication-quality visualizations.

**Bloom's Taxonomy Levels:** BL2 – Understand, BL3 – Apply, BL4 – Analyse.

## **Prerequisites**

- Basic Python programming
- NumPy arrays and numerical operations
- Pandas Series and DataFrames
- Fundamentals of statistics
- Basic exploratory data analysis

## **Libraries Required**

| Library | Purpose |
|---|---|
| Matplotlib | Data visualization and graphical representation |
| NumPy | Numerical computation and array generation |
| Pandas | Data manipulation and analysis |

Install the required libraries:

```bash
pip install matplotlib numpy pandas notebook
```

## **Datasets**

The following datasets are used for practical implementation.

| Dataset | Purpose | Download |
|---|---|---|
| Car Sales Dataset | Sales, price and odometer analysis | [Download CSV](https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/car-sales.csv) |
| Heart Disease Dataset | Healthcare data visualization | [Download CSV](https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/heart-disease.csv) |

Maintain the following folder structure to execute the original notebook without changing its relative paths.

```text
Experiment_06/
├── README.md
├── notebooks/
│   └── introduction-to-matplotlib-video.ipynb
├── data/
│   ├── car-sales.csv
│   └── heart-disease.csv
└── images/
```

The `images` directory is used to save generated visualizations.

## **Topics Covered**

| Topic | Functions and Concepts |
|---|---|
| Matplotlib Fundamentals | Figure, axes and plot anatomy |
| Pyplot Approach | `plt.plot()`, `plt.show()` |
| Object-Oriented Approach | `plt.subplots()`, `fig`, `ax` |
| Line Plot | `ax.plot()` |
| Scatter Plot | `ax.scatter()` |
| Bar Chart | `ax.bar()`, `ax.barh()` |
| Histogram | `ax.hist()`, bins |
| Multiple Plots | `plt.subplots()`, shared axes |
| Pandas Visualization | `df.plot()`, `df.plot.hist()` |
| Data Preprocessing | `astype()`, `str.replace()`, `cumsum()` |
| Plot Customization | Titles, labels, legends and colours |
| Statistical Visualization | Mean reference lines using `ax.axhline()` |
| Colour Mapping | `cmap`, `legend_elements()` |
| Plot Styling | `plt.style.use()` |
| Axis Customization | `set_xlim()`, `set_ylim()` |
| Saving Figures | `fig.savefig()` |

## **Experiment Workflow**

```mermaid
flowchart TD
    A[Import Required Libraries] --> B[Load or Generate Data]
    B --> C[Data Exploration and Preprocessing]
    C --> D[Select Visualization Technique]
    D --> E[Create Figure and Axes]
    E --> F[Plot Data]
    F --> G[Customize Visualization]
    G --> H[Analyse and Interpret Results]
    H --> I[Save Generated Figures]
```

## **Visualization Techniques**

| Plot Type | Application |
|---|---|
| Line Plot | Trends and time-series analysis |
| Scatter Plot | Relationships between numerical variables |
| Bar Chart | Comparison of categorical data |
| Horizontal Bar Chart | Category-wise comparisons |
| Histogram | Frequency distribution analysis |
| Subplots | Comparison of multiple visualizations |

## **Practical Implementation**

[Open Experiment 06 – Jupyter Notebook](./notebooks/introduction-to-matplotlib-video.ipynb)

Students can execute the notebook using:

- [Jupyter Notebook](https://jupyter.org/)
- [Google Colab](https://colab.research.google.com/)

Execute all cells sequentially and analyse the generated visualizations.

## **Expected Outputs**

- Simple line plots using numerical arrays.
- Exponential and sinusoidal scatter plots.
- Vertical and horizontal bar charts.
- Histograms of normally and uniformly distributed data.
- Multiple visualizations using subplots.
- Cumulative car sales visualization.
- Car price versus odometer scatter plot.
- Heart disease dataset feature distributions.
- Age versus cholesterol visualization.
- Age versus maximum heart rate visualization.
- Customized plots with legends and statistical reference lines.
- Exported visualization images.

## **Matplotlib Compatibility**

Some older Matplotlib styles used in the original notebook may not be available in newer versions.

Replace:

```python
plt.style.use('seaborn-whitegrid')
```

With:

```python
plt.style.use('seaborn-v0_8-whitegrid')
```

Similarly, replace:

```python
plt.style.use('seaborn')
```

With:

```python
plt.style.use('seaborn-v0_8')
```

Use the following command to check available styles:

```python
print(plt.style.available)
```

For compatibility with newer Pandas versions, explicitly enable regular expressions when cleaning the Price column:

```python
car_sales["Price"] = car_sales["Price"].str.replace(
    r"[\$,.]", "", regex=True
)
```

## **Saving High-Resolution Figures**

Generated figures can be exported in PNG, PDF or SVG formats.

```python
fig.savefig(
    "../images/heart-disease-analysis.png",
    dpi=600,
    bbox_inches="tight"
)
```

High-resolution figures are useful for technical reports, research publications and project documentation.

## **Practice Exercises**

- Plot sine and cosine functions on the same figure.
- Generate a histogram of 1,000 normally distributed random values.
- Compare car prices across different manufacturers.
- Analyse the relationship between car price and odometer readings.
- Visualize cholesterol and maximum heart rate across different age groups.
- Create a dashboard containing four different plots using subplots.
- Customize plots using different colour maps and styles.
- Export visualizations at 300 DPI and 600 DPI.

## **Expected Outcome**

Students will develop practical skills in graphical data analysis, statistical visualization and effective presentation of datasets before implementing machine learning algorithms.

## **Real-World Applications**

- Exploratory data analysis
- Healthcare analytics
- Financial and sales analytics
- Industrial IoT monitoring
- Energy consumption analysis
- Machine learning result visualization
- Scientific research and technical reporting

## **References**

- [Matplotlib Official Documentation](https://matplotlib.org/stable/)
- [Matplotlib Plot Types](https://matplotlib.org/stable/plot_types/index.html)
- [Matplotlib Tutorials](https://matplotlib.org/stable/tutorials/index.html)
- [Pandas Data Visualization](https://pandas.pydata.org/docs/user_guide/visualization.html)
- [NumPy Documentation](https://numpy.org/doc/stable/)

## **Acknowledgement**

This laboratory experiment is based on educational resources developed by **Daniel Bourke** for the **Zero to Mastery (ZTM) Machine Learning and Data Science course**.

- **Original GitHub Repository:** [Zero to Mastery Machine Learning](https://github.com/mrdbourke/zero-to-mastery-ml)
- **Original Author:** [Daniel Bourke](https://github.com/mrdbourke)
- **Learning Platform:** [Zero to Mastery Academy](https://zerotomastery.io/)

The experiment documentation, learning outcomes, Bloom's Taxonomy alignment and supplementary practice exercises have been structured to support academic instruction and Outcome-Based Education (OBE).

All credit for the original notebooks, source code, datasets and illustrations belongs to their respective creators and copyright holders.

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

