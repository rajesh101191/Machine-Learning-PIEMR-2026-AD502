# Machine Learning Laboratory (AD502)

## Experiment 01 – Data Analysis and Manipulation using Pandas

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Pandas](https://img.shields.io/badge/Library-Pandas-purple)
![Matplotlib](https://img.shields.io/badge/Visualization-Matplotlib-orange)
![Level](https://img.shields.io/badge/Level-Beginner-green)

## **Aim**

To implement data analysis, manipulation, visualization and preprocessing techniques using Python and Pandas for machine learning applications.

## **Learning Outcomes**

After completing this experiment, students will be able to:

- Explain Pandas Series and DataFrames.
- Apply data importing, exporting, indexing and filtering techniques.
- Analyse datasets using descriptive statistics and visualization.
- Handle missing values and perform data cleaning.
- Implement basic feature engineering and data transformation.

**Bloom's Taxonomy Levels:** BL2 – Understand, BL3 – Apply, BL4 – Analyse.

## **Prerequisites**

- Basic Python programming
- Lists and dictionaries
- Fundamentals of statistics

## **Libraries Required**

| Library | Purpose |
|---|---|
| Pandas | Data analysis and manipulation |
| Matplotlib | Data visualization |

Install the required libraries:

```bash
pip install pandas matplotlib notebook
```

## **Datasets**

Download the following datasets and place them in the same directory as the notebook.

| Dataset | Download Link |
|---|---|
| Car Sales Dataset | [Download CSV](https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/car-sales.csv) |
| Car Sales – Missing Data | [Download CSV](https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/car-sales-missing-data.csv) |
| Heart Disease Dataset – Practice | [Download CSV](https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/heart-disease.csv) |

## **Topics Covered**

| Topic | Functions and Concepts |
|---|---|
| Data Structures | `Series()`, `DataFrame()` |
| Import and Export | `read_csv()`, `to_csv()` |
| Data Exploration | `head()`, `tail()`, `info()`, `describe()` |
| Data Selection | `loc[]`, `iloc[]`, Boolean indexing |
| Statistical Analysis | `mean()`, `sum()`, `groupby()` |
| Data Visualization | `plot()`, `hist()` |
| Data Cleaning | `fillna()`, `dropna()`, `astype()` |
| Feature Engineering | Creating and removing columns |
| Data Transformation | `apply()`, lambda functions |
| Data Sampling | `sample()`, `reset_index()` |

## **Experiment Workflow**

```mermaid
flowchart TD
    A[Raw Dataset] --> B[Data Import]
    B --> C[Data Exploration]
    C --> D[Statistical Analysis and Visualization]
    D --> E[Data Cleaning]
    E --> F[Feature Engineering]
    F --> G[Processed Dataset]
```

## **Practical Implementation**

[Open Experiment 01 – Jupyter Notebook](./ML%20Experiment%20%201.ipynb)

Students can execute the notebook using:

- [Jupyter Notebook](https://jupyter.org/)
- [Google Colab](https://colab.research.google.com/)

Execute all cells sequentially and analyse the generated outputs.

## **Practice Exercises**

Using the Heart Disease dataset:

- Display the first and last five records.
- Identify the data types and missing values.
- Generate descriptive statistics.
- Perform conditional filtering.
- Visualize numerical attributes using histograms.
- Create a new feature using existing attributes.
- Export the processed dataset as a CSV file.

## **Expected Outcome**

Students will develop practical skills in exploring, cleaning, transforming and visualizing datasets before implementing machine learning algorithms.

## **Real-World Applications**

- Healthcare analytics
- Automotive sales analysis
- Financial data analysis
- Industrial IoT
- Energy demand analysis
- Predictive analytics

## **References**

- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Python Documentation](https://docs.python.org/3/)

## **Acknowledgement**

This experiment is based on educational resources developed by **Daniel Bourke** for the **Zero to Mastery (ZTM) Machine Learning and Data Science course**.

- **Original GitHub Repository:** [Zero to Mastery Machine Learning](https://github.com/mrdbourke/zero-to-mastery-ml)
- **Original Author:** [Daniel Bourke](https://github.com/mrdbourke)
- **Learning Platform:** [Zero to Mastery Academy](https://zerotomastery.io/)

The learning outcomes, experiment documentation and supplementary practice exercises have been structured to support academic instruction and Outcome-Based Education (OBE).

Credit for the original learning materials, source code, datasets and illustrations belongs to their respective creators.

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
