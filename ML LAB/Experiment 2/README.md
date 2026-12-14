# Machine Learning Laboratory (AD502)

## Experiment 02 – Introduction to NumPy and Numerical Computing

![Python](https://img.shields.io/badge/Python-3.x-blue)
![NumPy](https://img.shields.io/badge/Library-NumPy-blue)
![Pandas](https://img.shields.io/badge/Library-Pandas-purple)
![Matplotlib](https://img.shields.io/badge/Visualization-Matplotlib-orange)
![Level](https://img.shields.io/badge/Level-Beginner-green)

## **Aim**

To implement numerical computation, multidimensional array manipulation, statistical analysis and matrix operations using NumPy for machine learning applications.

## **Learning Outcomes**

After completing this experiment, students will be able to:

- Explain NumPy arrays and their attributes.
- Create and manipulate multidimensional arrays.
- Apply arithmetic, statistical and matrix operations.
- Analyse array dimensions, broadcasting and computational performance.
- Apply numerical operations to real-world problems.
- Represent digital images as multidimensional numerical arrays.

**Bloom's Taxonomy Levels:** BL2 – Understand, BL3 – Apply, BL4 – Analyse.

## **Prerequisites**

- Basic Python programming
- Lists and indexing
- Fundamentals of linear algebra
- Basic mathematical and statistical operations

## **Libraries Required**

| Library | Purpose |
|---|---|
| NumPy | Numerical computation and array operations |
| Pandas | Tabular data representation |
| Matplotlib | Data visualization and image representation |

Install the required libraries:

```bash
pip install numpy pandas matplotlib notebook
```

## **Required Resources**

No external CSV dataset is required. Numerical datasets are generated within the notebook.

Download the following images for the image processing section.

| Image | Download Link |
|---|---|
| Panda | [Download PNG](https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/images/panda.png) |
| Car | [Download PNG](https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/images/car-photo.png) |
| Dog | [Download PNG](https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/images/dog-photo.png) |

Maintain the following folder structure:

```text
Experiment_02/
├── README.md
├── introduction-to-numpy-video.ipynb
└── images/
    ├── panda.png
    ├── car-photo.png
    └── dog-photo.png
```

## **Topics Covered**

| Topic | Functions and Concepts |
|---|---|
| Array Creation | `np.array()`, `np.ones()`, `np.zeros()`, `np.arange()` |
| Array Attributes | `shape`, `ndim`, `dtype`, `size` |
| Random Number Generation | `np.random.randint()`, `np.random.rand()`, `np.random.seed()` |
| Array Selection | Indexing and slicing |
| Arithmetic Operations | Addition, subtraction, multiplication and division |
| Mathematical Operations | `np.square()`, `np.exp()`, `np.log()` |
| Statistical Analysis | `np.mean()`, `np.std()`, `np.var()`, `np.min()`, `np.max()` |
| Computational Performance | Python vs NumPy using `%timeit` |
| Array Transformation | `reshape()`, transpose, broadcasting |
| Matrix Operations | Hadamard product and dot product |
| Comparison Operations | Boolean arrays and comparison operators |
| Sorting and Searching | `np.sort()`, `np.argsort()`, `np.argmin()`, `np.argmax()` |
| Image Representation | `imread()`, image dimensions and pixel arrays |

## **Experiment Workflow**

```mermaid
flowchart TD
    A[Array Creation] --> B[Array Exploration]
    B --> C[Arithmetic and Statistical Operations]
    C --> D[Reshaping and Broadcasting]
    D --> E[Matrix Operations]
    E --> F[Comparison and Sorting]
    F --> G[Real-World Applications]
    G --> H[Image Representation]
```

## **Practical Implementation**

[Open Experiment 02 – Jupyter Notebook](./introduction-to-numpy-video.ipynb)

Students can execute the notebook using:

- [Jupyter Notebook](https://jupyter.org/)
- [Google Colab](https://colab.research.google.com/)

Execute the cells sequentially and analyse the generated outputs.

**Note:** Some cells intentionally demonstrate errors related to incompatible array dimensions and matrix multiplication. Students should understand the reasons for these errors and observe the subsequent corrections.

## **Practice Exercises**

- Create one-dimensional, two-dimensional and three-dimensional arrays.
- Generate a random matrix of size 5 × 5.
- Calculate its mean, variance and standard deviation.
- Perform element-wise multiplication and matrix multiplication.
- Compare Python and NumPy execution times.
- Calculate daily revenue for a hypothetical retail store using the dot product.
- Load an image and identify its dimensions and pixel values.

## **Expected Outcome**

Students will develop practical skills in numerical computing, multidimensional array manipulation, statistical analysis and matrix operations, forming the mathematical foundation for machine learning and deep learning algorithms.

## **Real-World Applications**

- Machine learning and deep learning
- Digital image processing
- Scientific computing
- Financial and sales analytics
- Digital signal processing
- Engineering simulations

## **References**

- [NumPy Official Documentation](https://numpy.org/doc/stable/)
- [NumPy Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)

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

