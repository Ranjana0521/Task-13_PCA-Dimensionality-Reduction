##  PCA-Based Dimensionality Reduction on Digits Dataset

### 📌 Project Overview

This project demonstrates how **Principal Component Analysis (PCA)** can be used to reduce the dimensionality of image data while preserving most of the important information. The reduced dataset is then used to train a **Logistic Regression** model and compared against the original dataset.

---

###  Dataset

*  Scikit-learn Digits dataset
* Images are flattened into feature vectors before processing.

---

###  Tools & Libraries

* Python
* Scikit-learn
* Matplotlib

---

###  Steps Performed

###  Load dataset and flatten images

The Digits dataset contains images of handwritten numbers.
Machine learning models cannot work directly with images, so each image is **flattened** into a single row of numbers (features).
For example, an 8×8 image becomes **64 numerical values**.

###  Scale features using StandardScaler

Different pixel values have different ranges.
PCA works based on **variance**, so features must be on the same scale.

`StandardScaler`:

* Converts data to mean = 0
* Variance = 1

###  Apply PCA with different component counts

PCA reduces the number of features while keeping important information.
You tried PCA with **2, 10, 30, and 50 components** to see:

* How much information is retained
* How dimensionality affects performance

###  Track explained variance ratio

Explained variance ratio tells:

> “How much information (variance) is kept after PCA”

For each PCA setting, you checked how much variance is preserved.

###  Plot cumulative explained variance

A cumulative variance plot shows:

* X-axis → Number of PCA components
* Y-axis → Total variance retained

From the plot, you observed that **around 30 components retain ~95% variance**.

###  Transform original dataset into reduced dataset

Using the chosen number of components (30), PCA **projects the original data** into a new lower-dimensional space.

* Before: 64 features
* After: 30 features

###  Train Logistic Regression on reduced dataset

Trained a **Logistic Regression** classifier using the reduced dataset.

* Simple
* Fast
* Works well for multi-class classification like digits (0–9)

###  Compare accuracy (Original vs Reduced)

Trained another Logistic Regression model on the **original dataset** and compared results.
✔ Original accuracy ≈ **97.2%**
✔ PCA reduced accuracy ≈ **95.8%**

###  Visualize PCA 2D scatter plot

Applied PCA with **2 components** and plotted the data.

---

### Conclusion

PCA is an effective dimensionality reduction technique that improves computational efficiency while maintaining strong classification performance, making it suitable for image-based machine learning tasks.
