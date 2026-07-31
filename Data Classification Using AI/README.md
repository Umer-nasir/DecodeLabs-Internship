# Data Classification Using AI

## Project Overview
This project implements a K-Nearest Neighbors (KNN) classifier to perform data classification on the famous Iris dataset. It demonstrates fundamental machine learning concepts including data preprocessing, model training, evaluation, and hyperparameter tuning.

**Part of:** DecodeLabs Internship Program  
**Project:** Project 2 - Data Classification Using AI  
**Author:** Umer Nasir  
**Date:** July 2026

---

## 📋 Project Description

This project builds a machine learning classifier using the K-Nearest Neighbors algorithm to classify iris flowers into three species:
- **Setosa**
- **Versicolor**
- **Virginica**

The classification is based on four flower measurements:
- Sepal length
- Sepal width
- Petal length
- Petal width

---

## 🎯 Key Features

- **Data Preprocessing:** Feature scaling using StandardScaler for normalized inputs
- **Train-Test Split:** 80/20 split with shuffling for robust evaluation
- **Model Training:** KNN classifier implementation with scikit-learn
- **Model Evaluation:** Comprehensive metrics including confusion matrix and F1 score
- **Hyperparameter Tuning:** K-value optimization to find the best performing model
- **Visualization:** Confusion matrix and error rate plots for better understanding

---

## 🛠️ Technologies Used

- **Python 3.x**
- **NumPy** - Numerical computations
- **Matplotlib** - Data visualization
- **scikit-learn** - Machine learning algorithms and tools

---

## 📦 Installation

1. Clone this repository:
```bash
git clone https://github.com/Umer-nasir/DecodeLabs-Internship.git
cd "DecodeLabs-Internship/Data Classification Using AI"
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

Run the classification script:
```bash
python iris_knn_classifier.py
```

### Output:
The script will:
1. Load and display the Iris dataset information
2. Train the KNN model with k=5
3. Display evaluation metrics (confusion matrix, F1 score, classification report)
4. Generate two visualization files:
   - `confusion_matrix.png` - Visual representation of model predictions
   - `k_tuning.png` - Error rate vs K value graph for hyperparameter tuning

---

## 📊 Results

### Model Performance (k=5):
- **Training samples:** 120
- **Testing samples:** 30
- **F1 Score (macro):** High classification accuracy across all classes

### Hyperparameter Tuning:
The project includes K-value optimization (k=1 to k=20) to identify the optimal number of neighbors that minimizes classification error.

---

## 📁 Project Structure

```
Data Classification/
│
├── iris_knn_classifier.py    # Main classification script
├── requirements.txt           # Python dependencies
├── confusion_matrix.png       # Generated confusion matrix visualization
├── k_tuning.png              # Generated K-value tuning graph
└── README.md                 # Project documentation
```

---

## 🧠 Key Concepts Learned

1. **Feature Scaling (Gatekeeper Rule):** Standardizing features to ensure fair distance calculations in KNN
2. **Train-Test Split:** Proper data splitting for unbiased model evaluation
3. **KNN Algorithm:** Understanding distance-based classification
4. **Model Evaluation:** Using multiple metrics (confusion matrix, F1 score) instead of relying solely on accuracy
5. **Hyperparameter Tuning:** Finding the optimal K value using the "elbow method"

---

## 🔍 How KNN Works

K-Nearest Neighbors is a distance-based algorithm that:
1. Calculates the distance between a test sample and all training samples
2. Identifies the K nearest neighbors
3. Assigns the class based on majority voting among the K neighbors

The choice of K is critical:
- **Small K:** More sensitive to noise, potential overfitting
- **Large K:** Smoother decision boundaries, potential underfitting

---

## 📈 Future Improvements

- [ ] Experiment with different distance metrics (Manhattan, Minkowski)
- [ ] Compare KNN with other classifiers (Decision Trees, SVM, Random Forest)
- [ ] Cross-validation for more robust evaluation
- [ ] Feature importance analysis
- [ ] Deploy as a web application

---

## 📝 License

This project is part of the DecodeLabs Internship program and is intended for educational purposes.

---

## 👤 Contact

**Umer Nasir**  
GitHub: [@Umer-nasir](https://github.com/Umer-nasir)

---

## 🙏 Acknowledgments

- **DecodeLabs** for the internship opportunity
- **scikit-learn** for providing excellent machine learning tools
- **UCI Machine Learning Repository** for the Iris dataset
