# House-Price-Prediction
# 🏠 House Price Prediction (Machine Learning Project)

## 📌 Overview

This project builds a **regression model** to predict house prices using housing dataset features such as area, bedrooms, location, and other attributes.

The focus is on:

* Feature engineering
* Data preprocessing
* Model comparison
* Performance evaluation

---

## 📂 Dataset

Dataset used:
👉 https://www.kaggle.com/datasets/bhanupratapbiswas/house-price-prediction

The dataset contains:

* 4600 rows and 18 columns
* Numerical and categorical features
* No missing values

---

## ⚙️ Project Workflow

### 🔹 1. Data Preprocessing

* Removed irrelevant columns (`street`, `country`)
* Converted `date` into `year` and `month`
* Created new feature: `is_renovated`
* Applied **log transformation** on target (`price`)
* One-hot encoded categorical variables (`city`, `statezip`)

---

### 🔹 2. Feature Engineering

* Extracted time-based features
* Converted renovation info into binary
* Reduced noise from high-cardinality columns

---

### 🔹 3. Models Used

* Linear Regression
* Random Forest Regressor
* Gradient Boosting Regressor

---

### 🔹 4. Evaluation Metrics

* RMSE (Root Mean Squared Error)
* MAE (Mean Absolute Error)

---

### 🔹 5. Results

* Ensemble models performed better than Linear Regression
* Random Forest / Gradient Boosting gave lowest error
* Residual analysis showed mostly random distribution

---

## 📊 Visualizations

* Price distribution
* Correlation heatmap
* Residual plots
* Feature importance (Random Forest)

---

## 💾 Model Saving

The trained model is saved as:

```
house_price_model.pkl
```

---

## 🔮 How to Run Prediction

```python
import joblib
import numpy as np

# load model
model = joblib.load("house_price_model.pkl")

# sample input (use same format as training data)
sample = X_test.iloc[0:1]

# predict
prediction = model.predict(sample)

# reverse log transformation
print(np.expm1(prediction))
```

---

## ▶️ How to Run the Project

1. Clone repository:

```
git clone https://github.com/your-username/house-price-prediction.git
```

2. Install dependencies:

```
pip install -r requirements.txt
```

3. Run notebook:

```
jupyter notebook
```

---

## 📁 Project Structure

```
├── data/
│   └── housing.csv
├── notebook.ipynb
├── house_price_model.pkl
├── requirements.txt
└── README.md
```

---

## 🧠 Conclusion

* Feature engineering significantly improves performance
* Ensemble models outperform linear models
* Proper preprocessing is critical for real-world ML tasks

---

## 🚀 Future Improvements

* Hyperparameter tuning (GridSearchCV)
* Use advanced models (XGBoost, LightGBM)
* Deploy model using Flask/Streamlit

---

## 👨‍💻 Author

Your Name
Khushi Gupta
