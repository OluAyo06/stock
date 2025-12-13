---

# 📈 **Stock Price Analysis & Prediction – Dangote Cement**

## 📌 **Project Overview**

This project focuses on the **analysis and prediction of stock market behavior**, using **Dangote Cement stock data** as a case study. The notebook explores historical stock prices, trading volumes, turnover, and percentage changes to understand market trends and build predictive models.

The goal is to ;

* Understand **stock price movements**
* Identify **key performance indicators**
* Build and evaluate **machine learning models**
* Improve prediction accuracy using **scaling techniques**

---

# 🏢 **About Dangote Cement**

Dangote Cement is a subsidiary of the Dangote Group and one of the largest cement manufacturers in Africa. Due to its high market capitalization and trading volume, it serves as a strong example for stock price behavior and predictive analysis.

---

# 📂 **1. Importation of Libraries**

Essential Python libraries are imported for data handling, visualization, and modeling:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LinearRegression
```

### ✔️ Purpose

These libraries support:

* Data manipulation
* Statistical analysis
* Visualization
* Model training and evaluation

---

# 🔍 **2. Exploration of the Dataset**

```python
df.head()
df.info()
df.describe()
```

### ✔️ Observations

* Dataset contains stock-related variables such as:

  * Open Price
  * High Price
  * Low Price
  * Last Traded Price (LTP)
  * Volume
  * Turnover
  * Percentage Change
* No severe missing-value issues
* Prices vary significantly across trading days

---

# 📊 **3. Univariate Visualization**

### Distribution of Percentage Change

```python
sns.histplot(df['CHNG'], kde=True)
```

### ✔️ Interpretation

* The distribution shows **sharp spikes**, indicating sudden market changes
* High volatility suggests **market sensitivity to news and demand**

---

# 📈 **4. Bivariate Visualization**

```python
sns.scatterplot(x='Volume', y='LTP', data=df)
```

### ✔️ Interpretation

* Higher trading volume often aligns with strong price movement
* Some stocks outperform others based on volume and stability
* Symbol column helps identify the **best-performing stocks**

---

# 💰 **5. Stock Prices Analysis**

### Observation

* LTP values appear **more stable** than High prices
* High prices fluctuate more due to speculative trading
* LTP is a stronger candidate for prediction

---

# 🔄 **6. Volume and Turnover Analysis**

```python
sns.lineplot(x='Date', y='Volume', data=df)
```

### ✔️ Interpretation

* Volume reflects the number of shares traded daily
* Increased volume usually signals **high investor interest**
* Turnover correlates strongly with volume

---

# 📉 **7. Percentage Change Analysis**

```python
sns.lineplot(x='Date', y='CHNG', data=df)
```

### ✔️ Interpretation

* Stock performance trends are clearer **over long periods**
* Short-term (monthly) analysis is less reliable

---

# 📆 **8. Weekly Stock Value Analysis**

### Observation

* Stocks like **NTPC and HCLTECH** recorded the lowest weekly prices
* Others showed steady price growth
* Weekly aggregation reduces noise in daily fluctuations

---

# 🔥 **9. Correlation Heat Map**

```python
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
```

### ✔️ Interpretation

* **LTP** shows strong correlation with:

  * Open Price
  * High Price
  * Low Price
* Volume has weaker correlation with price
* LTP is selected as the **target variable**

---

# 🤖 **10. Modeling**

### Train-Test Split

```python
X = df.drop('LTP', axis=1)
y = df['LTP']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
```

### Model Used

```python
model = LinearRegression()
model.fit(X_train, y_train)
```

---

# 📏 **11. Model Evaluation**

```python
y_pred = model.predict(X_test)

MAE = mean_absolute_error(y_test, y_pred)
RMSE = mean_squared_error(y_test, y_pred, squared=False)
R2 = r2_score(y_test, y_pred)
```

### ✔️ Result

* High **R² score**, indicating strong predictive power
* MAE and RMSE used because they are better suited for stock prediction

---

# 🔧 **12. Improving the Model**

### Standard Scaler

```python
scaler = StandardScaler()
```

### ✔️ Observation

* Scaling did not significantly improve performance
* Initial model performed better

---

# 🛡 **13. Using Robust Scaler**

```python
scaler = RobustScaler()
```

### ✔️ Final Results

* **Mean Squared Error:** `0.3279`
* **R-squared:** `0.9993`

### ✔️ Interpretation

* RobustScaler handles outliers better
* Model becomes extremely stable and accurate
* Best-performing version of the model

---

# 🏆 **Final Conclusion**

* LTP is the most reliable stock price indicator
* Scaling impacts model performance significantly
* RobustScaler outperformed StandardScaler
* Linear Regression achieved near-perfect performance
* The model is suitable for **real-world stock trend prediction**

---

# 🛠 **Tools & Technologies**

* Python
* Pandas, NumPy
* Matplotlib, Seaborn
* Scikit-learn
* Jupyter Notebook

---

# 📌 **Future Improvements**

* Add time-series models (ARIMA, LSTM)
* Introduce external market indicators
* Apply cross-validation
* Deploy as a real-time stock analysis tool

---

