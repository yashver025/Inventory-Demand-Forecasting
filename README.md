# 📦 Inventory Demand Forecasting Using Time Series (SARIMAX)

Forecasting Spare Parts Demand with Seasonal Time Series Modeling

---

## 📌 Project Overview

Maintaining the right level of **spare parts inventory** is a critical challenge for service centres. Over-stocking leads to high holding costs and locked capital, while stock-outs delay repairs, reduce customer satisfaction, and hurt revenue.

This project applies **Time Series Analysis** and **SARIMAX (Seasonal ARIMA)** to historical spare-part consumption data in order to:

* Model **weekly demand** for spare parts
* Capture **trend and seasonality** in usage
* Forecast **future demand**
* Support **data-driven inventory planning**

The analysis is implemented in a Jupyter Notebook and walks through data cleaning, feature preparation, visualization, modeling, evaluation, and forecasting.

---

## 🧩 Problem Statement

Service centres often struggle to balance **inventory cost** and **spare part availability**. Traditional rule-based approaches (like fixed reorder levels) fail to adapt to:

* Seasonal patterns in demand
* Fluctuations in service volume
* Differences between spare part and service-related line items

As a result, organizations may simultaneously experience:

* Excess inventory for slow-moving parts
* Frequent stock-outs for fast-moving parts

This project aims to build a **seasonal time-series forecasting model** using **SARIMAX** on historical spare-part demand so that:

* Future demand can be predicted more accurately
* Inventory levels can be optimized
* Stock-outs and over-stocking can both be minimized

---

## 🎯 Objectives

* Clean and preprocess raw inventory invoice data
* Separate **spare-part items** from **service-related entries**
* Aggregate demand at a **weekly** level
* Explore patterns (trend, seasonality) in spare-part demand
* Train and evaluate a **SARIMAX** model on the weekly demand series
* Forecast future demand for upcoming periods
* Visualize predictions vs actual values and interpret results

---

## 📂 Project Structure

```bash
.
├── DA_Project.ipynb                         # Main Jupyter Notebook (Inventory Demand Forecasting)
├── inventory.csv                            # Raw inventory / invoice dataset (spares + services)
└── README.md                                # Project documentation
```

> Rename files/folders as per your actual repository (e.g. `Inventory_Management_Using_Time_Series.ipynb`).

---

## 🛠️ Technologies & Libraries

* **Language:** Python
* **Data Handling:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Time Series Modeling:**

  * `statsmodels.tsa.statespace.SARIMAX`
  * `statsmodels` ACF/PACF plots
  * `pmdarima.auto_arima` (for order suggestion)
* **Metrics:** `sklearn.metrics.mean_squared_error`

---

## 🧾 Dataset Description

The dataset `inventory.csv` contains historical invoice-level data from service centres.
Key columns used in the notebook include:

* `job_card_date` → renamed to **`date`**
* `invoice_line_text` → renamed to **`spare_part`**
* `vehicle_model` and other descriptive fields

### Cleaning & Filtering

1. **Identify service-related entries**

   * Tokens like `"SERVICE"`, `"LABOUR"`, `"WORK"`, `"WELDING"`, `"ENGINE WORK"`, `"CHECK"`, `"FEES"`, etc. are flagged as **services**, not spare parts.
2. **Remove service rows**

   * Rows whose `invoice_line_text` matches service-related tokens are dropped.
3. **Rename columns**

   * `job_card_date → date`, `invoice_line_text → spare_part`
4. **Handle missing values / basic checks**

   * Null checks, shape, and preview of the cleaned dataset.

---

## 🔍 Methodology

### 1️⃣ Exploratory Data Analysis (EDA)

* Count of unique **spare parts**
* Frequency of each spare part and vehicle model
* Top spare parts by usage
* Initial time plot of demand over time

### 2️⃣ Time Series Preparation

* Convert `date` column to `datetime`

* Set `date` as the index

* Resample data **weekly**:

  ```python
  data['date'] = pd.to_datetime(data['date'], format='%d-%m-%y')
  data_indexed = data.set_index('date')
  weekly_data_indexed = data_indexed[['spare_part']].resample('W').count()
  ```

* Plot of **weekly spare-part demand**

* Optional decomposition into **trend/seasonality** using `seasonal_decompose`

### 3️⃣ Train-Test Split

* Split weekly series into **train** and **test** sets
* Example: last few weeks as test set, remaining as train

### 4️⃣ SARIMAX Modeling

* Use **ACF/PACF plots** and/or `auto_arima` to guide parameter selection

* Train a seasonal ARIMA model using `SARIMAX`, for example:

  ```python
  from statsmodels.tsa.statespace.sarimax import SARIMAX

  model = SARIMAX(
      train_data['spare_part'],
      order=(5, 1, 1),               # (p, d, q)
      seasonal_order=(1, 0, 0, 12)   # (P, D, Q, s)
  )

  results = model.fit()
  ```

* Review **model summary** and diagnostics

### 5️⃣ Forecasting & Evaluation

* Generate predictions for the test period:

  ```python
  start = len(train_data)
  end = len(train_data) + len(test_data) - 1

  predictions = results.predict(
      start=start,
      end=end,
      dynamic=False,
      typ='levels'
  )
  ```

* Compute **Mean Squared Error (MSE)**:

  ```python
  from sklearn.metrics import mean_squared_error

  error = mean_squared_error(test_data['spare_part'], predictions)
  print(f'SARIMA(5,1,1)(1,0,0,12) MSE Error: {error}')
  ```

* Plot **actual vs predicted** weekly demand

* Train final model on full data and **forecast next N weeks / months**

---

## 📈 Results & Insights

* The weekly demand series shows **clear seasonality and trend**, indicating that a seasonal model like **SARIMAX** is appropriate.
* The trained SARIMAX model achieves a **reasonably low MSE** on the test data, indicating good predictive performance.
* Forecast plots provide a visual understanding of expected future demand, which can guide:

  * Purchase planning
  * Reorder scheduling
  * Stock level decisions

---
