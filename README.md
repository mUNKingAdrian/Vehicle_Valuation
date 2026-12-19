# Vehicle Price Prediction — Regression Model Comparison
*A Machine Learning Project Using Lasso, Linear Regression, and Ridge Regression*

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange.svg)
![Jupyter Notebook](https://img.shields.io/badge/Notebook-Jupyter-red.svg)
![Plotly](https://img.shields.io/badge/Viz-Plotly-lightgrey.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📘 Overview

This project predicts used vehicle prices and analyzes which features most strongly drive price using three regression models:

- **Lasso Regression (L1)** – feature selection and sparsity  
- **Linear Regression (OLS)** – baseline interpretability  
- **Ridge Regression (L2)** – stabilizes coefficients and handles multicollinearity  

All analysis is performed in the [vehicle valuation notebook](Code/prompt_II.ipynb):

```text
Code/prompt_II.ipynb
```

The dataset includes:

- Vehicle attributes: model, manufacturer, type, drive, cylinders, fuel, transmission, condition, paint color  
- Numeric variables: year, odometer, and others from the source dataset  

---

## ⚙️ Modeling Approach

A unified scikit-learn `Pipeline` was used for all models:

```python
Pipeline([
    ('preprocessor', ColumnTransformer(...)),
    ('regressor', <model>)  # Lasso / LinearRegression / Ridge
])
```

**Preprocessing steps:**

- One-hot encoding of categorical features  
- Scaling of numeric features (where appropriate)  
- Missing-value handling  
- Extraction of transformed feature names for coefficient analysis  

This ensures identical preprocessing for each model and prevents data leakage.

---

## 🧮 Models Evaluated

### 1️⃣ Lasso Regression
- Uses **L1 regularization**  
- Shrinks small coefficients to exactly zero  
- Acts as an automatic feature selector  
- Primary model for **feature importance** in this project  

### 2️⃣ Linear Regression
- Ordinary Least Squares baseline  
- No regularization  
- Keeps all features but can be unstable with many one-hot encodings  

### 3️⃣ Ridge Regression
- Uses **L2 regularization**  
- Shrinks coefficients but rarely to zero  
- More stable than OLS in the presence of collinearity  

---

## 🏆 Key Findings (High Level)

Across all three models, consistent patterns emerge:

- **Vehicle model** is the single strongest predictor of price  
- **Heavy-duty trucks, diesel engines, and high cylinder counts** are associated with higher prices  
- **Sedans, 4-cylinder engines, FWD, and gasoline fuel** are associated with lower prices  
- Missing attributes (condition, paint color) tend to reduce predicted price  

From the Lasso model, several specific models (e.g., heavy-duty Freightliner trucks, classic muscle cars, and performance imports) showed very large positive coefficients, reflecting high valuations in the dataset.

---

## 📊 Signed Coefficient Visualization (Lasso)

The project includes a **signed Plotly bar chart** showing the most influential features from the Lasso model:

```python
fig = px.bar(
    coef_df.head(25).sort_values('coef'),
    x='coef',
    y='feature',
    orientation='h',
    color='coef',
    color_continuous_scale='RdBu',
    title='Top 25 Predictors of Car Price (Signed Lasso Coefficients)',
    labels={'coef': 'Coefficient', 'feature': 'Feature'},
    text='coef'
)

fig.update_traces(texttemplate='%{text:.0f}', textposition='outside')

fig.update_layout(
    xaxis_title='Effect on Price (Relative to Baseline)',
    yaxis_title='Feature',
    coloraxis_colorbar=dict(title='Coefficient'),
    margin=dict(l=260, r=40, t=60, b=40)
)

fig.show()
```

Exported versions of this plot can be saved to the `visuals/` directory as PNG for use in the README or reports.

---

## 📂 Repository Structure

A suggested structure for this project:

```text
Vehicle_Valuation/
│
├── README.md
├── requirements.txt
|
│
├── Code/
│   └── prompt_II.ipynb
│
├── data/
│   └── vehicles.csv          
│
|
│
└── visuals/
    └── lasso_signed_coefficients.png
```


---

## 🛠 Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/mUNKingAdrian/Vehicle_Valuation.git
cd Vehicle_Valuation
pip install -r requirements.txt
```

---

## ▶️ How to Run

1. Launch Jupyter:

   ```bash
   jupyter notebook
   ```

2. Open the notebook:

   ```text
   Code/prompt_II.ipynb
   ```

3. Run all cells to:

   - Load and preprocess the data  
   - Train Lasso, Linear Regression, and Ridge models  
   - Generate evaluation metrics  
   - Plot signed Lasso coefficients with Plotly  

---

## 📈 Model Comparison (Conceptual)

| Model              | Strengths                             | Weaknesses                                   |
|--------------------|----------------------------------------|----------------------------------------------|
| Lasso              | Feature selection, sparse, interpretable | May drop correlated but relevant features   |
| Linear Regression  | Simple, baseline interpretability     | Unstable with many correlated/dummy features |
| Ridge              | Stabilizes coefficients, reduces variance | Harder to interpret due to coefficient shrinkage |

---

## 🚀 Future Improvements

- Add **Elastic Net** to blend L1 and L2 regularization  
- Use **SHAP values** for model-agnostic interpretability  
- Apply **target encoding** to high-cardinality features like model and manufacturer  
- Group or collapse **rare vehicle models** to reduce noise  
- Deploy a **Streamlit** or **FastAPI** app for interactive price prediction  

---

## 🧑‍💻 Author

**Adrian King**  

Feel free to fork this repository, open issues, or submit pull requests for enhancements.

---

