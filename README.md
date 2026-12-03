# Explainable Machine Learning for Flood Risk Prediction

### Using Multi-Source Meteorological, Geospatial and Satellite Data

## 1. Project Overview

This project focuses on predicting flood risk using Machine Learning by integrating meteorological, geospatial and satellite-derived data.

The aim is to identify potential flood conditions using factors such as rainfall, soil moisture, vegetation, elevation, slope, land use and distance to persistent water bodies.

A Random Forest classification model is developed, and SHAP (SHapley Additive exPlanations) is used to understand the factors influencing model predictions.

An interactive Streamlit application is also developed to demonstrate flood prediction and district-level risk analysis.

## 2. Project Objectives

- Integrate multiple meteorological, geospatial and satellite datasets.
- Perform data cleaning, preprocessing and exploratory data analysis.
- Develop a Machine Learning model for flood risk prediction.
- Evaluate model performance using classification metrics.
- Apply Explainable AI using SHAP.
- Develop an interactive application for flood prediction and district-level risk analysis.

## 3. Datasets Used

The project combines data from multiple sources:

| Dataset | Source |
|---|---|
| Rainfall | CHIRPS |
| Soil Moisture | NASA SMAP |
| Elevation and Slope | SRTM |
| Land Use / Land Cover | Esri Global Land Use |
| Vegetation Index (NDVI) | MODIS |
| Persistent Water Bodies | JRC Global Surface Water |

## 4. Technologies and Libraries

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Folium
- **Explainable AI:** SHAP
- **Web Application:** Streamlit
- **Geospatial Processing:** GeoJSON, Shapely

## 5. Methodology

The project follows these major steps:

1. Data Collection – Collecting meteorological, satellite and geospatial datasets.
2. Data Integration – Combining multiple datasets using district and date information.
3. Data Preprocessing – Handling missing values, cleaning and preparing features.
4. Exploratory Data Analysis – Understanding rainfall patterns, soil moisture and other flood-related factors.
5. Model Development – Training a Random Forest classification model.
6. Model Evaluation – Evaluating predictions using accuracy, precision, recall, F1-score and ROC-AUC.
7. Model Explainability – Applying SHAP to understand feature contributions.
8. Application Development – Building an interactive Streamlit application.

## 6. Machine Learning Model

**Algorithm:** Random Forest Classifier

**Model Configuration:**
- Number of trees: 100
- Maximum depth: None
- Minimum samples per leaf: 5
- Classification threshold: 0.43

The model uses meteorological, geospatial and derived features to predict flood and non-flood conditions.

## 7. Model Performance

The final model was evaluated on the 2023 test dataset.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 68.85% |
| Balanced Accuracy | 69.22% |
| Precision | 61.01% |
| Recall | 71.50% |
| F1-score | 65.84% |
| ROC-AUC | 75.35% |
| PR-AUC | 66.46% |

These results represent the performance of the model on the held-out 2023 test data.

## 8. Explainable AI Using SHAP

SHAP is used to understand how different input features influence the model's predictions.

The analysis highlights important flood-related variables, including:

- Soil Moisture
- 30-day Rainfall Anomaly
- 7-day Rainfall Ratio
- 1-day Rainfall
- 7-day Rainfall Anomaly

SHAP helps make the model's predictions more interpretable by explaining the contribution of individual features.

### SHAP Feature Importance

![Mean Absolute SHAP Values](Mean%20absolute%20SHAP%20value.png)

### SHAP Summary Plot

![SHAP Summary Plot](SHAP%20summary%20%28beeswarm%29%20plot.png)

## 9. Streamlit Application

The project includes an interactive web application with two main pages.

**Page 1 – Predict Flood Risk**
- Select a district and sample date.
- Automatically load the required input features.
- View flood probability and prediction.
- Explore the sample location on a map.

**Page 2 – Flood Risk Map**
- Explore the 2023 district-level flood risk map.
- View average flood probability.
- Check district risk categories and rankings.
- Explore the district ranking table.

### Application Screenshots

**Home / Prediction Application**

![Flood Risk Prediction Application](Page%201.png)

**District Risk Analysis**

![District Risk Analysis](Page%202.png)

## 10. Risk Classification

The application uses the following descriptive risk categories:

| Risk Category | Probability Range |
|---|---|
| Low | Below 0.33 |
| Medium | 0.33 to below 0.66 |
| High | 0.66 and above |

The model uses a classification threshold of 0.43 to determine flood or non-flood predictions. Risk categories are descriptive bands and are not calibrated probability levels.

## 11. Project Structure

```text
Flood-Risk-Prediction-Using-ML/
│
├── app.py
├── README.md
├── requirements.txt
├── Final_RF_Flood_Model.joblib
├── Flood_2017_23_Cleaned_V2.csv
├── Flood_Probability_Risk_2023.csv
├── Final_District_Risk_Ranking_2023.csv
├── districts_simplified.geojson
├── Page 1.png
├── Page 2.png
├── Mean absolute SHAP value.png
└── SHAP summary (beeswarm) plot.png
```

## 12. How to Run the Project

**Step 1: Clone the repository**

```bash
git clone https://github.com/SharvariKulkarniDSAI/Flood-Risk-Prediction-Using-ML.git
```

**Step 2: Open the project folder**

```bash
cd Flood-Risk-Prediction-Using-ML
```

**Step 3: Create a virtual environment**

```bash
py -3.11 -m venv .venv
```

**Step 4: Activate the environment**

```bash
.venv\Scripts\activate
```

**Step 5: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 6: Run the application**

```bash
streamlit run app.py
```

## 13. Future Scope

- Incorporate additional real-time meteorological data.
- Explore more advanced Machine Learning algorithms.
- Improve prediction accuracy through further experimentation.
- Extend the analysis to additional geographical regions.
- Develop an online deployment of the application.

## 14. Conclusion

This project demonstrates how Machine Learning, geospatial analysis and Explainable AI can be combined to develop a flood risk prediction system.

It provides an interactive way to explore flood predictions and district-level risk patterns while making model behaviour more understandable through SHAP explanations.

---

**Developed as part of MSc Data Science and AI project work.**

## Author

**Sharvari Kulkarni**

MSc Data Science and AI

GitHub: [SharvariKulkarniDSAI](https://github.com/SharvariKulkarniDSAI)
