# 🏥 NovaGen Health Risk Prediction

## Overview

This project predicts whether an individual is **Healthy** or **Unhealthy (Higher Health Risk)** based on medical, physiological, and lifestyle indicators. Multiple machine learning models were trained and compared to identify the most effective approach for health risk classification.

## Objective

To develop a predictive model that assists biomedical researchers in:

* Identifying high-risk individuals
* Supporting participant selection for clinical studies
* Enabling risk-based population analysis

## Dataset Features

The dataset contains health-related attributes such as:

* Age
* BMI
* Blood Pressure
* Cholesterol
* Glucose Level
* Heart Rate
* Sleep Hours
* Exercise Hours
* Water Intake
* Stress Level
* Smoking Habit
* Alcohol Consumption
* Diet Information
* Medical History
* Physical Activity
* Allergies

### Target Variable

* **0 → Healthy**
* **1 → Unhealthy / Higher Health Risk**

## Machine Learning Models Used

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Random Forest Classifier
4. Gradient Boosting Classifier
5. Voting Classifier (Ensemble Learning)

## Data Preprocessing

* Train-Test Split
* Feature Scaling using StandardScaler
* Model Evaluation and Comparison

## Model Performance

| Model               |   Accuracy |
| ------------------- | ---------: |
| Logistic Regression |     81.15% |
| KNN                 |     88.69% |
| Gradient Boosting   |     92.57% |
| Voting Classifier   |     92.04% |
| Random Forest       | **94.45%** |

### Best Model

**Random Forest Classifier**

Performance:

* Accuracy: **94.45%**
* Recall: **96.59%**
* F1 Score: **95%**

## Workflow

1. Load and preprocess health dataset
2. Split data into training and testing sets
3. Scale numerical features
4. Train multiple classification models
5. Compare performance using:

   * Accuracy
   * Recall
   * Classification Report
   * Confusion Matrix
6. Select the best-performing model
7. Generate health risk predictions

## Project Structure

```text
NovaGen-Health-Risk-Prediction/
│
├── novagen.py
├── novagen_dataset.csv
└── README.md
```

## Results

The Random Forest model achieved the highest accuracy and recall among all evaluated models, making it the most suitable approach for identifying individuals at higher health risk.

## Author

Muhammad Aslam Shanavas

B.Tech Computer Science and Engineering
Albertian Institute of Science and Technology (AISAT)
