Customer Churn Prediction Using Machine Learning
This project builds a complete end-to-end machine learning pipeline for predicting customer churn using the Telco Customer Churn Dataset. It includes data cleaning, EDA, preprocessing, model training, hyperparameter tuning, and deployment using saved pickle files.

Objective

The goal of this project is to accurately predict whether a customer will churn or not, enabling companies to:

-Improve retention strategies
-Identify at-risk customers
-Reduce revenue loss
-Optimize marketing efforts

Technologies Used

Python
Pandas / NumPy
Matplotlib / Seaborn
scikit-learn
XGBoost
Imbalanced-learn (SMOTE)
Pickle (model serialization)

Dataset
The project uses the Telco Customer Churn Dataset, containing information about customer demographics, services used, billing, and churn status.

Target variable:
Churn → Yes / No

After preprocessing:
Churn → 1 (Churned), 0 (Stayed)

Workflow Summary
1️⃣ Data Loading
The dataset is loaded from CSV using Pandas.
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
2️⃣ Data Cleaning
✔ Removed unnecessary identifier (customerID)
✔ Detected and cleaned whitespace-based missing values
✔ Converted incorrect string numeric fields
Example:
df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'].replace(r'^\s*$', pd.NA, regex=True),
    errors='coerce'
).fillna(0.0)
3️⃣ Exploratory Data Analysis (EDA)
Histograms
Boxplots
Countplots using hue='Churn'
Correlation heatmaps
This helps understand feature distributions and churn patterns.
4️⃣ Encoding Categorical Variables
All object-type columns were encoded using LabelEncoder:

le = LabelEncoder()
df[column] = le.fit_transform(df[column])
All encoders are saved into encoders.pkl for model deployment.

5️⃣ Scaling Numerical Features

Numeric features are standardized using StandardScaler:
scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
Saved as scaler.pkl.

6️⃣ Handling Imbalanced Data (SMOTE)
Churn dataset is unbalanced.
SMOTE synthetically oversamples minority class (Churn = 1):
smote = SMOTE(random_state=42)
x_train_smote, y_train_smote = smote.fit_resample(x_train, y_train)

7️⃣ Model Training

Two models were trained:

Random Forest Classifier

XGBoost Classifier

Both models used GridSearchCV for hyperparameter tuning.

Example:

grid = GridSearchCV(
    estimator=model,
    param_grid=hyperparameters[model_name],
    cv=5,
    scoring='accuracy'
)

The best model (Random Forest) was saved as:

pickle.dump(best_model['random_forest'], open("best_model.pkl", "wb"))

8️⃣ Model Evaluation

Metrics used:

Accuracy

ROC-AUC Score

Confusion Matrix

Classification Report

9️⃣ Model Deployment (Prediction Function)

A fully reusable prediction function was created:

✔ Accepts raw input dictionary
✔ Uses saved encoders & scaler
✔ Returns prediction + probability
prediction = loaded_model.predict(input_df)[0]
probability = loaded_model.predict_proba(input_df)[:, 1]


Output example:

Prediction: Churn
Probability: 0.82

🔮 Prediction Example
example_input = {
    'gender':'Female',
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'Dependents': 'No',
    'tenure' : 1,
    'PhoneService': 'No',
    'MultipleLines': 'No phone service',
    'InternetService': 'DSL',
    'OnlineSecurity': 'No',
    'OnlineBackup': 'Yes',
    'DeviceProtection': 'No',
    'TechSupport':'No',
    'StreamingTV': 'No',
    'StreamingMovies': 'No',
    'Contract': 'Month-to-month',
    'PaperlessBilling':'Yes',
    'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 29.85,
    'TotalCharges' : 29.85
}


Running:

make_prediction(example_input)

🗂️ Files Generated
File	Purpose
best_model.pkl	Final Random Forest model
encoders.pkl	Label encoders for categorical columns
scaler.pkl	Standard scaler for numerical columns

These files make the model deployable without retraining.

🚀 Future Improvements

Add a Streamlit or Flask web app for real-time prediction

Include SHAP values for model explainability

Deploy using Docker

API service for churn prediction

👨‍💻 Author
Dami (Mance)
Data Analyst & ML/AI Engineer
