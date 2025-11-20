import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 


plt.style.use("fivethirtyeight")


df = pd.read_csv(r"C:\Users\USER\Desktop\My Project\prediction\Scripts\WA_Fn-UseC_-Telco-Customer-Churn.csv")



#Exploratory Data Analysis

#print(df.head())
# print(df.info())
 #drop customerID and keep the change
df = df.drop(columns=['customerID'])

#print(df.head())
#print(df.columns)
#print(df['gender'].value_counts())
#print(df['SeniorCitizen'].value_counts())

for col in df.columns:
    if col not in ['tenure', 'MonthlyCharges', 'TotalCharges']:
        print(col, df[col].unique())
        #print("---------------------")
        
# show counts of missing values per column
#print(df.isnull().sum())

for col in ['tenure', 'MonthlyCharges', 'TotalCharges']:
    # count cells that are empty or only whitespace
    n_empty = df[col].astype(str).str.strip().eq('').sum()
    print(col, n_empty)
   # print('---------------')
    
# Safely convert TotalCharges to numeric:
#  - treat empty/whitespace as NaN, coerce non-numeric to NaN, then fill with 0.0
df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'].replace(r'^\s*$', pd.NA, regex=True),
    errors='coerce'
).fillna(0.0)

#print(df['TotalCharges'].dtype)


#print(df.describe())


def plot_distribution(df, column_name):
    """Plot a histogram with KDE and a boxplot for a numeric column.

    - Ignores NaNs when plotting.
    - Shows mean and median as vertical lines.
    """
    # Ensure we operate on numeric data where possible
    series = pd.to_numeric(df[column_name], errors='coerce')

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    sns.histplot(series.dropna(), kde=True)
    plt.title(f'Distribution of {column_name}')

    col_mean = series.mean()
    col_median = series.median()
    plt.axvline(col_mean, color='blue', linestyle='--', label='mean')
    plt.axvline(col_median, color='red', linestyle='--', label='median')
    plt.legend()

    plt.subplot(1, 2, 2)
    sns.boxplot(y=series.dropna())
    plt.title(f"Boxplot of {column_name}")
    plt.tight_layout()
    plt.show()

#plot_distribution(df, 'tenure')
#plot_distribution(df, 'MonthlyCharges')
#plot_distribution(df, 'TotalCharges')
#plt.figure(figsize=(8, 4))
#sns.heatmap(df[['tenure', 'MonthlyCharges', 'TotalCharges']].corr(), annot=True, cmap='coolwarm', fmt=".2f")
#plt.title('Correlation Matrix')
#plt.show()









 
categoric_cols = df.select_dtypes(include=['object']).columns.tolist() + ['SeniorCitizen']
for col in categoric_cols:
    plt.figure(figsize=(6, 4))
    sns.countplot(data = df, x =col, hue ='Churn')
    plt.title(f'{col} Distribution by Churn')
  #  plt.show()

df['Churn'] = df['Churn'].replace({'Yes': 1, 'No': 0})
print(df['Churn'].value_counts())


object_column= df.select_dtypes(include=['object']).columns
print(object_column)




from sklearn.preprocessing import LabelEncoder

encoders = {}

for column in object_column:
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])
    encoders[column] = le
print(encoders)


with open('encoders.pkl', 'wb') as f:
    pickle.dump (encoders, f) 
    

from sklearn.preprocessing import StandardScaler

numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
print(df.head())



from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score



x = df.drop(columns=['Churn'])
y = df['Churn']

#x_train,x_test, y_train, y_test = train_test_split (x, y, test_size=0.2 random_state=42)
# CORRECT
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

smote = SMOTE(random_state =42)

x_train_smote, y_train_smote = smote.fit_resample(x_train, y_train)

print(y_train)



    
models = {
    'random_forest': RandomForestClassifier(random_state=42),
    'xgboost': XGBClassifier(random_state=42)
}

hyperparameters = {
    'random_forest' : {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, None]
    },
    'xgboost': {
        'learning_rate': [0.01, 0.1, 0.2], # Changed {} to []
        'max_depth': [3, 5, 7]
    }
}

best_model = {}

for model_name, model in models.items():
    print(f'Tunning {model_name}......')
    # Use .lower() for robustness, assuming keys in models and hyperparameters are consistent (e.g., all lowercase)
    grid = GridSearchCV(estimator=model, param_grid=hyperparameters[model_name.lower()], cv=5, scoring='accuracy') 
    grid.fit(x_train_smote, y_train_smote)
    best_model[model_name]=grid.best_estimator_
    print(f'Best parameter for {model_name}: {grid.best_params_}')
    print(f'Best Accuracy for {model_name}: {grid.best_score_:.2f}\n')
    
    
    
with open('best_model.pkl', 'wb') as f:
    pickle.dump(best_model['random_forest'], f)
    
with open('scaler.pkl','wb') as f:
    pickle.dump(scaler,f)
    
    
y_test_pred = best_model['random_forest'].predict(x_test)
y_test_prob= best_model['random_forest'].predict_proba(x_test)[:,1]


print (y_test_pred)
print(y_test_prob)

print(f'Accuracy :', accuracy_score(y_test, y_test_pred))
print(f'ROC - AUC Score:', roc_auc_score(y_test, y_test_pred))
print(f'Confusion Matrix :  \n', confusion_matrix(y_test, y_test_pred))
print(f'Classification:  \n', classification_report(y_test, y_test_pred))

#with open(f'best_model.pkl', 'rb') as f:
 # loaded_model = pickle.load(f)
  #with open('encoders.pkl', 'rb') as f:
   #   encoders_dict = pickle.load(f)
  #with open('scaler.pkl', 'rb') as f:
   #   scaler_data = pickle.load(f)
      


#def make_prediction(input_data):
    
 #   input_df = pd.DataFrame([input_data]) 
    
    
  #  categorical_cols = input_df.select_dtypes(include=['object']).columns.tolist() 
    
  
   # numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

    #for col in categorical_cols:
      
     #   input_df[col] = encoders.transform(input_df[[col]]) 

    
    #input_df[numerical_cols] = scaler_data.transform(input_df[numerical_cols])

    
    #probability = loaded_model.predict_proba(input_df)[:, 1]
    
    # Predict the class (0 or 1)
    #prediction = loaded_model.predict(input_df)[0]
    
    # Return the result as text and probability
    #return "Churn" if prediction == 1 else "No Churn", probability[0]
#example_input ={
 #   'gender':'Female',
  #  'SeniorCitizen': 0,
   # 'Partner': 'Yes',
    #'Dependents': 'No',
    #'tenure' : 1,
    #'PhoneService': 'No',
    #'MultipleLines': 'No phone service',
    #'InternetService': 'DSL',
    #'OnlineSecurity': 'No',
    #'OnlineBackup': 'Yes',
    #'DeviceProtection': 'No',
    #'TechSupport':'No',
    #'StreamingTV': 'No',
    #'StreamingMovies': 'No',
    #'Contract': 'Month-to-month',
    #'PaperlessBilling':'Yes',
    #'PaymentMethod': 'Electronic check',
    #'MonthlyCharges': 29.85,
    #'TotalCharges' : 29.85
    #}

# 5. Call the function
#prediction, prob = make_prediction(example_input)
#print(f"prediction: {prediction}, probability: {prob:.2f}")


try:
    # FIX 1: Using 'best_model.pkl' to match the file structure
    with open('best_model.pkl', 'rb') as f: 
        loaded_model = pickle.load(f)
    print("Model loaded successfully.")
except FileNotFoundError:
    print("Error: 'best_model.pkl' not found. Please ensure all pickle files are in the directory.")
    # exit() 
    
try:
    # FIX 2: Using 'encoders.pkl' to match the file structure, and renaming variable to 'encoders_dict'
    with open('encoders.pkl', 'rb') as f:
        encoders_dict = pickle.load(f) 
    print("Encoders dictionary loaded successfully.")
except FileNotFoundError:
    print("Error: 'encoders.pkl' not found.")
    # exit()
    
try:
    with open('scaler.pkl', 'rb') as f:
        scaler_data = pickle.load(f)
    print("Scaler loaded successfully.")
except FileNotFoundError:
    print("Error: 'scaler.pkl' not found.")
    # exit()

# --- 2. Define the Prediction Function ---

def make_prediction(input_data):
    """
    Takes a dictionary of input features, preprocesses them using the loaded
    encoders dictionary and scaler, and returns a prediction and probability.
    """
    
    # Convert input dictionary to a single-row DataFrame
    input_df = pd.DataFrame([input_data]) 
    
    # Identify categorical columns (type 'object')
    categorical_cols = input_df.select_dtypes(include=['object']).columns.tolist() 
    
    # Define columns to be scaled (numerical)
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

    # --- Apply Encoder to Categorical Features ---
    for col in categorical_cols:
        # FIX 3: Retrieve the specific encoder for the column from the dictionary
        column_encoder = encoders_dict.get(col)

        if column_encoder is None:
            raise ValueError(f"FATAL ERROR: No specific encoder found in 'encoders_dict' for column: {col}")

        try:
            # Use the retrieved column-specific encoder to transform the column data (2D input)
            input_df[col] = column_encoder.transform(input_df[[col]]) 
        except Exception as e:
            # The custom error message is removed as the logic is now correct, 
            # allowing standard exceptions to propagate if necessary.
            print(f"Error transforming column {col} with its specific encoder: {e}")
            raise e

    # --- Apply Scaler to Numerical Features ---
    input_df[numerical_cols] = scaler_data.transform(input_df[numerical_cols])

    # --- Predict ---
    # The final DataFrame now contains all transformed features, ready for the model
    
    # Predict probability (for the positive class, Churn=1)
    probability = loaded_model.predict_proba(input_df)[:, 1]
    
    # Predict the class (0 or 1)
    prediction = loaded_model.predict(input_df)[0]
    
    # Return the result as text and probability
    return "Churn" if prediction == 1 else "No Churn", probability[0]

# --- 3. Example Input ---

example_input ={
    'gender':'Male',
    'SeniorCitizen': 1,
    'Partner': 'No',
    'Dependents': 'Yes',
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

# --- 4. Execution ---

try:
    prediction_result, prob = make_prediction(example_input)
    print("\n--- Prediction Result ---")
    print(f"Prediction: {prediction_result}")
    print(f"Probability of Churn: {prob:.2f}")
except Exception as e:
    print(f"\nAn error occurred during prediction: {e}")