import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import joblib

# ------------------------------
# STREAMLIT APP TITLE
# ------------------------------
st.title("Churn Prediction App")
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Introduction", "Analysis", "Prediction"])

# ------------------------------
# LOAD DATA
# ------------------------------
df = pd.read_csv("Churn_Modelling.csv")

X = df.drop(columns=['Exited', 'Surname', 'RowNumber'])
y = df['Exited']

# Identify numerical & categorical columns
num_cols = X.select_dtypes(include=['int64', 'float64']).columns #Store numeric columns in "num_cols"
cat_cols = X.select_dtypes(include=['object']).columns #Store categorical columns in "cat_cols"

# --Preprocessing--

# Numeric data preprocessing:
# Step 1: Fill missing numeric values with mean
# Step 2: Scale numbers so they are in a similar range
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

# Categorical data preprocessing:
# Step 1: Fill missing categories with the most common value
# Step 2: Convert text into numbers using one-hot encoding
cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])
# Combine numeric and categorical preprocessing in one object
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ]
)

# ------------------------------
# MODELS
# ------------------------------

# Defines these 3 algorithms: Logistic Regression, Random Forest, and KNN
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model_scores = {}
best_model = None
best_score = 0

# --Train & Evaluate each model--

# 1. Create a pipeline: preprocessing + model
# 2. Train the model

for name, clf in models.items():
    pipe = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])
    # 1. Test the model and calculate accuracy
    # 2. Keep the best model
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    score = accuracy_score(y_test, y_pred)
    model_scores[name] = score
    if score > best_score:
        best_score = score
        best_model = pipe

# Save the best model
joblib.dump(best_model, "best_churn_model.pkl")

# Export predictions for Power BI
pred_df = X_test.copy()
pred_df['Actual'] = y_test
pred_df['Predicted'] = best_model.predict(X_test)
pred_df['Churn_Probability'] = best_model.predict_proba(X_test)[:, 1]
pred_df.to_csv("churn_predictions.csv", index=False)

print("Prediction file saved as churn_predictions.csv")


# ------------------------------
# INTRODUCTION PAGE
# ------------------------------
if page == "Introduction":
    st.header("Welcome to the Churn Prediction Model")
    st.write("Top five rows of the dataset:")
    st.write(df.head())
    st.write("### Dataset Statistics")
    st.write(df.describe())
    st.write("### Model Accuracy Scores")
    for name, score in model_scores.items():
        st.write(f"**{name}**: {score:.2f}")

# ------------------------------
# ANALYSIS PAGE
# ------------------------------
elif page == "Analysis":
    st.header("Dataset Analysis")
    st.write("Use the options below to explore the dataset and model results.")

    if st.button("Show Confusion Matrix"):
        st.subheader("Confusion Matrix (Best Model)")
        y_pred_test = best_model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred_test)
        fig, ax = plt.subplots(figsize=(3, 3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Not Churned", "Churned"], yticklabels=["Not Churned", "Churned"])
        plt.xlabel("Predicted")
        plt.ylabel("True")
        st.pyplot(fig)

    if st.button("Show Scatter Plot (Age vs. Balance)"):
        st.subheader("Scatter Plot: Age vs. Balance")
        fig, ax = plt.subplots()
        sns.scatterplot(data=df, x="Age", y="Balance", hue="Exited", palette="viridis", alpha=0.7)
        plt.title("Age vs. Balance with Churn Status")
        st.pyplot(fig)

    if st.button("Show Geography-wise Customer Count"):
        st.subheader("Geography-wise Customer Count")
        geography_count = df['Geography'].value_counts()
        fig, ax = plt.subplots()
        geography_count.plot(kind="bar", color=["skyblue", "orange", "green"], alpha=0.8)
        plt.title("Customer Count by Geography")
        plt.xlabel("Geography")
        plt.ylabel("Customer Count")
        st.pyplot(fig)

    if st.button("Show Correlation Matrix"):
        st.subheader("Correlation Matrix")
        corr = pd.get_dummies(df.drop(columns=['Surname', 'RowNumber'])).corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, cmap="coolwarm")
        st.pyplot(fig)

    if st.button("Show Dataset Statistics"):
        st.subheader("Dataset Statistics")
        st.write(df.describe())

    st.subheader("Box Plot")
    num_cols_full = df.select_dtypes(include=['int64', 'float64']).columns
    feature = st.selectbox("Select a numeric feature for Box Plot", num_cols_full)
    fig, ax = plt.subplots()
    sns.boxplot(data=df, x="Exited", y=feature, palette="coolwarm", ax=ax)
    plt.xlabel("Churn Status (0 = Not Churned, 1 = Churned)")
    plt.ylabel(feature)
    st.pyplot(fig)

# ------------------------------
# PREDICTION PAGE
# ------------------------------
elif page=="Prediction":
    input_data = {}

    # Add placeholder for CustomerId
    input_data["CustomerId"] = 0  # Dummy value, model ke liye irrelevant

    # Geography dropdown
    input_data["Geography"] = st.selectbox("Select Geography", ["France", "Spain", "Germany"])

    # Gender dropdown
    input_data["Gender"] = st.selectbox("Select Gender", ["Male", "Female"])

    # Numeric inputs with range
    input_data["CreditScore"] = st.write("Credit Score", min_value=350, max_value=850, value=650)
    input_data["Age"] = st.slider("Age", min_value=18, max_value=92, value=30)
    input_data["Tenure"] = st.slider("Tenure (Years)", min_value=0, max_value=10)
    input_data["Balance"] = st.write("Balance", min_value=0.0, max_value=250898.09, value=10000.0, format="%.2f")
    input_data["NumOfProducts"] = st.selectbox("Number of Products", [1,2,3,4])

    # Binary dropdowns
    input_data["HasCrCard"] = st.selectbox("Has Credit Card", [0, 1])
    input_data["IsActiveMember"] = st.selectbox("Is Active Member", [0, 1])

    # Salary
    input_data["EstimatedSalary"] = st.write("Estimated Salary", min_value=11.58, max_value=199992.48, value=50000.0, format="%.2f")

    # Predict button
    if st.button("Predict"):
        input_df = pd.DataFrame([input_data])
        prediction = best_model.predict(input_df)
        if prediction[0] == 1:
            st.success("Predicted Churn: Yes")
        else:
            st.success("Predicted Churn: No")
