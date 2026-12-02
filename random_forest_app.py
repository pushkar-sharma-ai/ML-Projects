import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Random Forest - Customer Churn", page_icon="🌳", layout="wide")
st.title("🌳 Customer Churn Prediction")
st.write("Random Forest Classifier")

# One CSV file only
uploaded_file = st.sidebar.file_uploader(
    "Upload customer_churn.csv",
    type=["csv"],
    accept_multiple_files=False
)

# Hide the upload dropzone after a file has been uploaded
if uploaded_file is not None:
    st.markdown(
        """
        <style>
        [data-testid="stFileUploaderDropzone"] {
            display: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

if uploaded_file is None:
    st.info("Sidebar se customer_churn.csv upload karo.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as error:
    st.error(f"CSV read nahi ho payi: {error}")
    st.stop()

required_columns = [
    "age", "tenure_months", "contract", "internet_type",
    "monthly_charges", "support_calls", "churn"
]
missing = [column for column in required_columns if column not in df.columns]
if missing:
    st.error("CSV mein ye columns missing hain: " + ", ".join(missing))
    st.stop()

st.subheader("Original Dataset")
st.dataframe(df.head(), use_container_width=True)

# -------------------- DATA CLEANING --------------------
df = df.drop_duplicates().copy()

# Keep original category values for analysis
df["internet_type"] = df["internet_type"].astype(str).str.strip()
internet_for_analysis = df["internet_type"].str.lower().replace({"fibre": "fiber"})

df["monthly_charges"] = (
    df["monthly_charges"].astype(str)
    .str.replace("₹", "", regex=False)
    .str.strip()
)
df["monthly_charges"] = pd.to_numeric(df["monthly_charges"], errors="coerce")

for column in ["age", "tenure_months", "support_calls"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df.loc[df["age"] > 100, "age"] = None

for column in ["age", "tenure_months", "monthly_charges", "support_calls"]:
    df[column] = df[column].fillna(df[column].median())

df["contract"] = df["contract"].astype(str).str.strip().str.lower()
df["contract"] = df["contract"].replace({
    "month to month": "month-to-month",
    "one year": "one-year",
    "two year": "two-year"
})
df["contract"] = df["contract"].map({
    "month-to-month": 0,
    "one-year": 1,
    "two-year": 2
})

df["internet_type"] = df["internet_type"].astype(str).str.strip().str.lower()
df["internet_type"] = df["internet_type"].replace({"fibre": "fiber"})

df["churn"] = df["churn"].astype(str).str.strip().str.capitalize()
df = df.dropna(subset=["churn", "contract"])

if df.empty or df["churn"].nunique() < 2:
    st.error("Training ke liye churn column mein Yes aur No dono classes honi chahiye.")
    st.stop()

# One-Hot Encoding
df = pd.get_dummies(df, columns=["internet_type"], dtype=int)

feature_columns = [
    "age", "tenure_months", "contract", "monthly_charges",
    "support_calls", "internet_type_cable",
    "internet_type_dsl", "internet_type_fiber"
]
for column in feature_columns:
    if column not in df.columns:
        df[column] = 0

X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.median()).fillna(0)
y = df["churn"]

if y.value_counts().min() < 2:
    st.error("Har churn class mein kam se kam 2 rows honi chahiye.")
    st.stop()

# -------------------- TRAIN TEST SPLIT --------------------
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
except ValueError as error:
    st.error(f"Train-test split error: {error}")
    st.stop()

# -------------------- RANDOM FOREST MODEL --------------------
model = RandomForestClassifier(
    n_estimators=100,
    oob_score=True,
    random_state=42
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

st.success("Random Forest model successfully trained!")

train_accuracy = accuracy_score(y_train, model.predict(X_train))
test_accuracy = accuracy_score(y_test, y_pred)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Customers", len(df))
c2.metric("Number of Trees", len(model.estimators_))
c3.metric("Train Accuracy", f"{train_accuracy:.2%}")
c4.metric("Test Accuracy", f"{test_accuracy:.2%}")

# -------------------- APP TABS --------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "Dataset & Analysis",
    "Model Evaluation",
    "Feature Importance",
    "Predict Customer"
])

with tab1:
    st.subheader("Cleaned Dataset")
    st.dataframe(df, use_container_width=True)

    st.subheader("Missing Values")
    st.dataframe(df.isnull().sum().rename("Missing Values"))

    st.subheader("Churn Distribution")
    st.bar_chart(y.value_counts())

    st.subheader("Average Customer Details by Churn")
    grouped = df.groupby("churn")[
        ["tenure_months", "monthly_charges", "support_calls", "age"]
    ].mean().round(1)
    st.dataframe(grouped, use_container_width=True)

    st.subheader("Contract vs Churn")
    contract_names = df["contract"].map({
        0: "month-to-month", 1: "one-year", 2: "two-year"
    })
    st.dataframe(pd.crosstab(contract_names, y), use_container_width=True)

    st.subheader("Internet Type vs Churn")
    st.dataframe(pd.crosstab(internet_for_analysis, y), use_container_width=True)

with tab2:
    st.subheader("Out-of-Bag Score")
    st.metric("OOB Score", f"{model.oob_score_:.3f}")

    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    cm_table = pd.DataFrame(cm, index=model.classes_, columns=model.classes_)
    st.dataframe(cm_table, use_container_width=True)

    st.subheader("Classification Report")
    report = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    )
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

with tab3:
    st.subheader("Feature Importance")
    importance = pd.Series(model.feature_importances_, index=X.columns)
    importance = importance.sort_values(ascending=False)
    st.dataframe(importance.rename("Importance").to_frame().round(3))
    st.bar_chart(importance)

with tab4:
    st.subheader("Predict Customer Churn")
    st.write("Customer ki details enter karo aur churn prediction dekho.")

    with st.form("customer_prediction_form"):
        left, right = st.columns(2)

        with left:
            age = st.number_input("Age", min_value=1, max_value=100, value=28)
            tenure = st.number_input("Tenure Months", min_value=0, value=3)
            monthly = st.number_input("Monthly Charges", min_value=0, value=1200)

        with right:
            support = st.number_input("Support Calls", min_value=0, value=4)
            contract_name = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )
            internet = st.selectbox("Internet Type", ["DSL", "Cable", "Fiber"])

        predict = st.form_submit_button("Predict Churn")

    if predict:
        contract_value = {
            "Month-to-month": 0,
            "One year": 1,
            "Two year": 2
        }[contract_name]

        new_customer = pd.DataFrame([{
            "age": age,
            "tenure_months": tenure,
            "contract": contract_value,
            "monthly_charges": monthly,
            "support_calls": support,
            "internet_type_cable": int(internet == "Cable"),
            "internet_type_dsl": int(internet == "DSL"),
            "internet_type_fiber": int(internet == "Fiber")
        }])[feature_columns]

        prediction = model.predict(new_customer)[0]
        probabilities = model.predict_proba(new_customer)[0]

        if str(prediction).lower() == "yes":
            st.warning(f"Customer will leave: {prediction}")
        else:
            st.success(f"Customer will leave: {prediction}")

        probability_table = pd.DataFrame({
            "Churn Class": model.classes_,
            "Probability": [f"{value:.2%}" for value in probabilities]
        })
        st.subheader("Prediction Probabilities")
        st.dataframe(probability_table, use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.caption("Random Forest | 100 Trees | Test Size 20% | random_state=42")
