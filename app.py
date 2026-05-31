import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import graphviz # Required for tree visualization

st.set_page_config(layout="wide", page_title="Alphonso Mango Climate Risk Early Warning System")

st.title("🥭 Alphonso Mango Climate Risk Early Warning System 🥭")
st.markdown("--- ")
st.write("This application demonstrates an AI-powered early warning system for climate risk assessment in Alphonso mango cultivation in Maharashtra.")

# --- SECTION 4: DATASET GENERATION ---
st.header("1. Dataset Generation")
st.markdown("We generate a synthetic dataset simulating various climate conditions and their associated risk levels for Alphonso mango cultivation.")

@st.cache_data # Cache data generation to avoid re-running on every interaction
def generate_dataset(num_records=10000):
    np.random.seed(42)
    
    temp_optimal = (24, 30)
    temp_moderate_stress = (30, 35)
    temp_high_stress = (35, 45)

    rainfall_optimal = (60, 120)
    rainfall_low = (0, 60)
    rainfall_high = (120, 300)

    humidity_optimal = (55, 75)
    humidity_moderate_stress = (75, 85)
    humidity_high_stress = (85, 100)

    flowering_stages = ['Flowering', 'Fruit_Setting', 'Fruit_Development']
    pest_risks_levels = ['Low', 'Medium', 'High']

    data = []

    for _ in range(num_records):
        temp = np.random.uniform(20, 40)
        rainfall = np.random.uniform(0, 250)
        humidity = np.random.uniform(40, 95)
        stage = np.random.choice(flowering_stages)
        pest = np.random.choice(pest_risks_levels)

        risk_score = 0

        if temp < temp_optimal[0] or temp > temp_optimal[1]:
            risk_score += 0.3 * (abs(temp - np.mean(temp_optimal)) / 10)
        if temp > temp_high_stress[0]:
            risk_score += 0.5

        if rainfall < rainfall_optimal[0]:
            risk_score += 0.4 * (1 - (rainfall / rainfall_optimal[0]))
        elif rainfall > rainfall_optimal[1]:
            risk_score += 0.3 * ((rainfall - rainfall_optimal[1]) / 100)
        if rainfall < 30 or rainfall > 150:
            risk_score += 0.5

        if humidity > humidity_optimal[1]:
            risk_score += 0.3 * ((humidity - humidity_optimal[1]) / 10)
        if humidity > humidity_high_stress[0]:
            risk_score += 0.4

        if stage == 'Flowering':
            if temp > 32 or rainfall < 50 or humidity > 80:
                risk_score += 0.6
            else:
                risk_score += 0.1
        elif stage == 'Fruit_Setting':
            if temp > 35 or rainfall < 30 or rainfall > 180 or humidity > 85:
                risk_score += 0.4
            else:
                risk_score += 0.05
        elif stage == 'Fruit_Development':
            if temp > 38 or rainfall < 20 or rainfall > 200 or humidity > 90:
                risk_score += 0.3
            else:
                risk_score += 0.0

        if pest == 'High':
            risk_score += 0.7
        elif pest == 'Medium':
            risk_score += 0.3

        risk_score += np.random.normal(0, 0.2)
        risk_score = np.clip(risk_score, 0, 3.0)

        if risk_score < 0.8:
            final_risk = 'Low Risk'
        elif risk_score < 1.6:
            final_risk = 'Medium Risk'
        else:
            final_risk = 'High Risk'

        data.append([
            round(temp, 1),
            round(rainfall, 1),
            round(humidity, 1),
            stage,
            pest,
            final_risk
        ])

    df = pd.DataFrame(data, columns=[
        'Temperature_C',
        'Rainfall_mm',
        'Humidity_Percent',
        'Flowering_Stage',
        'Pest_Risk',
        'Risk_Level'
    ])
    return df

df = generate_dataset()
st.write("First 5 rows of the generated dataset:")
st.dataframe(df.head())

# --- SECTION 10: DATA PREPROCESSING ---
st.header("2. Data Preprocessing")
st.markdown("Categorical features are converted into numerical format using Label Encoding, and the dataset is split into training and testing sets.")

@st.cache_resource # Cache the model and encoders
def preprocess_data(dataframe):
    df_processed = dataframe.copy()
    
    le_flowering = LabelEncoder()
    le_pest = LabelEncoder()
    le_risk = LabelEncoder()

    df_processed['Flowering_Stage_Encoded'] = le_flowering.fit_transform(df_processed['Flowering_Stage'])
    df_processed['Pest_Risk_Encoded'] = le_pest.fit_transform(df_processed['Pest_Risk'])
    df_processed['Risk_Level_Encoded'] = le_risk.fit_transform(df_processed['Risk_Level'])

    X = df_processed[['Temperature_C', 'Rainfall_mm', 'Humidity_Percent', 'Flowering_Stage_Encoded', 'Pest_Risk_Encoded']]
    y = df_processed['Risk_Level_Encoded']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    return X_train, X_test, y_train, y_test, le_flowering, le_pest, le_risk, X.columns

X_train, X_test, y_train, y_test, le_flowering, le_pest, le_risk, feature_names = preprocess_data(df)

st.write("Label Encoding Mappings:")
st.json({
    "Flowering Stage": dict(zip(le_flowering.classes_, le_flowering.transform(le_flowering.classes_))),
    "Pest Risk": dict(zip(le_pest.classes_, le_pest.transform(le_pest.classes_))),
    "Risk Level": dict(zip(le_risk.classes_, le_risk.transform(le_risk.classes_)))
})

st.write(f"Training data shape: {X_train.shape}")
st.write(f"Testing data shape: {X_test.shape}")

# --- SECTION 11: DECISION TREE MODEL TRAINING ---
st.header("3. Model Training (Decision Tree Classifier)")
st.markdown("A Decision Tree Classifier is trained to learn the patterns between climate features and risk levels.")

@st.cache_resource
def train_model(X_train_data, y_train_data):
    dt_classifier = DecisionTreeClassifier(random_state=42, max_depth=5)
    dt_classifier.fit(X_train_data, y_train_data)
    return dt_classifier

dt_classifier = train_model(X_train, y_train)
st.success("Decision Tree Classifier trained successfully!")

# --- SECTION 12: MODEL EVALUATION ---
st.header("4. Model Evaluation")
st.markdown("The trained model is evaluated using accuracy, classification report, and confusion matrix.")

y_pred = dt_classifier.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
st.write(f"**Accuracy Score: {accuracy:.4f}**")

st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred, target_names=le_risk.classes_))

st.subheader("Confusion Matrix")
conf_matrix = confusion_matrix(y_test, y_pred)
fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=le_risk.classes_, yticklabels=le_risk.classes_, ax=ax_cm)
ax_cm.set_title('Confusion Matrix')
ax_cm.set_xlabel('Predicted Label')
ax_cm.set_ylabel('True Label')
st.pyplot(fig_cm)

st.subheader("Decision Tree Visualization")
st.markdown("A visual representation of the Decision Tree, showing its decision-making logic.")
dot_data = export_graphviz(dt_classifier, out_file=None,
                           feature_names=feature_names,
                           class_names=le_risk.classes_,
                           filled=True, rounded=True,
                           special_characters=True, precision=1)
graph = graphviz.Source(dot_data)
st.graphviz_chart(graph)

# --- SECTION 13: FEATURE IMPORTANCE ANALYSIS ---
st.header("5. Feature Importance Analysis")
st.markdown("Understanding which features contribute most to the model's predictions.")

feature_importances = dt_classifier.feature_importances_
features_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': feature_importances
}).sort_values(by='Importance', ascending=False)

st.write("Feature Importances:")
st.dataframe(features_df)

fig_fi, ax_fi = plt.subplots(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=features_df, palette='viridis', ax=ax_fi)
ax_fi.set_title('Feature Importance for Climate Risk Prediction')
ax_fi.set_xlabel('Importance')
ax_fi.set_ylabel('Feature')
st.pyplot(fig_fi)

# --- SECTION 14 & 15: SAMPLE PREDICTIONS & EARLY WARNING SYSTEM ---
st.header("6. Early Warning & Prediction System")
st.markdown("Input climate conditions to get a risk prediction and an agricultural recommendation.")

# Define recommendation function
def get_recommendation(predicted_risk_label):
    if predicted_risk_label == 'Low Risk':
        return "Favorable climate conditions observed. Continue standard orchard management practices."
    elif predicted_risk_label == 'Medium Risk':
        return "Moderate climatic stress detected. Monitor flowering conditions and pest activity carefully."
    elif predicted_risk_label == 'High Risk':
        return "High climatic stress detected. Immediate preventive actions and orchard monitoring are recommended."
    else:
        return "Prediction unknown. Consult an agricultural expert."

# User input widgets
st.subheader("Input Climate Conditions for Prediction")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        temp_input = st.slider('Temperature (°C)', min_value=15.0, max_value=45.0, value=28.0, step=0.1)
        rainfall_input = st.slider('Rainfall (mm)', min_value=0.0, max_value=300.0, value=75.0, step=1.0)
        humidity_input = st.slider('Humidity (%)', min_value=30.0, max_value=100.0, value=70.0, step=0.1)
    with col2:
        flowering_stage_input = st.selectbox('Flowering Stage', options=le_flowering.classes_)
        pest_risk_input = st.selectbox('Pest Risk', options=le_pest.classes_)
    
    predict_button = st.form_submit_button("Get Risk Prediction")

if predict_button:
    # Encode user inputs
    flowering_stage_encoded = le_flowering.transform([flowering_stage_input])[0]
    pest_risk_encoded = le_pest.transform([pest_risk_input])[0]

    # Create input DataFrame
    input_data = pd.DataFrame([{
        'Temperature_C': temp_input,
        'Rainfall_mm': rainfall_input,
        'Humidity_Percent': humidity_input,
        'Flowering_Stage_Encoded': flowering_stage_encoded,
        'Pest_Risk_Encoded': pest_risk_encoded
    }])

    # Make prediction
    predicted_risk_encoded = dt_classifier.predict(input_data)[0]
    predicted_risk_label = le_risk.inverse_transform([predicted_risk_encoded])[0]
    
    st.subheader("Prediction Results:")
    st.success(f"Predicted Climate Risk Level: **{predicted_risk_label}**")
    st.info(f"Agricultural Recommendation: {get_recommendation(predicted_risk_label)}")
    
    st.write("Input Conditions:")
    display_input_df = input_data.copy()
    display_input_df['Flowering_Stage'] = flowering_stage_input
    display_input_df['Pest_Risk'] = pest_risk_input
    display_input_df = display_input_df.drop(columns=['Flowering_Stage_Encoded', 'Pest_Risk_Encoded'])
    st.dataframe(display_input_df)