# AI-Powered Early Warning System for Climate Risk Assessment in Alphonso Mango Cultivation

This project is a Streamlit-based machine learning app that simulates climate conditions for Alphonso mango cultivation in Maharashtra and predicts the associated agricultural risk level.

## Project Goal

The aim is to provide an easy-to-use early warning interface that helps identify climate-driven risk conditions and suggests practical agricultural actions based on the predicted risk.

## Key Features

- Synthetic climate dataset generation for mango cultivation scenarios
- Data preprocessing with label encoding
- Decision Tree Classifier for risk prediction
- Model evaluation with accuracy, classification report, and confusion matrix
- Feature importance analysis
- Interactive Streamlit dashboard for live predictions and recommendations

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Graphviz

## Model Summary

- Algorithm: Decision Tree Classifier
- Final Accuracy: 78.40%
- Target Classes: Low Risk, Medium Risk, High Risk

## How It Works

1. Generates a synthetic dataset using climate variables such as temperature, rainfall, humidity, flowering stage, and pest risk.
2. Encodes categorical features into numeric form.
3. Trains a Decision Tree model on the generated data.
4. Evaluates the model using common classification metrics.
5. Uses the trained model to predict risk from user-entered climate conditions.

## Run the App

```bash
streamlit run app.py
```

## Input Fields

- Temperature in Celsius
- Rainfall in millimeters
- Humidity in percent
- Flowering stage
- Pest risk level

## Output

The app returns:

- Predicted climate risk level
- Agricultural recommendation
- Input summary for the selected conditions

## Project Files

- app.py - Main Streamlit application
- README.md - Project documentation
- requirements.txt - Python dependencies
- README.txt - Original brief project description

## Author

Siddharth Tarunbhai Sadhu

## Institution

ANNAM.AI – Centre of Excellence, Ministry of Education, Government of India, IIT Ropar