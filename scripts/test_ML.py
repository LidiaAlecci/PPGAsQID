"""
This script loads a trained XGBoost model and uses it to make predictions on a test dataset.
The true labels and predicted labels are saved in a CSV file for evaluation purposes.
"""

import pandas as pd
from xgboost import XGBClassifier

# Snakemake parameters and inputs
smk = snakemake
test_path: str = smk.input.test  # Path to the test data
model_path: str = smk.input.model  # Path to the trained model
output_path: str = smk.output.preds  # Path for saving predictions

# Load the trained model
model = XGBClassifier()
model.load_model(model_path)

# Load the test data
df = pd.read_parquet(test_path, engine='fastparquet')
X_test = df.drop(columns=['label'])
y_test = df['label']

# Make predictions
predicted = [round(value) for value in model.predict(X_test)]

# Save the predictions and true labels
df_output = pd.DataFrame({'predicted': predicted, 'label': y_test.values})
df_output.to_csv(output_path, index=False)
