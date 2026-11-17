"""
This script trains an XGBoost classifier on a specified training dataset, using a portion of the data
for validation. The training and validation losses, along with model accuracy metrics, are saved as 
CSV files. The model is saved in a specified output path, and key information about the model 
configuration and performance is saved for later reference.
"""

import pandas as pd
from xgboost import XGBClassifier
from utilities import set_seed
from sklearn.metrics import accuracy_score, balanced_accuracy_score

# Snakemake parameters and inputs
smk = snakemake
training_path: str = smk.input.training  # Path to training data
seed: int = smk.params.seed  # Random seed for reproducibility
# Percentage of data to use for training
percentage_training: float = float(smk.params.percentage_training)
standardize: bool = smk.params.standardize  # Standardization flag
info_model_path: str = smk.output.info_model  # Output path for model info
model_path: str = smk.output.model  # Output path for the saved model
training_loss_path: str = smk.output.training_loss  # Path to save training loss
# Path to save validation loss
validation_loss_path: str = smk.output.validation_loss

# Load training data
df = pd.read_parquet(training_path, engine='fastparquet')

# Set random seed for reproducibility
set_seed(seed)

# Split data into training and validation sets
training = df.sample(frac=percentage_training)
validation = df.drop(training.index)
X_train = training.drop(columns=['label'])
y_train = training['label']
X_validation = validation.drop(columns=['label'])
y_validation = validation['label']

# Initialize and train the model
model = XGBClassifier()
model.fit(
    X_train, y_train,
    eval_set=[(X_validation, y_validation)],
    verbose=False
)

# Save the trained model
model.save_model(model_path)

# Retrieve and process evaluation results for loss tracking
evals_result = model.evals_result()
df_loss = pd.DataFrame(evals_result).explode(
    list(evals_result.keys())).reset_index(drop=True)
df_loss['iteration'] = df_loss.index

# Save training and validation losses
df_loss[['iteration', 'validation_0']].rename(
    columns={'validation_0': 'loss'}).to_csv(training_loss_path, index=False)
df_loss[['iteration', 'validation_0']].rename(
    columns={'validation_0': 'loss'}).to_csv(validation_loss_path, index=False)

# Predict on training and validation sets
y_train_pred = [round(value) for value in model.predict(X_train)]
y_validation_pred = [round(value) for value in model.predict(X_validation)]

# Calculate and save model information
df_info = pd.DataFrame({
    'type': ['XGBClassifier'],
    'seed': [seed],
    'standardize': [int(standardize)],
    'training_accuracy': [accuracy_score(y_train, y_train_pred)],
    'validation_accuracy': [accuracy_score(y_validation, y_validation_pred)],
    'training_balanced_accuracy': [balanced_accuracy_score(y_train, y_train_pred)],
    'validation_balanced_accuracy': [balanced_accuracy_score(y_validation, y_validation_pred)]
})
df_info.to_csv(info_model_path, index=False)
