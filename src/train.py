import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from data_loader import load_housing_data
from model import get_model_pipeline

def train_and_evaluate():
    # 1. Load data
    X_train, X_test, y_train, y_test, feature_names = load_housing_data()
    
    # 2. Get and train model (Random Forest for best performance)
    print("Training Random Forest model...")
    pipeline = get_model_pipeline('random_forest')
    pipeline.fit(X_train, y_train)
    
    # 3. Evaluate
    predictions = pipeline.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print("\n--- Model Performance ---")
    print(f"RMSE: ${rmse*100000:.2f}") # Prices are in $100,000s
    print(f"MAE:  ${mae*100000:.2f}")
    print(f"R2 Score: {r2:.4f}")
    
    # 4. Save model and results
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        
    joblib.dump(pipeline, os.path.join(models_dir, 'housing_model.joblib'))
    
    # 5. Visualizations
    # a. Predicted vs Actual
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, predictions, alpha=0.3)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Prices ($100k)')
    plt.ylabel('Predicted Prices ($100k)')
    plt.title('Actual vs Predicted Housing Prices')
    plt.savefig(os.path.join(models_dir, 'predictions_vs_actual.png'))
    
    # b. Feature Importance
    importances = pipeline.named_steps['regressor'].feature_importances_
    indices = np.argsort(importances)
    
    plt.figure(figsize=(10, 6))
    plt.title('Feature Importances')
    plt.barh(range(len(indices)), importances[indices], align='center')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Relative Importance')
    plt.savefig(os.path.join(models_dir, 'feature_importance.png'))
    
    print(f"\nModel and plots saved in '{models_dir}' directory.")

if __name__ == "__main__":
    train_and_evaluate()
