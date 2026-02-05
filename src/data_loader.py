import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
import os

def load_housing_data():
    """
    Fetches the California housing dataset and returns split data.
    """
    housing = fetch_california_housing()
    X = pd.DataFrame(housing.data, columns=housing.feature_names)
    y = housing.target
    
    # Save a local copy of the raw data for transparency
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    X.to_csv(os.path.join(data_dir, 'housing_features.csv'), index=False)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Data loaded: {X_train.shape[0]} training samples, {X_test.shape[0]} test samples.")
    return X_train, X_test, y_train, y_test, housing.feature_names
