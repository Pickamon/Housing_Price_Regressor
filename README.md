# Housing Price Regressor

A professional machine learning pipeline for predicting California housing prices using Scikit-Learn. This project demonstrates end-to-end data processing, regression modeling, and feature importance analysis.

## Project Highlights
- **End-to-End Pipeline:** Implements a robust `Pipeline` that combines data scaling and Random Forest regression.
- **Exploratory Visualizations:** Automatically generates "Actual vs. Predicted" and "Feature Importance" plots.
- **Modular Design:** Logic is separated into `data_loader.py` (fetching/splitting), `model.py` (architecture), and `train.py` (execution).

## How it Works
The model uses the California Housing dataset to predict median house values. It leverages features like median income, house age, and average rooms.

### Performance
The Random Forest model typically achieves:
- **R2 Score:** ~0.80+
- **RMSE:** ~$50,000

## Installation
Ensure you have Python installed, then install the dependencies:
```bash
py -m pip install -r requirements.txt
```

## Usage
To train the model and generate performance plots:
```bash
py src/train.py
```

Check the `models/` folder for the saved `.joblib` model and performance visualizations.

## Project Structure
- `data/`: Local storage for the raw dataset features.
- `src/`: Core Python modules for the ML pipeline.
- `models/`: Destination for the trained model and analysis plots.
- `notebooks/`: Interactive demonstration and EDA.
