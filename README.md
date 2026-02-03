# 🏠 Housing Price Prediction App

A machine learning web application built with Streamlit that predicts median house values using a Random Forest Regressor model. The app provides an interactive interface for single predictions, batch processing, model training, and data exploration.

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Details](#model-details)
- [Screenshots](#screenshots)
- [Technologies Used](#technologies-used)

## ✨ Features

- **Single Prediction**: Predict house prices for individual properties using an interactive form
- **Batch Prediction**: Upload CSV files for bulk predictions with downloadable results
- **Model Training**: Train or retrain the Random Forest model with performance metrics
- **Data Exploration**: Interactive visualizations and statistics of the housing dataset
- **Feature Importance**: Visualize which features most impact predictions
- **Performance Metrics**: View RMSE, MAE, and R² scores after training

## 📁 Project Structure

```
ML project - Copy/
│
├── app.py                 # Main Streamlit application
├── main.py                 # Original training/inference script
├── Preprocessed.py         # Data preprocessing pipeline
├── model_selection.py      # Model comparison script
├── housing.csv             # Dataset (housing prices)
├── requirements.txt        # Python dependencies
└── README.md              # Project documentation
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Steps

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd "ML project - Copy"
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure dataset is present**
   - Make sure `housing.csv` is in the project directory

## 💻 Usage

### Running the Streamlit App

1. **Start the application**
   ```bash
   streamlit run app.py
   ```

2. **Access the app**
   - The app will automatically open in your default web browser
   - If not, navigate to `http://localhost:8501`

### Using the App

1. **Train the Model** (First Time)
   - Navigate to "Model Training" in the sidebar
   - Click "Train Model" button
   - Wait for training to complete (shows RMSE, MAE, R² metrics)

2. **Single Prediction**
   - Go to "Single Prediction" page
   - Fill in the property details:
     - Geographic coordinates (longitude, latitude)
     - Property features (age, rooms, bedrooms)
     - Demographics (population, households, income)
     - Ocean proximity
   - Click "Predict Price" to get the estimated value

3. **Batch Prediction**
   - Go to "Batch Prediction" page
   - Upload a CSV file with the required columns:
     ```
     longitude, latitude, housing_median_age, total_rooms, 
     total_bedrooms, population, households, median_income, ocean_proximity
     ```
   - Click "Generate Predictions"
   - Download results as CSV

4. **Data Exploration**
   - Visit "Data Exploration" to view:
     - Dataset statistics
     - Price distributions
     - Geographic visualizations
     - Correlation heatmaps

### Using the Original Scripts

**Training the model:**
```bash
python main.py
```
This will train the model if `model.pkl` doesn't exist, or run inference if it does.

**Model comparison:**
```bash
python model_selection.py
```
Compares Linear Regression, Decision Tree, and Random Forest models.

## 🤖 Model Details

### Algorithm
- **Random Forest Regressor** with 100 estimators
- Random state: 42 for reproducibility

### Features
- **Numerical Features** (8):
  - Longitude, Latitude
  - Housing Median Age
  - Total Rooms, Total Bedrooms
  - Population, Households
  - Median Income

- **Categorical Features** (1):
  - Ocean Proximity (one-hot encoded)

### Preprocessing Pipeline
1. **Numerical Features**:
   - Missing value imputation (median strategy)
   - Standard scaling (z-score normalization)

2. **Categorical Features**:
   - One-hot encoding

### Training Process
- **Train/Test Split**: 80/20 stratified split based on income categories
- **Evaluation Metrics**: RMSE, MAE, R² Score

## 📊 Dataset

The project uses a housing dataset with the following structure:
- **Target Variable**: `median_house_value`
- **Features**: 9 input features (8 numerical, 1 categorical)
- **Preprocessing**: Handles missing values and categorical encoding

## 🛠️ Technologies Used

- **Streamlit** - Web application framework
- **Scikit-learn** - Machine learning library
  - RandomForestRegressor
  - Pipeline, ColumnTransformer
  - Preprocessing tools
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **Plotly** - Interactive visualizations
- **Joblib** - Model serialization

## 📝 Notes

- The model files (`model.pkl`, `pipeline.pkl`) are generated after training and are excluded from version control
- Users need to train the model first before making predictions
- The app automatically handles data preprocessing using the same pipeline as training

## 🤝 Contributing

Feel free to fork this project and submit pull requests for any improvements!

## 📄 License

This project is open source and available for educational purposes.

---

**Built with ❤️ using Streamlit and Scikit-learn**

