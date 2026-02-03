import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Housing Price Predictor",
    page_icon="🏠",
    layout="wide"
)

MODEL_FILE = "model.pkl"
PIPELINE_FILE = 'pipeline.pkl'

def build_pipeline(num_attribs, cat_attribs):
    """Build the preprocessing pipeline"""
    num_pipline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipline = Pipeline([ 
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipline, num_attribs), 
        ('cat', cat_pipline, cat_attribs)
    ])

    return full_pipeline

@st.cache_data
def load_data():
    """Load the housing dataset"""
    if os.path.exists("housing.csv"):
        return pd.read_csv("housing.csv")
    return None

def load_or_train_model():
    """Load existing model or train a new one"""
    if os.path.exists(MODEL_FILE) and os.path.exists(PIPELINE_FILE):
        model = joblib.load(MODEL_FILE)
        pipeline = joblib.load(PIPELINE_FILE)
        return model, pipeline, True
    return None, None, False

def train_model():
    """Train the model and save it"""
    housing = pd.read_csv("housing.csv")
    
    # Create a stratified test set
    housing['income_cat'] = pd.cut(housing["median_income"], 
                                bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf], 
                                labels=[1, 2, 3, 4, 5])
    
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    
    for train_index, test_index in split.split(housing, housing['income_cat']):
        housing_test = housing.loc[test_index].drop("income_cat", axis=1)
        housing = housing.loc[train_index].drop("income_cat", axis=1)
    
    housing_labels = housing["median_house_value"].copy()
    housing_features = housing.drop("median_house_value", axis=1)
    
    num_attribs = housing_features.drop("ocean_proximity", axis=1).columns.tolist()
    cat_attribs = ["ocean_proximity"]
    
    pipeline = build_pipeline(num_attribs, cat_attribs)
    housing_prepared = pipeline.fit_transform(housing_features)
    
    model = RandomForestRegressor(random_state=42, n_estimators=100)
    model.fit(housing_prepared, housing_labels)
    
    # Evaluate on test set
    test_labels = housing_test["median_house_value"].copy()
    test_features = housing_test.drop("median_house_value", axis=1)
    test_prepared = pipeline.transform(test_features)
    test_predictions = model.predict(test_prepared)
    
    rmse = root_mean_squared_error(test_labels, test_predictions)
    mae = mean_absolute_error(test_labels, test_predictions)
    r2 = r2_score(test_labels, test_predictions)
    
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    
    return model, pipeline, rmse, mae, r2

# Main app
st.title("🏠 Housing Price Prediction App")
st.markdown("Predict median house values using machine learning")

# Sidebar navigation
page = st.sidebar.selectbox("Navigation", ["Home", "Single Prediction", "Batch Prediction", "Model Training", "Data Exploration"])

# Load data
housing_data = load_data()

if page == "Home":
    st.header("Welcome to the Housing Price Predictor")
    st.markdown("""
    This application uses a **Random Forest Regressor** to predict median house values based on various features.
    
    ### Features:
    - **Geographic**: Longitude, Latitude
    - **Property**: Housing Median Age, Total Rooms, Total Bedrooms
    - **Demographic**: Population, Households, Median Income
    - **Location**: Ocean Proximity
    
    ### Navigation:
    - **Single Prediction**: Predict price for a single property
    - **Batch Prediction**: Upload CSV file for multiple predictions
    - **Model Training**: Train or retrain the model
    - **Data Exploration**: Explore the housing dataset
    """)
    
    # Check if model exists
    model, pipeline, model_exists = load_or_train_model()
    if model_exists:
        st.success("✅ Model is ready for predictions!")
    else:
        st.warning("⚠️ Model not found. Please train the model first from the 'Model Training' page.")

elif page == "Single Prediction":
    st.header("Single Property Prediction")
    
    model, pipeline, model_exists = load_or_train_model()
    
    if not model_exists:
        st.error("Model not found. Please train the model first from the 'Model Training' page.")
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            longitude = st.number_input("Longitude", value=-122.23, format="%.4f")
            latitude = st.number_input("Latitude", value=37.88, format="%.4f")
            housing_median_age = st.number_input("Housing Median Age", min_value=0, value=41)
            total_rooms = st.number_input("Total Rooms", min_value=0, value=880)
            total_bedrooms = st.number_input("Total Bedrooms", min_value=0, value=129)
        
        with col2:
            population = st.number_input("Population", min_value=0, value=322)
            households = st.number_input("Households", min_value=0, value=126)
            median_income = st.number_input("Median Income", min_value=0.0, value=8.3252, format="%.4f")
            ocean_proximity = st.selectbox("Ocean Proximity", 
                                          ["NEAR BAY", "INLAND", "ISLAND", "NEAR OCEAN", "<1H OCEAN"])
        
        if st.button("Predict Price", type="primary"):
            # Create input dataframe
            input_data = pd.DataFrame({
                'longitude': [longitude],
                'latitude': [latitude],
                'housing_median_age': [housing_median_age],
                'total_rooms': [total_rooms],
                'total_bedrooms': [total_bedrooms],
                'population': [population],
                'households': [households],
                'median_income': [median_income],
                'ocean_proximity': [ocean_proximity]
            })
            
            # Ensure column order matches training data (pipeline expects specific order)
            if housing_data is not None:
                expected_cols = [col for col in housing_data.columns if col != 'median_house_value']
                # Reorder to match training data column order
                input_data = input_data.reindex(columns=expected_cols)
            
            # Transform and predict
            transformed_input = pipeline.transform(input_data)
            prediction = model.predict(transformed_input)[0]
            
            st.success(f"### Predicted Median House Value: **${prediction:,.2f}**")
            
            # Show feature importance if available
            if hasattr(model, 'feature_importances_'):
                st.subheader("Feature Importance")
                importances = model.feature_importances_
                
                # Get feature names from the pipeline
                num_features = input_data.drop("ocean_proximity", axis=1).columns.tolist()
                cat_feature = "ocean_proximity"
                
                # Get one-hot encoded feature names
                try:
                    ohe = pipeline.named_transformers_['cat'].named_steps['onehot']
                    cat_feature_names = ohe.get_feature_names_out([cat_feature])
                    all_feature_names = num_features + list(cat_feature_names)
                except:
                    # Fallback if feature names can't be extracted
                    num_count = len(num_features)
                    cat_count = len(importances) - num_count
                    all_feature_names = num_features + [f"{cat_feature}_{i}" for i in range(cat_count)]
                
                # Create importance dataframe
                importance_df = pd.DataFrame({
                    'Feature': all_feature_names[:len(importances)],
                    'Importance': importances
                })
                importance_df = importance_df.sort_values('Importance', ascending=False)
                
                fig = px.bar(importance_df, x='Feature', y='Importance', 
                           title="Feature Importance",
                           labels={'Feature': 'Feature', 'Importance': 'Importance'})
                fig.update_xaxes(tickangle=45)
                st.plotly_chart(fig, use_container_width=True)

elif page == "Batch Prediction":
    st.header("Batch Prediction from CSV")
    
    model, pipeline, model_exists = load_or_train_model()
    
    if not model_exists:
        st.error("Model not found. Please train the model first from the 'Model Training' page.")
    else:
        st.markdown("Upload a CSV file with housing features. The file should contain the following columns:")
        st.code("longitude, latitude, housing_median_age, total_rooms, total_bedrooms, population, households, median_income, ocean_proximity")
        
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                input_data = pd.read_csv(uploaded_file)
                
                # Check required columns
                required_cols = ['longitude', 'latitude', 'housing_median_age', 'total_rooms', 
                               'total_bedrooms', 'population', 'households', 'median_income', 'ocean_proximity']
                
                missing_cols = [col for col in required_cols if col not in input_data.columns]
                
                if missing_cols:
                    st.error(f"Missing required columns: {', '.join(missing_cols)}")
                else:
                    st.success(f"✅ Loaded {len(input_data)} records")
                    st.dataframe(input_data.head())
                    
                    if st.button("Generate Predictions", type="primary"):
                        with st.spinner("Processing predictions..."):
                            # Ensure column order matches training data
                            if housing_data is not None:
                                expected_cols = [col for col in housing_data.columns if col != 'median_house_value']
                                input_data = input_data.reindex(columns=expected_cols)
                            
                            # Transform and predict
                            transformed_input = pipeline.transform(input_data[required_cols])
                            predictions = model.predict(transformed_input)
                            
                            # Add predictions to dataframe
                            output_data = input_data.copy()
                            output_data['predicted_median_house_value'] = predictions
                            
                            st.subheader("Predictions")
                            st.dataframe(output_data)
                            
                            # Download button
                            csv = output_data.to_csv(index=False)
                            st.download_button(
                                label="Download Predictions as CSV",
                                data=csv,
                                file_name="predictions.csv",
                                mime="text/csv"
                            )
                            
                            # Summary statistics
                            st.subheader("Prediction Summary")
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Mean Prediction", f"${predictions.mean():,.2f}")
                            with col2:
                                st.metric("Median Prediction", f"${np.median(predictions):,.2f}")
                            with col3:
                                st.metric("Min Prediction", f"${predictions.min():,.2f}")
                            with col4:
                                st.metric("Max Prediction", f"${predictions.max():,.2f}")
                            
                            # Distribution plot
                            fig = px.histogram(output_data, x='predicted_median_house_value',
                                             title="Distribution of Predicted House Values",
                                             nbins=30)
                            st.plotly_chart(fig, use_container_width=True)
                            
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")

elif page == "Model Training":
    st.header("Model Training")
    
    if housing_data is None:
        st.error("housing.csv file not found. Please ensure the file exists in the project directory.")
    else:
        st.info("This will train a Random Forest Regressor model on the housing dataset.")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Records", len(housing_data))
        with col2:
            st.metric("Features", len(housing_data.columns) - 1)
        
        if st.button("Train Model", type="primary"):
            with st.spinner("Training model... This may take a few moments."):
                try:
                    model, pipeline, rmse, mae, r2 = train_model()
                    
                    st.success("✅ Model trained successfully!")
                    
                    st.subheader("Model Performance (Test Set)")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("RMSE", f"${rmse:,.2f}")
                    with col2:
                        st.metric("MAE", f"${mae:,.2f}")
                    with col3:
                        st.metric("R² Score", f"{r2:.4f}")
                    
                    st.info("Model and pipeline have been saved. You can now use them for predictions!")
                    st.info("💡 **Tip**: Refresh the page or navigate to another page to load the newly trained model.")
                    
                except Exception as e:
                    st.error(f"Error training model: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
        
        # Show model info if exists
        model, pipeline, model_exists = load_or_train_model()
        if model_exists:
            st.subheader("Current Model Information")
            st.info("A trained model is available. You can retrain if needed.")
            if hasattr(model, 'n_estimators'):
                st.write(f"- Model Type: Random Forest Regressor")
                st.write(f"- Number of Trees: {model.n_estimators}")

elif page == "Data Exploration":
    st.header("Data Exploration")
    
    if housing_data is None:
        st.error("housing.csv file not found.")
    else:
        st.subheader("Dataset Overview")
        st.dataframe(housing_data.head(10))
        
        st.subheader("Dataset Statistics")
        st.dataframe(housing_data.describe())
        
        st.subheader("Data Information")
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Shape:** {housing_data.shape[0]} rows × {housing_data.shape[1]} columns")
            st.write(f"**Missing Values:** {housing_data.isnull().sum().sum()}")
        with col2:
            st.write(f"**Numerical Columns:** {len(housing_data.select_dtypes(include=[np.number]).columns)}")
            st.write(f"**Categorical Columns:** {len(housing_data.select_dtypes(include=['object']).columns)}")
        
        # Visualizations
        st.subheader("Visualizations")
        
        # Price distribution
        fig1 = px.histogram(housing_data, x='median_house_value', 
                          title="Distribution of Median House Values",
                          nbins=50)
        st.plotly_chart(fig1, use_container_width=True)
        
        # Geographic distribution
        if 'longitude' in housing_data.columns and 'latitude' in housing_data.columns:
            fig2 = px.scatter(housing_data, x='longitude', y='latitude', 
                            color='median_house_value',
                            title="Geographic Distribution of House Prices",
                            color_continuous_scale='Viridis',
                            labels={'median_house_value': 'House Value'})
            st.plotly_chart(fig2, use_container_width=True)
        
        # Correlation heatmap
        numeric_cols = housing_data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            corr_matrix = housing_data[numeric_cols].corr()
            fig3 = px.imshow(corr_matrix, 
                           title="Correlation Heatmap",
                           color_continuous_scale='RdBu',
                           aspect="auto")
            st.plotly_chart(fig3, use_container_width=True)
        
        # Ocean proximity distribution
        if 'ocean_proximity' in housing_data.columns:
            ocean_counts = housing_data['ocean_proximity'].value_counts()
            fig4 = px.bar(x=ocean_counts.index, y=ocean_counts.values,
                         title="Distribution by Ocean Proximity",
                         labels={'x': 'Ocean Proximity', 'y': 'Count'})
            st.plotly_chart(fig4, use_container_width=True)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**Housing Price Predictor**")
st.sidebar.markdown("Built with Streamlit & Scikit-learn")

