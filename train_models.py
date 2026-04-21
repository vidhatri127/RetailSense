import os
import json
import pandas as pd
import numpy as np
import pickle
from prophet import Prophet
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from data_cleaning import load_and_clean_data

def train_models():
    os.makedirs('models', exist_ok=True)
    
    print("Loading data for training...")
    df = load_and_clean_data()
    
    # ------------------
    # Prophet Model
    # ------------------
    print("Training Prophet models...")
    # Train limited number of stores to speed up demo
    unique_stores = df['Store'].unique()
    stores_to_train = unique_stores[:20] if len(unique_stores) > 20 else unique_stores
    
    prophet_models = {}
    for sid in stores_to_train:
        store_df = df[df['Store'] == sid].copy()
        
        # Prophet requires specific column names
        p_df = store_df[['Date', 'Sales', 'Promo', 'StateHoliday', 'SchoolHoliday']].copy()
        p_df = p_df.rename(columns={'Date': 'ds', 'Sales': 'y'})
        
        m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
        m.add_regressor('Promo')
        m.add_regressor('StateHoliday')
        m.add_regressor('SchoolHoliday')
        m.fit(p_df)
        
        prophet_models[sid] = m
        
    with open('models/prophet_model.pkl', 'wb') as f:
        pickle.dump(prophet_models, f)
    print("Prophet models saved to models/prophet_model.pkl")

    # ------------------
    # XGBoost Model
    # ------------------
    print("Training XGBoost model...")
    features = [
        'Year', 'Month', 'Day', 'WeekOfYear', 'DayOfWeek', 'IsWeekend', 
        'Promo', 'StateHoliday', 'SchoolHoliday', 'CompetitionDistance', 
        'StoreType_enc', 'Assortment_enc', 'Sales_Lag7', 'Sales_Lag14', 
        'Sales_Roll7', 'Sales_Roll30'
    ]
    target = 'Sales'
    
    df_xgb = df.dropna(subset=features + [target]).copy()
    
    # Time-based train/test split (last 6 weeks = test, rest = train)
    max_date = df_xgb['Date'].max()
    split_date = max_date - pd.Timedelta(weeks=6)
    
    train = df_xgb[df_xgb['Date'] <= split_date]
    test = df_xgb[df_xgb['Date'] > split_date]
    
    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]
    
    xgb = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42)
    xgb.fit(X_train, y_train)
    
    preds = xgb.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    mape = mean_absolute_percentage_error(y_test, preds)
    
    print(f"XGBoost Evaluation on Test Set -> RMSE: {rmse:.2f}, MAE: {mae:.2f}, MAPE: {mape:.4f}")
    
    with open('models/xgboost_model.pkl', 'wb') as f:
        pickle.dump(xgb, f)
        
    # Save feature importance
    importance = xgb.feature_importances_
    feat_imp = {feat: float(imp) for feat, imp in zip(features, importance)}
    
    with open('models/xgboost_feature_importance.json', 'w') as f:
        json.dump(feat_imp, f)
        
    print("XGBoost model and feature importances saved.")
    print("Model training complete.")

if __name__ == '__main__':
    train_models()
