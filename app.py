from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import json
import os
from datetime import timedelta
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

app = Flask(__name__)

# Load Data and Models globally
df = pd.DataFrame()
prophet_models = {}
xgb_model = None
xgb_feat_importance = {}

def load_resources():
    global df, prophet_models, xgb_model, xgb_feat_importance
    try:
        df = pd.read_csv('data/cleaned_data.csv')
        df['Date'] = pd.to_datetime(df['Date'])
    except Exception as e:
        print("Could not load cleaned_data.csv:", e)

    try:
        with open('models/prophet_model.pkl', 'rb') as f:
            prophet_models = pickle.load(f)
    except Exception as e:
        print("Could not load prophet_model.pkl:", e)

    try:
        with open('models/xgboost_model.pkl', 'rb') as f:
            xgb_model = pickle.load(f)
    except Exception as e:
        print("Could not load xgboost_model.pkl:", e)
        
    try:
        with open('models/xgboost_feature_importance.json', 'r') as f:
            xgb_feat_importance = json.load(f)
    except Exception as e:
        print("Could not load xgboost feature importance:", e)

# Initial load
load_resources()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/forecast')
def forecast():
    return render_template('forecast.html')

@app.route('/compare')
def compare():
    return render_template('compare.html')

@app.route('/api/stores')
def get_stores():
    if df.empty:
        return jsonify([])
    # Return available stores
    stores = df[['Store', 'StoreType']].drop_duplicates()
    return jsonify(stores.to_dict(orient='records'))

@app.route('/api/summary')
def get_summary():
    if df.empty:
        return jsonify({})
    total_stores = int(df['Store'].nunique())
    date_range = f"{df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}"
    total_records = len(df)
    avg_sales = float(df['Sales'].mean())
    best_store_type = df.groupby('StoreType')['Sales'].mean().idxmax()
    
    return jsonify({
        'total_stores': total_stores,
        'date_range': date_range,
        'total_records': total_records,
        'avg_daily_sales': avg_sales,
        'best_store_type': best_store_type
    })

@app.route('/api/forecast')
def api_forecast():
    store_id = int(request.args.get('store_id', 1))
    days = int(request.args.get('days', 30))
    
    if df.empty:
        return jsonify({'error': 'No data available'})
        
    store_df = df[df['Store'] == store_id].copy()
    if store_df.empty:
        return jsonify({'error': 'Store not found in data'})
    
    store_df = store_df.sort_values('Date')
    
    # Get model (fallback to whatever model exists if missing)
    model = prophet_models.get(store_id)
    if not model and len(prophet_models) > 0:
        model = list(prophet_models.values())[0]
        
    last_date = store_df['Date'].max()
    future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=days)
    future = pd.DataFrame({'ds': future_dates})
    
    # Fill future regressors
    future['Promo'] = [1 if d.dayofweek < 5 else 0 for d in future['ds']]
    future['StateHoliday'] = 0
    future['SchoolHoliday'] = 0
    
    if model:
        forecast_res = model.predict(future)
        pred_sales = forecast_res['yhat'].clip(lower=0).tolist()
        lower = forecast_res['yhat_lower'].clip(lower=0).tolist()
        upper = forecast_res['yhat_upper'].clip(lower=0).tolist()
    else:
        pred_sales = [0] * days
        lower = [0] * days
        upper = [0] * days
        
    actual_dates = store_df['Date'].dt.strftime('%Y-%m-%d').tolist()
    actual_sales = store_df['Sales'].tolist()
    forecast_dates_str = future['ds'].dt.strftime('%Y-%m-%d').tolist()
    
    return jsonify({
        'past_dates': actual_dates,
        'past_sales': actual_sales,
        'forecast_dates': forecast_dates_str,
        'forecast_sales': pred_sales,
        'lower_bound': lower,
        'upper_bound': upper
    })

@app.route('/api/compare')
def api_compare():
    store_id = int(request.args.get('store_id', 1))
    
    if df.empty:
        return jsonify({'error': 'No data available'})
        
    store_df = df[df['Store'] == store_id].copy()
    if store_df.empty:
        return jsonify({'error': 'Store not found'})
        
    store_df = store_df.sort_values('Date')
    
    # Test set: last 42 days (6 weeks)
    test_days = 42
    if len(store_df) <= test_days:
        return jsonify({'error': 'Not enough data for test set evaluation'})
        
    test_df = store_df.iloc[-test_days:]
    
    # Prophet Predictions
    model = prophet_models.get(store_id)
    if not model and len(prophet_models) > 0:
        model = list(prophet_models.values())[0]
        
    p_test = test_df[['Date', 'Promo', 'StateHoliday', 'SchoolHoliday']].copy()
    p_test = p_test.rename(columns={'Date': 'ds'})
    if model:
        p_forecast = model.predict(p_test)
        p_preds = p_forecast['yhat'].clip(lower=0).tolist()
    else:
        p_preds = [0] * len(test_df)
        
    # XGBoost Predictions
    features = [
        'Year', 'Month', 'Day', 'WeekOfYear', 'DayOfWeek', 'IsWeekend', 
        'Promo', 'StateHoliday', 'SchoolHoliday', 'CompetitionDistance', 
        'StoreType_enc', 'Assortment_enc', 'Sales_Lag7', 'Sales_Lag14', 
        'Sales_Roll7', 'Sales_Roll30'
    ]
    x_test = test_df[features].fillna(0)
    
    if xgb_model:
        x_preds = xgb_model.predict(x_test).clip(min=0).tolist()
    else:
        x_preds = [0] * len(test_df)
        
    actuals = test_df['Sales'].tolist()
    test_dates = test_df['Date'].dt.strftime('%Y-%m-%d').tolist()
    
    rmse_p = np.sqrt(mean_squared_error(actuals, p_preds))
    mae_p = mean_absolute_error(actuals, p_preds)
    mape_p = mean_absolute_percentage_error(actuals, p_preds)
    
    rmse_x = np.sqrt(mean_squared_error(actuals, x_preds))
    mae_x = mean_absolute_error(actuals, x_preds)
    mape_x = mean_absolute_percentage_error(actuals, x_preds)
    
    return jsonify({
        'dates': test_dates,
        'actuals': actuals,
        'prophet': p_preds,
        'xgboost': x_preds,
        'metrics': {
            'prophet': {'rmse': rmse_p, 'mae': mae_p, 'mape': mape_p},
            'xgboost': {'rmse': rmse_x, 'mae': mae_x, 'mape': mape_x}
        },
        'feature_importance': xgb_feat_importance
    })

@app.route('/api/promo-impact')
def promo_impact():
    store_id = int(request.args.get('store_id', 1))
    
    if df.empty:
        return jsonify({'error': 'No data available'})
        
    store_df = df[df['Store'] == store_id].copy()
    if store_df.empty:
        return jsonify({'error': 'Store not found'})
        
    promo_sales = store_df[store_df['Promo'] == 1]['Sales'].mean()
    no_promo_sales = store_df[store_df['Promo'] == 0]['Sales'].mean()
    
    if pd.isna(promo_sales): promo_sales = 0
    if pd.isna(no_promo_sales) or no_promo_sales == 0: 
        no_promo_sales = 0
        lift = 0
    else:
        lift = ((promo_sales - no_promo_sales) / no_promo_sales) * 100
        
    monthly = store_df.groupby('Month').apply(
        lambda x: pd.Series({
            'promo': x[x['Promo']==1]['Sales'].mean() if not x[x['Promo']==1].empty else 0,
            'no_promo': x[x['Promo']==0]['Sales'].mean() if not x[x['Promo']==0].empty else 0
        })
    ).reset_index()
    
    return jsonify({
        'promo_avg': float(promo_sales),
        'non_promo_avg': float(no_promo_sales),
        'lift_percentage': float(lift),
        'monthly_breakdown': monthly.to_dict(orient='list')
    })
    
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0')
