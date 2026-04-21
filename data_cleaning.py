import os
import pandas as pd
import numpy as np
from datetime import timedelta

def generate_sample_data():
    os.makedirs('data', exist_ok=True)
    
    print("Generating sample data/store.csv...")
    # Store.csv
    stores = []
    for store_id in range(1, 21):
        stores.append({
            'Store': store_id,
            'StoreType': np.random.choice(['a', 'b', 'c', 'd']),
            'Assortment': np.random.choice(['a', 'b', 'c']),
            'CompetitionDistance': np.random.choice([np.nan, 50, 200, 500, 1000, 5000]),
            'Promo2': np.random.choice([0, 1])
        })
    store_df = pd.DataFrame(stores)
    store_df.to_csv('data/store.csv', index=False)
    
    print("Generating sample data/train.csv (~2.5 years of daily data for 20 stores)...")
    # Train.csv (~2.5 years starting point)
    dates = pd.date_range(end='2023-01-01', periods=900)
    train_records = []
    
    for store_id in range(1, 21):
        for d in dates:
            day_of_week = d.dayofweek + 1
            is_weekend = 1 if day_of_week > 5 else 0
            open_store = 0 if day_of_week == 7 else 1 # Closed on Sundays typically
            state_holiday = np.random.choice(['0', 'a', 'b', 'c'], p=[0.95, 0.02, 0.02, 0.01])
            school_holiday = np.random.choice([0, 1], p=[0.8, 0.2])
            promo = np.random.choice([0, 1]) if not is_weekend else 0
            
            base_sales = np.random.normal(5000, 1000)
            if open_store == 0:
                sales = 0
            else:
                sales = base_sales + (2000 * promo) - (1000 * is_weekend)
                sales = max(0, int(sales))
                
            train_records.append({
                'Store': store_id,
                'DayOfWeek': day_of_week,
                'Date': d.strftime('%Y-%m-%d'),
                'Sales': sales,
                'Customers': int(sales / 10) if sales > 0 else 0,
                'Open': open_store,
                'Promo': promo,
                'StateHoliday': state_holiday,
                'SchoolHoliday': school_holiday
            })
            
    train_df = pd.DataFrame(train_records)
    train_df.to_csv('data/train.csv', index=False)
    print("Sample data generation complete.")

def load_and_clean_data():
    os.makedirs('data', exist_ok=True)
    if not os.path.exists('data/train.csv') or not os.path.exists('data/store.csv'):
        print("Kaggle data not found in 'data/'. Auto-generating realistic sample data...")
        generate_sample_data()
        
    print("Loading data...")
    train_df = pd.read_csv('data/train.csv', low_memory=False)
    store_df = pd.read_csv('data/store.csv')
    
    print("Merging and cleaning data...")
    # Merge
    df = pd.merge(train_df, store_df, on='Store')
    
    # Removes rows where store is closed AND sales = 0
    df = df[~((df['Open'] == 0) & (df['Sales'] == 0))]
    
    # Removes rows where store is open BUT sales = 0 (anomalies)
    df = df[~((df['Open'] == 1) & (df['Sales'] == 0))]
    
    # Fills CompetitionDistance nulls with column median
    if df['CompetitionDistance'].isnull().any():
        median_dist = df['CompetitionDistance'].median()
        df['CompetitionDistance'] = df['CompetitionDistance'].fillna(median_dist)
    
    # Fills Promo2 related nulls with 0
    promo2_cols = ['Promo2SinceWeek', 'Promo2SinceYear', 'PromoInterval']
    for col in promo2_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
            
    # Standardize StateHoliday
    df['StateHoliday'] = df['StateHoliday'].astype(str).replace({'0.0': '0'})
    df['StateHoliday'] = df['StateHoliday'].apply(lambda x: 0 if x == '0' else 1)
    
    # Date processing & Feature Engineering
    df['Date'] = pd.to_datetime(df['Date'])
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
    df['DayOfWeek'] = df['Date'].dt.dayofweek + 1
    df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x > 5 else 0)
    df['Quarter'] = df['Date'].dt.quarter
    
    # Sort for rolling features
    df = df.sort_values(by=['Store', 'Date']).reset_index(drop=True)
    
    print("Computing lags and rolling averages...")
    df['Sales_Lag7'] = df.groupby('Store')['Sales'].shift(7).fillna(0)
    df['Sales_Lag14'] = df.groupby('Store')['Sales'].shift(14).fillna(0)
    
    df['Sales_Roll7'] = df.groupby('Store')['Sales'].rolling(window=7, min_periods=1).mean().reset_index(0, drop=True)
    df['Sales_Roll30'] = df.groupby('Store')['Sales'].rolling(window=30, min_periods=1).mean().reset_index(0, drop=True)
    
    # Promo_Holiday
    df['Promo_Holiday'] = ((df['Promo'] == 1) & (df['StateHoliday'] == 1)).astype(int)
    
    # Encodings
    store_map = {'a': 0, 'b': 1, 'c': 2, 'd': 3}
    assort_map = {'a': 0, 'b': 1, 'c': 2}
    if 'StoreType' in df.columns:
        df['StoreType_enc'] = df['StoreType'].map(store_map).fillna(-1)
    if 'Assortment' in df.columns:
        df['Assortment_enc'] = df['Assortment'].map(assort_map).fillna(-1)
        
    print("Saving cleaned data to data/cleaned_data.csv...")
    df.to_csv('data/cleaned_data.csv', index=False)
    print("Data cleaning completed successfully.")
    return df

if __name__ == '__main__':
    load_and_clean_data()
