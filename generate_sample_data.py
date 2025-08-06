#!/usr/bin/env python3
"""
Sample Data Generator
Creates a realistic dataset for testing the data analysis pipeline
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_sample_data(n_samples=1000):
    """
    Generate sample data for the analysis project
    
    Args:
        n_samples (int): Number of samples to generate
        
    Returns:
        pd.DataFrame: Generated sample dataset
    """
    
    # Set random seed for reproducibility
    np.random.seed(42)
    random.seed(42)
    
    # Define categories and regions
    categories = ['Electronics', 'Clothing', 'Books', 'Home & Garden', 'Sports', 'Beauty', 'Toys', 'Automotive']
    regions = ['North America', 'Europe', 'Asia Pacific', 'Latin America', 'Middle East', 'Africa']
    
    # Generate data
    data = {
        'Product_ID': [f'PROD_{i:04d}' for i in range(1, n_samples + 1)],
        'Category': np.random.choice(categories, n_samples, p=[0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04]),
        'Region': np.random.choice(regions, n_samples, p=[0.35, 0.25, 0.20, 0.10, 0.05, 0.05]),
        'Date': [datetime.now() - timedelta(days=random.randint(0, 365)) for _ in range(n_samples)],
        'Units_Sold': np.random.poisson(50, n_samples) + np.random.randint(1, 100, n_samples),
        'Price': np.random.uniform(10, 500, n_samples),
        'Marketing_Spend': np.random.uniform(100, 2000, n_samples),
        'Rating': np.random.normal(4.0, 0.8, n_samples).clip(1, 5)
    }
    
    # Calculate revenue based on units sold and price
    data['Revenue'] = data['Units_Sold'] * data['Price']
    
    # Add some correlation between marketing spend and revenue
    marketing_effect = data['Marketing_Spend'] * np.random.uniform(0.1, 0.3, n_samples)
    data['Revenue'] += marketing_effect
    
    # Add some correlation between rating and units sold
    rating_effect = (data['Rating'] - 3) * np.random.uniform(5, 15, n_samples)
    data['Units_Sold'] = np.maximum(1, data['Units_Sold'] + rating_effect.astype(int))
    
    # Recalculate revenue with updated units sold
    data['Revenue'] = data['Units_Sold'] * data['Price'] + marketing_effect
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Add some missing values randomly
    for col in ['Rating', 'Marketing_Spend', 'Units_Sold']:
        missing_indices = np.random.choice(df.index, size=int(n_samples * 0.05), replace=False)
        df.loc[missing_indices, col] = np.nan
    
    # Add some outliers
    outlier_indices = np.random.choice(df.index, size=int(n_samples * 0.02), replace=False)
    df.loc[outlier_indices, 'Revenue'] *= np.random.uniform(3, 10, len(outlier_indices))
    
    return df

def main():
    """Generate and save sample data"""
    print("🎲 Generating sample data for analysis...")
    
    # Generate data
    df = generate_sample_data(1000)
    
    # Save to CSV
    df.to_csv('data.csv', index=False)
    
    print("✅ Sample data generated successfully!")
    print(f"📊 Dataset shape: {df.shape}")
    print(f"📋 Columns: {list(df.columns)}")
    print("\n📈 First few rows:")
    print(df.head())
    print("\n📊 Data types:")
    print(df.dtypes)
    print("\n🔍 Missing values:")
    print(df.isnull().sum())
    print("\n💰 Revenue statistics:")
    print(df['Revenue'].describe())
    
    print("\n📁 Data saved as 'data.csv'")
    print("🚀 You can now run the main analysis: python main_analysis.py")

if __name__ == "__main__":
    main() 