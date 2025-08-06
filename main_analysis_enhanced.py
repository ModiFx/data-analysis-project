#!/usr/bin/env python3
"""
Data Analysis Script
Improved data cleaning with proper category/region filtering
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
#some visualization softwares were not used in this project (unnecessary)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class DataAnalyzer:
    def __init__(self, data_path='data.csv'):
        """
        Initialize the DataAnalyzer with the data file path
        
        Args:
            data_path (str): Path to the CSV data file
        """
        self.data_path = data_path
        self.df = None
        self.df_clean = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def load_data(self):
        """Load and display basic information about the dataset"""
        try:
            self.df = pd.read_csv(self.data_path)
            print("✅ Data loaded successfully!")
            print(f"📊 Dataset shape: {self.df.shape}")
            print(f"📋 Columns: {list(self.df.columns)}")
            print("\n📈 First few rows:")
            print(self.df.head())
            print("\n📊 Data types BEFORE cleaning:")
            print(self.df.dtypes)
            print("\n🔍 Missing values BEFORE cleaning:")
            print(self.df.isnull().sum())
            
            # Show problematic data examples
            print("\n🚨 Examples of problematic data:")
            problematic_mask = (
                (self.df['Units_Sold'].str.contains(r'[^\d.]', na=False)) |
                (self.df['Price'].str.contains(r'[^\d.]', na=False)) |
                (self.df['Revenue'].str.contains(r'[^\d.]', na=False)) |
                (self.df['Marketing_Spend'].str.contains(r'[^\d.-]', na=False))
            )
            if problematic_mask.any():
                print(self.df[problematic_mask][['Product_ID', 'Units_Sold', 'Price', 'Revenue', 'Marketing_Spend']].head())
            else:
                print("No obvious problematic data found in sample")
            
            return True
        except FileNotFoundError:
            print(f"❌ Error: File '{self.data_path}' not found!")
            print("Please place your data.csv file in the project directory.")
            return False
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def clean_data(self):
        """Clean the dataset by handling missing values, duplicates, and data types"""
        print("\n🧹 Starting data cleaning process...")
        
        if self.df is None:
            print("❌ No data loaded. Please load data first.")
            return False
        
        # Create a copy for cleaning
        self.df_clean = self.df.copy()
        
        # 1. Remove duplicates
        initial_rows = len(self.df_clean)
        self.df_clean.drop_duplicates(inplace=True)
        print(f"🗑️  Removed {initial_rows - len(self.df_clean)} duplicate rows")
        
        # 2. Handle invalid data (gibberish entries)
        # Remove rows with invalid Product_ID or gibberish data
        invalid_mask = (
            (self.df_clean['Product_ID'].str.contains(r'[^A-Za-z0-9]', na=False)) |
            (self.df_clean['Product_ID'].str.len() < 2) |
            (self.df_clean['Product_ID'].isna())
        )
        invalid_rows = invalid_mask.sum()
        self.df_clean = self.df_clean[~invalid_mask]
        print(f"🗑️  Removed {invalid_rows} rows with invalid Product_ID")
        
        # 3. Convert data types and handle missing values
        print("\n📊 DATA TYPE CONVERSION PROCESS:")
        numerical_cols = ['Units_Sold', 'Price', 'Revenue', 'Marketing_Spend']
        
        for col in numerical_cols:
            if col in self.df_clean.columns:
                print(f"\n🔄 Processing '{col}':")
                print(f"   Before conversion: {self.df_clean[col].dtype}")
                
                # Show problematic values before conversion
                problematic_values = self.df_clean[col][
                    self.df_clean[col].astype(str).str.contains(r'[^\d.-]', na=False)
                ]
                if len(problematic_values) > 0:
                    print(f"   🚨 Found {len(problematic_values)} problematic values:")
                    print(f"      Examples: {problematic_values.head(3).tolist()}")
                
                # Convert to numeric, errors='coerce' will convert invalid values to NaN
                self.df_clean[col] = pd.to_numeric(self.df_clean[col], errors='coerce')
                print(f"   After conversion: {self.df_clean[col].dtype}")
                
                # Fill missing values with median
                missing_count = self.df_clean[col].isnull().sum()
                if missing_count > 0:
                    median_val = self.df_clean[col].median()
                    self.df_clean[col].fillna(median_val, inplace=True)
                    print(f"   📊 Filled {missing_count} missing values with median: {median_val:.2f}")
                else:
                    print(f"   ✅ No missing values found")
        
        # Handle Customer_Rating (already float)
        if 'Customer_Rating' in self.df_clean.columns:
            print(f"\n🔄 Processing 'Customer_Rating':")
            print(f"   Data type: {self.df_clean['Customer_Rating'].dtype}")
            missing_count = self.df_clean['Customer_Rating'].isnull().sum()
            if missing_count > 0:
                median_rating = self.df_clean['Customer_Rating'].median()
                self.df_clean['Customer_Rating'].fillna(median_rating, inplace=True)
                print(f"   📊 Filled {missing_count} missing values with median: {median_rating:.2f}")
            else:
                print(f"   ✅ No missing values found")
        
        # 4. Convert Month to datetime if possible
        if 'Month' in self.df_clean.columns:
            print(f"\n🔄 Processing 'Month':")
            print(f"   Before conversion: {self.df_clean['Month'].dtype}")
            try:
                self.df_clean['Month'] = pd.to_datetime(self.df_clean['Month'], errors='coerce')
                print(f"   After conversion: {self.df_clean['Month'].dtype}")
                print(f"   📅 Successfully converted to datetime")
            except Exception as e:
                print(f"   ⚠️  Could not convert to datetime: {e}")
        
        # 5. Remove outliers for numerical columns (using IQR method)
        print(f"\n📊 OUTLIER REMOVAL PROCESS:")
        numerical_cols = self.df_clean.select_dtypes(include=[np.number]).columns
        outliers_removed = 0
        
        for col in numerical_cols:
            if col in ['Units_Sold', 'Price', 'Revenue', 'Marketing_Spend', 'Customer_Rating']:
                Q1 = self.df_clean[col].quantile(0.25)
                Q3 = self.df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = ((self.df_clean[col] < lower_bound) | (self.df_clean[col] > upper_bound))
                outliers_count = outliers.sum()
                
                if outliers_count > 0:
                    print(f"   📊 Removed {outliers_count} outliers from '{col}'")
                    print(f"      Range: [{lower_bound:.2f}, {upper_bound:.2f}]")
                    self.df_clean = self.df_clean[~outliers]
                    outliers_removed += outliers_count
                else:
                    print(f"   ✅ No outliers found in '{col}'")
        
        # 6. ENHANCED: Filter out invalid categories and regions
        print(f"\n🔍 DATA QUALITY FILTERING:")
        
        # Define valid categories and regions
        valid_categories = ['Perfume', 'Flavor', 'Fragrance']
        valid_regions = ['West', 'South', 'North', 'East']
        
        # Show current category distribution
        print(f"   📦 Categories BEFORE filtering:")
        category_counts_before = self.df_clean['Category'].value_counts()
        print(category_counts_before)
        
        # Filter out invalid categories
        invalid_categories = self.df_clean[~self.df_clean['Category'].isin(valid_categories)]
        invalid_category_count = len(invalid_categories)
        self.df_clean = self.df_clean[self.df_clean['Category'].isin(valid_categories)]
        print(f"   🗑️  Removed {invalid_category_count} rows with invalid categories")
        
        # Show current region distribution
        print(f"   🌍 Regions BEFORE filtering:")
        region_counts_before = self.df_clean['Region'].value_counts()
        print(region_counts_before)
        
        # Filter out invalid regions
        invalid_regions = self.df_clean[~self.df_clean['Region'].isin(valid_regions)]
        invalid_region_count = len(invalid_regions)
        self.df_clean = self.df_clean[self.df_clean['Region'].isin(valid_regions)]
        print(f"   🗑️  Removed {invalid_region_count} rows with invalid regions")
        
        print(f"\n✅ Data cleaning completed!")
        print(f"📊 Final dataset shape: {self.df_clean.shape}")
        print(f"🗑️  Total outliers removed: {outliers_removed}")
        print(f"🗑️  Total invalid categories/regions removed: {invalid_category_count + invalid_region_count}")
        
        # Show final data types
        print(f"\n📊 Data types AFTER cleaning:")
        print(self.df_clean.dtypes)
        
        # Show final missing values
        print(f"\n🔍 Missing values AFTER cleaning:")
        print(self.df_clean.isnull().sum())
        
        return True
    
    def exploratory_data_analysis(self):
        """Perform comprehensive exploratory data analysis"""
        print("\n🔍 Starting Exploratory Data Analysis (EDA)...")
        
        if self.df_clean is None:
            print("❌ No cleaned data available. Please clean data first.")
            return False
        
        # 1. Basic statistics
        print("\n📊 Basic Statistics:")
        print(self.df_clean.describe())
        
        # 2. Product count by category (ENHANCED - only valid categories)
        if 'Category' in self.df_clean.columns:
            print("\n📦 Product count by category (VALID CATEGORIES ONLY):")
            category_counts = self.df_clean['Category'].value_counts()
            print(category_counts)
            
            # Show percentage distribution
            print("\n📊 Category distribution (%):")
            category_percentages = (category_counts / len(self.df_clean) * 100).round(2)
            for category, percentage in category_percentages.items():
                print(f"   {category}: {percentage}%")
        
        # 3. Revenue trends by month (if date column exists)
        if 'Month' in self.df_clean.columns and self.df_clean['Month'].dtype == 'datetime64[ns]':
            monthly_revenue = self.df_clean.groupby(self.df_clean['Month'].dt.to_period('M'))['Revenue'].sum()
            print(f"\n📈 Monthly revenue trends:")
            print(monthly_revenue)
            
            # Show trend analysis
            print(f"\n📊 Revenue trend analysis:")
            print(f"   Highest month: {monthly_revenue.idxmax()} (${monthly_revenue.max():,.0f})")
            print(f"   Lowest month: {monthly_revenue.idxmin()} (${monthly_revenue.min():,.0f})")
            print(f"   Average monthly revenue: ${monthly_revenue.mean():,.0f}")
        
        # 4. Average rating by category (ENHANCED - only valid categories)
        if 'Category' in self.df_clean.columns and 'Customer_Rating' in self.df_clean.columns:
            print("\n⭐ Average rating by category (VALID CATEGORIES ONLY):")
            avg_rating_by_category = self.df_clean.groupby('Category')['Customer_Rating'].mean().sort_values(ascending=False)
            print(avg_rating_by_category)
            
            # Show rating analysis
            print(f"\n📊 Rating analysis:")
            print(f"   Highest rated category: {avg_rating_by_category.idxmax()} ({avg_rating_by_category.max():.3f})")
            print(f"   Lowest rated category: {avg_rating_by_category.idxmin()} ({avg_rating_by_category.min():.3f})")
            print(f"   Overall average rating: {self.df_clean['Customer_Rating'].mean():.3f}")
        
        # 5. Revenue by region (ENHANCED - only valid regions)
        if 'Region' in self.df_clean.columns and 'Revenue' in self.df_clean.columns:
            print("\n🌍 Revenue by region (VALID REGIONS ONLY):")
            revenue_by_region = self.df_clean.groupby('Region')['Revenue'].sum().sort_values(ascending=False)
            print(revenue_by_region)
            
            # Show regional analysis
            print(f"\n📊 Regional analysis:")
            print(f"   Highest revenue region: {revenue_by_region.idxmax()} (${revenue_by_region.max():,.0f})")
            print(f"   Lowest revenue region: {revenue_by_region.idxmin()} (${revenue_by_region.min():,.0f})")
            print(f"   Average revenue per region: ${revenue_by_region.mean():,.0f}")
        
        # 6. Correlation analysis (ENHANCED - with interpretation)
        numerical_cols = self.df_clean.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 1:
            correlation_matrix = self.df_clean[numerical_cols].corr()
            print(f"\n🔗 Correlation matrix for numerical columns:")
            print(correlation_matrix)
            
            # Show correlation insights
            print(f"\n💡 Correlation insights:")
            if 'Revenue' in correlation_matrix.columns:
                revenue_correlations = correlation_matrix['Revenue'].sort_values(ascending=False)
                print(f"   Revenue correlations (strongest to weakest):")
                for var, corr in revenue_correlations.items():
                    if var != 'Revenue':
                        strength = "Strong" if abs(corr) > 0.5 else "Moderate" if abs(corr) > 0.3 else "Weak"
                        direction = "positive" if corr > 0 else "negative"
                        print(f"     {var}: {corr:.3f} ({strength} {direction})")
        
        return True
    
    def create_visualizations(self):
        """Create comprehensive visualizations"""
        print("\n📊 Creating visualizations...")
        
        if self.df_clean is None:
            print("❌ No cleaned data available. Please clean data first.")
            return False
        
        # Create a directory for plots
        import os
        os.makedirs('plots', exist_ok=True)
        
        # 1. Bar chart: Top 10 products by revenue
        if 'Product_ID' in self.df_clean.columns and 'Revenue' in self.df_clean.columns:
            top_products = self.df_clean.groupby('Product_ID')['Revenue'].sum().nlargest(10)
            
            plt.figure(figsize=(12, 6))
            top_products.plot(kind='bar')
            plt.title('Top 10 Products by Revenue (Clean Data)', fontsize=14, fontweight='bold')
            plt.xlabel('Product ID')
            plt.ylabel('Revenue')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig('plots/top_10_products_revenue_clean.png', dpi=300, bbox_inches='tight')
            plt.show()
            print("📊 Created: Top 10 products by revenue bar chart (clean data)")
        
        # 2. Pie chart: Category-wise sales (ENHANCED - only valid categories)
        if 'Category' in self.df_clean.columns and 'Revenue' in self.df_clean.columns:
            category_sales = self.df_clean.groupby('Category')['Revenue'].sum()
            
            plt.figure(figsize=(10, 8))
            plt.pie(category_sales.values, labels=category_sales.index, autopct='%1.1f%%')
            plt.title('Category-wise Sales Distribution (Valid Categories Only)', fontsize=14, fontweight='bold')
            plt.axis('equal')
            plt.savefig('plots/category_sales_pie_clean.png', dpi=300, bbox_inches='tight')
            plt.show()
            print("📊 Created: Category-wise sales pie chart (clean data)")
        
        # 3. Line graph: Monthly revenue
        if 'Month' in self.df_clean.columns and 'Revenue' in self.df_clean.columns:
            if self.df_clean['Month'].dtype == 'datetime64[ns]':
                monthly_revenue = self.df_clean.groupby(self.df_clean['Month'].dt.to_period('M'))['Revenue'].sum()
                
                plt.figure(figsize=(12, 6))
                monthly_revenue.plot(kind='line', marker='o')
                plt.title('Monthly Revenue Trends (Clean Data)', fontsize=14, fontweight='bold')
                plt.xlabel('Month')
                plt.ylabel('Revenue')
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig('plots/monthly_revenue_trends_clean.png', dpi=300, bbox_inches='tight')
                plt.show()
                print("📊 Created: Monthly Revenue Line Chart")
        
        # 4. Heatmap: Numerical correlation (ENHANCED - with better formatting)
        numerical_cols = self.df_clean.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 1:
            correlation_matrix = self.df_clean[numerical_cols].corr()
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                       square=True, linewidths=0.5, fmt='.3f')
            plt.title('Correlation Heatmap (Clean Data)', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig('plots/correlation_heatmap_clean.png', dpi=300, bbox_inches='tight')
            plt.show()
            print("📊 Created: Correlation Heatmap")
        
        # 5. Scatter plot: Marketing spend vs revenue
        if 'Marketing_Spend' in self.df_clean.columns and 'Revenue' in self.df_clean.columns:
            plt.figure(figsize=(10, 6))
            plt.scatter(self.df_clean['Marketing_Spend'], self.df_clean['Revenue'], alpha=0.6)
            plt.title('Marketing Spend vs Revenue', fontsize=14, fontweight='bold')
            plt.xlabel('Marketing Spend')
            plt.ylabel('Revenue')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig('plots/marketing_vs_revenue_scatter_clean.png', dpi=300, bbox_inches='tight')
            plt.show()
            print("📊 Created: Marketing Spend vs Revenue Scatter Plot")
        
        # 6. NEW: Regional revenue comparison--unneccessary for now
        #if 'Region' in self.df_clean.columns and 'Revenue' in self.df_clean.columns:
         #   region_revenue = self.df_clean.groupby('Region')['Revenue'].sum().sort_values(ascending=False)
          #  
           # plt.figure(figsize=(10, 6))
            #region_revenue.plot(kind='bar', color='skyblue')
            #plt.title('Revenue by Region (Valid Regions Only)', fontsize=14, fontweight='bold')
            #plt.xlabel('Region')
            #plt.ylabel('Revenue')
            #plt.xticks(rotation=45)
            #plt.tight_layout()
            #plt.savefig('plots/regional_revenue_clean.png', dpi=300, bbox_inches='tight')
            #plt.show()
            #print("📊 Created: Regional Revenue Comparison")
        
        print("✅ All visualizations created and saved in 'plots' directory!")
        return True
    
    def build_ml_models(self):
        """Build and evaluate machine learning models"""
        print("\n🤖 Building Machine Learning Models (Clean Data)...")
        
        if self.df_clean is None:
            print("❌ No cleaned data available. Please clean data first.")
            return False
        
        # Prepare data for ML
        numerical_cols = self.df_clean.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) < 2:
            print("❌ Not enough numerical columns for ML modeling.")
            return False
        
        # Remove target variable from features
        target_col = 'Revenue' if 'Revenue' in numerical_cols else numerical_cols[-1]
        feature_cols = [col for col in numerical_cols if col != target_col]
        
        if len(feature_cols) == 0:
            print("❌ No features available for ML modeling.")
            return False
        
        X = self.df_clean[feature_cols]
        y = self.df_clean[target_col]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"📊 Features: {feature_cols}")
        print(f"🎯 Target: {target_col}")
        print(f"📈 Training set size: {X_train.shape[0]}")
        print(f"📊 Test set size: {X_test.shape[0]}")
        
        # 1. Regression Model
        print("\n📈 Building Regression Model...")
        
        # Linear Regression
        lr_model = LinearRegression()
        lr_model.fit(X_train_scaled, y_train)
        lr_pred = lr_model.predict(X_test_scaled)
        lr_r2 = r2_score(y_test, lr_pred)
        lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
        
        print(f"Linear Regression - R²: {lr_r2:.4f}, RMSE: {lr_rmse:.4f}")
        
        # Random Forest Regression
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train_scaled, y_train)
        rf_pred = rf_model.predict(X_test_scaled)
        rf_r2 = r2_score(y_test, rf_pred)
        rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
        
        print(f"Random Forest - R²: {rf_r2:.4f}, RMSE: {rf_rmse:.4f}")
        
        # 2. Classification Model
        print("\n🏷️  Building Classification Model...")
        
        # Create binary classification target (High/Low seller)
        revenue_threshold = self.df_clean[target_col].median()
        y_binary = (self.df_clean[target_col] > revenue_threshold).astype(int)
        
        X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
            X, y_binary, test_size=0.2, random_state=42
        )
        
        X_train_clf_scaled = self.scaler.fit_transform(X_train_clf)
        X_test_clf_scaled = self.scaler.transform(X_test_clf)
        
        # Logistic Regression
        log_model = LogisticRegression(random_state=42)
        log_model.fit(X_train_clf_scaled, y_train_clf)
        log_pred = log_model.predict(X_test_clf_scaled)
        log_accuracy = accuracy_score(y_test_clf, log_pred)
        
        print(f"Logistic Regression - Accuracy: {log_accuracy:.4f}")
        
        # Random Forest Classification
        rf_clf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_clf_model.fit(X_train_clf_scaled, y_train_clf)
        rf_clf_pred = rf_clf_model.predict(X_test_clf_scaled)
        rf_clf_accuracy = accuracy_score(y_test_clf, rf_clf_pred)
        
        print(f"Random Forest Classification - Accuracy: {rf_clf_accuracy:.4f}")
        
        # Feature importance for Random Forest
        feature_importance = pd.DataFrame({
            'feature': feature_cols,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\n🔍 Feature Importance (Random Forest):")
        print(feature_importance)
        
        return True
    
    def generate_business_insights(self):
        """Generate business insights from the analysis"""
        print("\n💡 Generating Business Insights...")
        
        if self.df_clean is None:
            print("❌ No cleaned data available. Please clean data first.")
            return False
        
        insights = []
        
        # 1. Best-performing product category (ENHANCED - only valid categories)
        if 'Category' in self.df_clean.columns and 'Revenue' in self.df_clean.columns:
            category_performance = self.df_clean.groupby('Category')['Revenue'].agg(['sum', 'mean', 'count'])
            best_category = category_performance['sum'].idxmax()
            best_category_revenue = category_performance.loc[best_category, 'sum']
            
            insights.append(f"🏆 Best-performing category: {best_category}")
            insights.append(f"   Total revenue: ${best_category_revenue:,.2f}")
            insights.append(f"   Average revenue per product: ${category_performance.loc[best_category, 'mean']:,.2f}")
            insights.append(f"   Number of products: {category_performance.loc[best_category, 'count']}")
        
        # 2. ENHANCED: Region with most marketing investment potential (not just highest spend)
        if 'Region' in self.df_clean.columns and 'Marketing_Spend' in self.df_clean.columns and 'Revenue' in self.df_clean.columns:
            # Calculate marketing efficiency metrics
            region_analysis = self.df_clean.groupby('Region').agg({
                'Revenue': ['sum', 'mean'],
                'Marketing_Spend': ['sum', 'mean'],
                'Product_ID': 'count'
            }).round(2)
            
            # Flatten column names
            region_analysis.columns = ['Revenue_Total', 'Revenue_Avg', 'Marketing_Total', 'Marketing_Avg', 'Product_Count']
            
            # Calculate ROI (Revenue per marketing dollar)
            region_analysis['ROI'] = region_analysis['Revenue_Total'] / region_analysis['Marketing_Total']
            
            # Calculate marketing efficiency (revenue per marketing dollar)
            region_analysis['Marketing_Efficiency'] = region_analysis['Revenue_Total'] / region_analysis['Marketing_Total']
            
            # Find region with highest ROI (most potential)
            best_roi_region = region_analysis['ROI'].idxmax()
            best_roi_value = region_analysis.loc[best_roi_region, 'ROI']
            
            # Find region with highest current marketing spend
            highest_spend_region = region_analysis['Marketing_Total'].idxmax()
            highest_spend_value = region_analysis.loc[highest_spend_region, 'Marketing_Total']
            
            insights.append(f"\n🌍 Marketing Investment Analysis:")
            insights.append(f"   📈 Region with highest marketing potential (ROI): {best_roi_region}")
            insights.append(f"      Revenue per marketing dollar: ${best_roi_value:.2f}")
            insights.append(f"      Total revenue: ${region_analysis.loc[best_roi_region, 'Revenue_Total']:,.2f}")
            insights.append(f"      Total marketing spend: ${region_analysis.loc[best_roi_region, 'Marketing_Total']:,.2f}")
            
            insights.append(f"   💰 Region with highest current marketing spend: {highest_spend_region}")
            insights.append(f"      Total marketing spend: ${highest_spend_value:,.2f}")
            insights.append(f"      ROI: ${region_analysis.loc[highest_spend_region, 'ROI']:.2f}")
            
            # Show all regions for comparison
            insights.append(f"\n📊 Regional Marketing Efficiency Comparison:")
            for region in region_analysis.index:
                roi = region_analysis.loc[region, 'ROI']
                revenue = region_analysis.loc[region, 'Revenue_Total']
                marketing = region_analysis.loc[region, 'Marketing_Total']
                insights.append(f"   {region}: ROI ${roi:.2f}, Revenue ${revenue:,.0f}, Marketing ${marketing:,.0f}")
        
        # 3. Correlation between marketing and revenue (ENHANCED - with interpretation)
        if 'Marketing_Spend' in self.df_clean.columns and 'Revenue' in self.df_clean.columns:
            marketing_revenue_corr = self.df_clean['Marketing_Spend'].corr(self.df_clean['Revenue'])
            insights.append(f"\n📈 Marketing-Revenue Correlation: {marketing_revenue_corr:.4f}")
            
            if marketing_revenue_corr > 0.5:
                insights.append("   💡 Strong positive correlation - marketing investment is effective")
            elif marketing_revenue_corr > 0.3:
                insights.append("   📊 Moderate positive correlation - marketing shows some effectiveness")
            else:
                insights.append("   ⚠️  Weak correlation - marketing strategy may need review")
        
        # 4. Relationship between ratings and sales (ENHANCED - with interpretation)
        if 'Customer_Rating' in self.df_clean.columns and 'Units_Sold' in self.df_clean.columns:
            rating_sales_corr = self.df_clean['Customer_Rating'].corr(self.df_clean['Units_Sold'])
            insights.append(f"\n⭐ Rating-Sales Correlation: {rating_sales_corr:.4f}")
            
            if rating_sales_corr > 0.3:
                insights.append("   💡 Higher ratings correlate with better sales")
            elif rating_sales_corr > 0.1:
                insights.append("   📊 Moderate correlation between ratings and sales")
            else:
                insights.append("   📊 Rating doesn't strongly influence sales volume")
        
        # 5. Revenue trends analysis (ENHANCED - with more details)
        if 'Revenue' in self.df_clean.columns:
            total_revenue = self.df_clean['Revenue'].sum()
            avg_revenue = self.df_clean['Revenue'].mean()
            revenue_std = self.df_clean['Revenue'].std()
            
            insights.append(f"\n💰 Revenue Analysis:")
            insights.append(f"   Total revenue: ${total_revenue:,.2f}")
            insights.append(f"   Average revenue per transaction: ${avg_revenue:,.2f}")
            insights.append(f"   Revenue variability: ${revenue_std:,.2f}")
            
            # Add revenue distribution insights
            revenue_quartiles = self.df_clean['Revenue'].quantile([0.25, 0.5, 0.75])
            insights.append(f"   Revenue distribution:")
            insights.append(f"     25th percentile: ${revenue_quartiles[0.25]:,.2f}")
            insights.append(f"     50th percentile: ${revenue_quartiles[0.5]:,.2f}")
            insights.append(f"     75th percentile: ${revenue_quartiles[0.75]:,.2f}")
        
        # 6. NEW: Data quality summary
        insights.append(f"\n📊 Data Quality Summary:")
        insights.append(f"   Clean dataset size: {len(self.df_clean)} records")
        insights.append(f"   Valid categories: {self.df_clean['Category'].nunique()}")
        insights.append(f"   Valid regions: {self.df_clean['Region'].nunique()}")
        insights.append(f"   Date range: {self.df_clean['Month'].min()} to {self.df_clean['Month'].max()}")
        
        # Print insights
        print("\n" + "="*50)
        print("📊 BUSINESS INSIGHTS")
        print("="*50)
        for insight in insights:
            print(insight)
        print("="*50)
        
        return True
    
    def run_complete_analysis(self):
        """Run the complete analysis pipeline"""
        print("🚀 Starting Data Analysis Pipeline")
        print("="*50)
        
        # Step 1: Load data
        if not self.load_data():
            return False
        
        # Step 2: Clean data
        if not self.clean_data():
            return False
        
        # Step 3: Exploratory Data Analysis
        if not self.exploratory_data_analysis():
            return False
        
        # Step 4: Create visualizations
        if not self.create_visualizations():
            return False
        
        # Step 5: Build ML models
        if not self.build_ml_models():
            return False
        
        # Step 6: Generate business insights
        if not self.generate_business_insights():
            return False
        
        print("\n🎉 Analysis completed successfully!")
        print("📁 Check the 'plots' directory for clean data visualizations")
        print("📊 Review the console output for detailed insights")
        
        return True

def main():
    """Main function to run the analysis"""
    print("Welcome to the Data Analysis Project!")
    print("This script will perform comprehensive data analysis with proper filtering.")
    print("- Data cleaning with category/region filtering")
    print("- Clean EDA with valid categories only")
    print("- Visualizations")
    print("- Machine learning modeling")
    print("- Business insights")
    
    # Initialize analyzer
    analyzer = DataAnalyzer()
    
    # Run complete analysis
    success = analyzer.run_complete_analysis()
    
    if success:
        print("\n✅ All tasks completed successfully!")
    else:
        print("\n❌ Analysis encountered errors. Please check the data file and try again.")

if __name__ == "__main__":
    main() 