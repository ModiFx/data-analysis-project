#!/usr/bin/env python3
"""
IFF Data Analysis -- Ishaan | Intern
This is a comprehensive data cleaning and analysis for sales, delivery, and operational insights
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class RealDataAnalyzer:
    def __init__(self, data_path='IFF_data.csv'):
        self.data_path = data_path
        self.df = None
        self.df_clean = None
        
    def load_data(self):
        """Load and display basic information about the dataset"""
        try:
            self.df = pd.read_csv(self.data_path)
            print("IFF data loaded successfully! ✅ ")
            print(f"📊 Dataset shape: {self.df.shape}")
            print(f"📋 Total columns: {len(self.df.columns)}")
            print("\n📈 First few rows:")
            print(self.df.head())
            print("\n📊 Data types BEFORE cleaning:")
            print(self.df.dtypes)
            print("\n🔍 Missing values BEFORE cleaning:")
            missing_values = self.df.isnull().sum()
            print(missing_values[missing_values > 0])
            return True
        # Check for errors
        except FileNotFoundError:
            print(f"❌ Error: File '{self.data_path}' not found!")
            print("Please place your real_company_data.csv file in the project directory.")
            return False
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def clean_data(self):
        # Clean the dataset by handling missing values, data types, and inconsistencies
        print("\n🧹 Starting comprehensive data cleaning process...")
        
        if self.df is None:
            print("❌ No data loaded. Please load data first.")
            return False
        
        # Create a copy for cleaning
        self.df_clean = self.df.copy()
        
        # 1. Remove duplicates
        initial_rows = len(self.df_clean)
        self.df_clean.drop_duplicates(inplace=True)
        print(f"🗑️  Removed {initial_rows - len(self.df_clean)} duplicate rows")
        
        # 2. Convert date columns to datetime
        date_columns = [
            'DocDate', 'DlvDate', 'GIDate', 'FirstGIDate', 'FirstPlnGI', 'FirstPromDel',
            'ReqDelDate', 'ShippingDate', 'LastReqDelDate', 'FirstCustReqDelDate',
            'PlannedETADate', 'AODDate', 'ShipmentCrtdDate', 'ConfirmationDate',
            'ERdate', 'CreatedOn', 'oConfirmationDate', 'PricingDate'
        ]
        
        print("\n📅 Converting date columns:")
        for col in date_columns:
            if col in self.df_clean.columns:
                try:
                    self.df_clean[col] = pd.to_datetime(self.df_clean[col], errors='coerce')
                    missing_dates = self.df_clean[col].isnull().sum()
                    if missing_dates > 0:
                        print(f"   ⚠️  {col}: {missing_dates} invalid/missing dates")
                    else:
                        print(f"   ✅ {col}: All dates valid")
                except Exception as e:
                    print(f"   ❌ {col}: Error converting dates - {e}")
        
        # 3. Convert numerical columns
        numerical_columns = [
            'OrderQtyBU', 'OrderQty', 'ConfirmedQty', 'CumulatedConfQty', 'UnconfirmedQty',
            'DeliveredQty', 'NetPriceItem', 'NetValueItem', 'NetWeight', 'OpenSalesOrderQty',
            'NetPriceItemUSD', 'NetPrice', 'PricePerUnit', 'Rate_Price', 'TransitTDays',
            'FixedDtQty'
        ]
        
        print("\n🔢 Converting numerical columns:")
        for col in numerical_columns:
            if col in self.df_clean.columns:
                try:
                    self.df_clean[col] = pd.to_numeric(self.df_clean[col], errors='coerce')
                    missing_nums = self.df_clean[col].isnull().sum()
                    if missing_nums > 0:
                        print(f"   ⚠️  {col}: {missing_nums} missing values")
                    else:
                        print(f"   ✅ {col}: All values valid")
                except Exception as e:
                    print(f"   ❌ {col}: Error converting numbers - {e}")
        
        # 4. Handle categorical columns - standardize text
        categorical_columns = [
            'CustType', 'CustName', 'ShiptoPtName', 'ShiptoCity', 'ShiptoRegionState',
            'Customer_Group_Name', 'Material', 'Description', 'SalesOffice', 'BusinessUnit',
            'Plant', 'CSRTeam', 'CSRTeamLead', 'OverallStatus', 'HoldStatus', 'BlockStatus',
            'GIStatus', 'CreditStaus', 'PaymentTermsDesc', 'Currency'
        ]
        
        print("\n📝 Standardizing categorical columns:")
        for col in categorical_columns:
            if col in self.df_clean.columns:
                # Convert to string and standardize
                self.df_clean[col] = self.df_clean[col].astype(str).str.strip()
                # Replace empty strings with NaN
                self.df_clean[col] = self.df_clean[col].replace(['', 'nan', 'None'], np.nan)
                missing_cats = self.df_clean[col].isnull().sum()
                if missing_cats > 0:
                    print(f"   ⚠️  {col}: {missing_cats} missing values")
                else:
                    print(f"   ✅ {col}: All values valid")
        
        # 5. Create derived columns for analysis
        print("\n🔧 Creating derived columns for analysis:")
        
        # Delivery performance metrics
        if 'DelivGIDate' in self.df_clean.columns and 'FirstPromDel' in self.df_clean.columns:
            # Handle missing values in date calculations
            valid_dates = (
                self.df_clean['DelivGIDate'].notna() & 
                self.df_clean['FirstPromDel'].notna() &
                (self.df_clean['DelivGIDate'].dtype == 'datetime64[ns]') &
                (self.df_clean['FirstPromDel'].dtype == 'datetime64[ns]')
            )
            self.df_clean['Delivery_Delay_Days'] = np.nan
            if valid_dates.any():
                self.df_clean.loc[valid_dates, 'Delivery_Delay_Days'] = (
                    self.df_clean.loc[valid_dates, 'DelivGIDate'] - self.df_clean.loc[valid_dates, 'FirstPromDel']
                ).dt.days
            print("   ✅ Created: Delivery_Delay_Days")
        
        # Order fulfillment rate
        if 'DeliveredQty' in self.df_clean.columns and 'OrderQty' in self.df_clean.columns:
            self.df_clean['Fulfillment_Rate'] = (
                self.df_clean['DeliveredQty'] / self.df_clean['OrderQty']
            ).fillna(0)
            print("   ✅ Created: Fulfillment_Rate")
        
        # Confirmation rate
        if 'ConfirmedQty' in self.df_clean.columns and 'OrderQty' in self.df_clean.columns:
            self.df_clean['Confirmation_Rate'] = (
                self.df_clean['ConfirmedQty'] / self.df_clean['OrderQty']
            ).fillna(0)
            print("   ✅ Created: Confirmation_Rate")
        
        # Price deviation
        if 'NetPriceItem' in self.df_clean.columns and 'Rate_Price' in self.df_clean.columns:
            self.df_clean['Price_Deviation'] = (
                self.df_clean['Rate_Price'] - self.df_clean['NetPriceItem']
            )
            print("   ✅ Created: Price_Deviation")
        
        # Order processing time
        if 'DelivGIDate' in self.df_clean.columns and 'DocDate' in self.df_clean.columns:
            # Handle missing values in date calculations
            valid_processing = (
                self.df_clean['DelivGIDate'].notna() & 
                self.df_clean['DocDate'].notna() &
                (self.df_clean['DelivGIDate'].dtype == 'datetime64[ns]') &
                (self.df_clean['DocDate'].dtype == 'datetime64[ns]')
            )
            self.df_clean['Order_Processing_Days'] = np.nan
            if valid_processing.any():
                self.df_clean.loc[valid_processing, 'Order_Processing_Days'] = (
                    self.df_clean.loc[valid_processing, 'DelivGIDate'] - self.df_clean.loc[valid_processing, 'DocDate']
                ).dt.days
            print("   ✅ Created: Order_Processing_Days")
        
        print(f"\n✅ Data cleaning completed!")
        print(f"📊 Final dataset shape: {self.df_clean.shape}")
        
        return True
    
    def sales_revenue_insights(self):
        """Answer Sales & Revenue Insights questions"""
        print("\n" + "="*60)
        print("💰 SALES & REVENUE INSIGHTS")
        print("="*60)
        
        # 1. Total sales value over different time periods
        if 'NetValueItem' in self.df_clean.columns and 'DocDate' in self.df_clean.columns:
            total_sales = self.df_clean['NetValueItem'].sum()
            print(f"1. Total sales value: ${total_sales:,.2f}")
            
            # Monthly, quarterly, yearly breakdown
            if self.df_clean['DocDate'].dtype == 'datetime64[ns]':
                monthly_sales = self.df_clean.groupby(self.df_clean['DocDate'].dt.to_period('M'))['NetValueItem'].sum()
                quarterly_sales = self.df_clean.groupby(self.df_clean['DocDate'].dt.to_period('Q'))['NetValueItem'].sum()
                yearly_sales = self.df_clean.groupby(self.df_clean['DocDate'].dt.to_period('Y'))['NetValueItem'].sum()
                
                print(f"   Last month: ${monthly_sales.iloc[-1]:,.2f}")
                print(f"   Last quarter: ${quarterly_sales.iloc[-1]:,.2f}")
                print(f"   Last year: ${yearly_sales.iloc[-1]:,.2f}")
        
        # 2. Top 10 selling materials by revenue
        if 'Material' in self.df_clean.columns and 'NetValueItem' in self.df_clean.columns:
            top_materials = self.df_clean.groupby('Material')['NetValueItem'].sum().nlargest(10)
            print(f"\n2. Top 10 selling materials by revenue:")
            for i, (material, revenue) in enumerate(top_materials.items(), 1):
                print(f"   {i}. {material}: ${revenue:,.2f}")
        
        # 3. Average unit price per item
        if 'NetPriceItem' in self.df_clean.columns:
            avg_price = self.df_clean['NetPriceItem'].mean()
            print(f"\n3. Average unit price per item: ${avg_price:.2f}")
        
        # 4. Monthly sales trends by region
        if all(col in self.df_clean.columns for col in ['NetValueItem', 'DocDate', 'ShiptoRegionState']):
            monthly_regional = self.df_clean.groupby([
                self.df_clean['DocDate'].dt.to_period('M'), 'ShiptoRegionState'
            ])['NetValueItem'].sum().unstack(fill_value=0)
            print(f"\n4. Monthly sales trends by region:")
            print(monthly_regional.tail())
        
        # 5. Sales breakdown by customer type
        if 'CustType' in self.df_clean.columns and 'NetValueItem' in self.df_clean.columns:
            cust_type_sales = self.df_clean.groupby('CustType')['NetValueItem'].agg(['sum', 'count', 'mean'])
            print(f"\n5. Sales breakdown by customer type:")
            print(cust_type_sales)
        
        # 6. Most frequently ordered material
        if 'Material' in self.df_clean.columns:
            freq_material = self.df_clean['Material'].value_counts().head(5)
            print(f"\n6. Most frequently ordered materials:")
            for material, count in freq_material.items():
                print(f"   {material}: {count} orders")
        
        # 7. Top customers by revenue
        if 'CustName' in self.df_clean.columns and 'NetValueItem' in self.df_clean.columns:
            top_customers = self.df_clean.groupby('CustName')['NetValueItem'].sum().nlargest(10)
            print(f"\n7. Top 10 customers by revenue:")
            for i, (customer, revenue) in enumerate(top_customers.items(), 1):
                print(f"   {i}. {customer}: ${revenue:,.2f}")
        
        # 8. Top sales offices by revenue
        if 'SalesOffice' in self.df_clean.columns and 'NetValueItem' in self.df_clean.columns:
            top_offices = self.df_clean.groupby('SalesOffice')['NetValueItem'].sum().nlargest(10)
            print(f"\n8. Top 10 sales offices by revenue:")
            for i, (office, revenue) in enumerate(top_offices.items(), 1):
                print(f"   {i}. {office}: ${revenue:,.2f}")
        
        # 9. Revenue per region
        if 'ShiptoRegionState' in self.df_clean.columns and 'NetValueItem' in self.df_clean.columns:
            regional_revenue = self.df_clean.groupby('ShiptoRegionState')['NetValueItem'].agg(['sum', 'count', 'mean'])
            print(f"\n9. Revenue per region:")
            print(regional_revenue)
    
    def order_delivery_performance(self):
        """Answer Order & Delivery Performance questions"""
        print("\n" + "="*60)
        print("📦 ORDER & DELIVERY PERFORMANCE")
        print("="*60)
        
        # 1. Open orders quantity
        if 'OpenSalesOrderQty' in self.df_clean.columns:
            total_open = self.df_clean['OpenSalesOrderQty'].sum()
            print(f"1. Total open sales order quantity: {total_open:,.0f}")
        
        # 2. Percentage of confirmed quantities delivered
        if all(col in self.df_clean.columns for col in ['ConfirmedQty', 'DeliveredQty']):
            total_confirmed = self.df_clean['ConfirmedQty'].sum()
            total_delivered = self.df_clean['DeliveredQty'].sum()
            delivery_rate = (total_delivered / total_confirmed * 100) if total_confirmed > 0 else 0
            print(f"2. Percentage of confirmed quantities delivered: {delivery_rate:.2f}%")
        
        # 3. Delayed deliveries past promised date
        if 'Delivery_Delay_Days' in self.df_clean.columns:
            delayed_orders = (self.df_clean['Delivery_Delay_Days'] > 0).sum()
            total_orders = len(self.df_clean)
            delay_percentage = (delayed_orders / total_orders * 100) if total_orders > 0 else 0
            print(f"3. Orders delayed past promised date: {delayed_orders} ({delay_percentage:.2f}%)")
        
        # 4. Average order fulfillment time
        if 'Order_Processing_Days' in self.df_clean.columns:
            avg_fulfillment = self.df_clean['Order_Processing_Days'].mean()
            print(f"4. Average order fulfillment time: {avg_fulfillment:.1f} days")
        
        # 5. On-time vs late deliveries
        if 'Delivery_Delay_Days' in self.df_clean.columns:
            on_time = (self.df_clean['Delivery_Delay_Days'] <= 0).sum()
            late = (self.df_clean['Delivery_Delay_Days'] > 0).sum()
            total = len(self.df_clean)
            print(f"5. Delivery performance:")
            print(f"   On-time deliveries: {on_time} ({(on_time/total*100):.1f}%)")
            print(f"   Late deliveries: {late} ({(late/total*100):.1f}%)")
        
        # 6. Products with highest delivery delays
        if all(col in self.df_clean.columns for col in ['Material', 'Delivery_Delay_Days']):
            material_delays = self.df_clean.groupby('Material')['Delivery_Delay_Days'].agg(['mean', 'count']).sort_values('mean', ascending=False)
            print(f"\n6. Top 10 materials with highest average delivery delays:")
            for material, (avg_delay, count) in material_delays.head(10).iterrows():
                print(f"   {material}: {avg_delay:.1f} days avg delay ({count} orders)")
        
        # 7. Average transit time per shipment
        if 'TransitTDays' in self.df_clean.columns:
            avg_transit = self.df_clean['TransitTDays'].mean()
            print(f"\n7. Average transit time per shipment: {avg_transit:.1f} days")
        
        # 8. Shipments created in past month
        if 'ShipmentCrtdDate' in self.df_clean.columns:
            if self.df_clean['ShipmentCrtdDate'].dtype == 'datetime64[ns]':
                last_month = pd.Timestamp.now() - pd.DateOffset(months=1)
                recent_shipments = (self.df_clean['ShipmentCrtdDate'] >= last_month).sum()
                print(f"8. Shipments created in past month: {recent_shipments}")
        
        # 9. Orders with missing delivery dates
        if 'DelivGIDate' in self.df_clean.columns:
            missing_dates = self.df_clean['DelivGIDate'].isnull().sum()
            total_orders = len(self.df_clean)
            missing_percentage = (missing_dates / total_orders * 100) if total_orders > 0 else 0
            print(f"9. Orders with missing delivery dates: {missing_dates} ({missing_percentage:.2f}%)")
        
        # 10. Orders shipped without GI status confirmed
        if 'GIStatus' in self.df_clean.columns and 'DelivGIDate' in self.df_clean.columns:
            shipped_without_gi = (
                (self.df_clean['DelivGIDate'].notna()) & 
                (self.df_clean['GIStatus'].isna() | (self.df_clean['GIStatus'] != 'Completed'))
            ).sum()
            print(f"10. Orders shipped without GI status confirmed: {shipped_without_gi}")
    
    def customer_behavior_segmentation(self):
        """Answer Customer Behavior & Segmentation questions"""
        print("\n" + "="*60)
        print("👥 CUSTOMER BEHAVIOR & SEGMENTATION")
        print("="*60)
        
        # 1. Top customers by order volume
        if 'CustName' in self.df_clean.columns:
            top_customers_volume = self.df_clean['CustName'].value_counts().head(10)
            print(f"1. Top 10 customers by order volume:")
            for i, (customer, orders) in enumerate(top_customers_volume.items(), 1):
                print(f"   {i}. {customer}: {orders} orders")
        
        # 2. Repeat vs new customers (simplified approach)
        if 'CustName' in self.df_clean.columns and 'DocDate' in self.df_clean.columns:
            if self.df_clean['DocDate'].dtype == 'datetime64[ns]':
                # Define recent period (last quarter)
                recent_date = self.df_clean['DocDate'].max() - pd.DateOffset(months=3)
                recent_orders = self.df_clean[self.df_clean['DocDate'] >= recent_date]
                
                repeat_customers = recent_orders['CustName'].value_counts()
                repeat_count = (repeat_customers > 1).sum()
                new_count = (repeat_customers == 1).sum()
                
                print(f"\n2. Customer behavior in last quarter:")
                print(f"   Repeat customers: {repeat_count}")
                print(f"   New customers: {new_count}")
        
        # 3. Customer groups ordering most frequently
        if 'Customer_Group_Name' in self.df_clean.columns:
            group_frequency = self.df_clean['Customer_Group_Name'].value_counts().head(10)
            print(f"\n3. Top 10 customer groups by order frequency:")
            for i, (group, count) in enumerate(group_frequency.items(), 1):
                print(f"   {i}. {group}: {count} orders")
        
        # 4. Regions with highest customer engagement
        if 'ShiptoRegionState' in self.df_clean.columns:
            regional_engagement = self.df_clean.groupby('ShiptoRegionState').agg({
                'CustName': 'nunique',  # Unique customers
                'idOrders': 'count'      # Total orders
            }).sort_values('idOrders', ascending=False)
            print(f"\n4. Regional customer engagement:")
            print(regional_engagement)
        
        # 5. Customers with most unconfirmed orders
        if all(col in self.df_clean.columns for col in ['CustName', 'UnconfirmedQty']):
            customer_unconfirmed = self.df_clean.groupby('CustName')['UnconfirmedQty'].sum().nlargest(10)
            print(f"\n5. Top 10 customers with most unconfirmed orders:")
            for i, (customer, qty) in enumerate(customer_unconfirmed.items(), 1):
                print(f"   {i}. {customer}: {qty:,.0f} units")
    
    def exception_risk_management(self):
        """Answer Exception & Risk Management questions"""
        print("\n" + "="*60)
        print("⚠️  EXCEPTION & RISK MANAGEMENT")
        print("="*60)
        
        # 1. Blocked orders
        blocked_indicators = ['BlockStatus', 'BillingBlock', 'HoldStatus']
        blocked_counts = {}
        
        for indicator in blocked_indicators:
            if indicator in self.df_clean.columns:
                blocked_count = (self.df_clean[indicator].notna() & 
                               (self.df_clean[indicator] != '') & 
                               (self.df_clean[indicator] != 'No')).sum()
                blocked_counts[indicator] = blocked_count
        
        print(f"1. Blocked orders summary:")
        for indicator, count in blocked_counts.items():
            print(f"   {indicator}: {count} orders")
        
        # 2. Credit-hold issues
        if 'CreditStaus' in self.df_clean.columns:
            credit_holds = (self.df_clean['CreditStaus'].notna() & 
                          (self.df_clean['CreditStaus'] != '') & 
                          (self.df_clean['CreditStaus'] != 'No')).sum()
            print(f"\n2. Orders with credit-hold issues: {credit_holds}")
        
        if 'CreditReason' in self.df_clean.columns:
            credit_reasons = self.df_clean['CreditReason'].value_counts().head(5)
            print(f"   Top credit reasons:")
            for reason, count in credit_reasons.items():
                print(f"     {reason}: {count}")
        
        # 3. Overdue orders based on requested delivery date
        if 'ReqDelDate' in self.df_clean.columns and 'DelivGIDate' in self.df_clean.columns:
            if self.df_clean['ReqDelDate'].dtype == 'datetime64[ns]' and self.df_clean['DelivGIDate'].dtype == 'datetime64[ns]':
                overdue_orders = (
                    (self.df_clean['DelivGIDate'] > self.df_clean['ReqDelDate']) &
                    self.df_clean['DelivGIDate'].notna() &
                    self.df_clean['ReqDelDate'].notna()
                ).sum()
                print(f"\n3. Overdue orders based on requested delivery date: {overdue_orders}")
        
        # 4. Orders missing batch numbers
        if 'BatchNo' in self.df_clean.columns:
            missing_batch = self.df_clean['BatchNo'].isnull().sum()
            total_orders = len(self.df_clean)
            missing_batch_pct = (missing_batch / total_orders * 100) if total_orders > 0 else 0
            print(f"\n4. Orders missing batch numbers: {missing_batch} ({missing_batch_pct:.2f}%)")
        
        # 5. Deliveries pending GI
        if 'GIStatus' in self.df_clean.columns:
            pending_gi = (
                (self.df_clean['GIStatus'].isna()) | 
                (self.df_clean['GIStatus'] != 'Completed')
            ).sum()
            print(f"\n5. Deliveries pending GI status: {pending_gi}")
        
        # 6. Orders pending confirmation
        if 'ConfirmationDate' in self.df_clean.columns:
            pending_confirmation = self.df_clean['ConfirmationDate'].isnull().sum()
            total_orders = len(self.df_clean)
            pending_pct = (pending_confirmation / total_orders * 100) if total_orders > 0 else 0
            print(f"\n6. Orders pending confirmation: {pending_confirmation} ({pending_pct:.2f}%)")
    
    def inventory_material_analysis(self):
        """Answer Inventory & Material Analysis questions"""
        print("\n" + "="*60)
        print("📦 INVENTORY & MATERIAL ANALYSIS")
        print("="*60)
        
        # 1. Net weight of goods shipped by material
        if all(col in self.df_clean.columns for col in ['Material', 'NetWeight']):
            material_weight = self.df_clean.groupby('Material')['NetWeight'].sum().sort_values(ascending=False)
            print(f"1. Top 10 materials by net weight shipped:")
            for i, (material, weight) in enumerate(material_weight.head(10).items(), 1):
                print(f"   {i}. {material}: {weight:,.2f} units")
        
        # 2. Material groups with highest sales
        if 'ExtMatGroup' in self.df_clean.columns and 'NetValueItem' in self.df_clean.columns:
            group_sales = self.df_clean.groupby('ExtMatGroup')['NetValueItem'].agg(['sum', 'count', 'mean']).sort_values('sum', ascending=False)
            print(f"\n2. Material groups with highest sales:")
            print(group_sales.head(10))
        
        # 3. Top 5 SKUs with highest gross margin (simplified)
        if all(col in self.df_clean.columns for col in ['Material', 'NetPriceItem', 'Rate_Price']):
            # Calculate margin as difference between rate and net price
            margin_data = self.df_clean.copy()
            margin_data['Gross_Margin'] = margin_data['Rate_Price'] - margin_data['NetPriceItem']
            
            top_margin_skus = margin_data.groupby('Material')['Gross_Margin'].mean().nlargest(5)
            print(f"\n3. Top 5 SKUs by average gross margin:")
            for i, (material, margin) in enumerate(top_margin_skus.items(), 1):
                print(f"   {i}. {material}: ${margin:.2f}")
        
        # 4. Materials with pricing inconsistencies
        if all(col in self.df_clean.columns for col in ['Material', 'NetPriceItem', 'Rate_Price']):
            price_inconsistencies = self.df_clean[
                self.df_clean['NetPriceItem'] != self.df_clean['Rate_Price']
            ]
            
            inconsistent_materials = price_inconsistencies['Material'].value_counts().head(10)
            print(f"\n4. Top 10 materials with pricing inconsistencies:")
            for i, (material, count) in enumerate(inconsistent_materials.items(), 1):
                print(f"   {i}. {material}: {count} orders with price differences")
    
    def operational_efficiency_csr_performance(self):
        """Answer Operational Efficiency & CSR Performance questions"""
        print("\n" + "="*60)
        print("⚡ OPERATIONAL EFFICIENCY & CSR PERFORMANCE")
        print("="*60)
        
        # 1. CSR teams handling most sales orders
        if 'CSRTeam' in self.df_clean.columns:
            team_orders = self.df_clean['CSRTeam'].value_counts().head(10)
            print(f"1. Top 10 CSR teams by order volume:")
            for i, (team, orders) in enumerate(team_orders.items(), 1):
                print(f"   {i}. {team}: {orders} orders")
        
        # 2. Average time for CSR teams to confirm orders
        if all(col in self.df_clean.columns for col in ['CSRTeam', 'ConfirmationDate', 'CreatedOn']):
            if self.df_clean['ConfirmationDate'].dtype == 'datetime64[ns]' and self.df_clean['CreatedOn'].dtype == 'datetime64[ns]':
                # Calculate confirmation time
                confirmation_time = self.df_clean.copy()
                confirmation_time['Confirmation_Days'] = (
                    confirmation_time['ConfirmationDate'] - confirmation_time['CreatedOn']
                ).dt.days
                
                team_confirmation_time = confirmation_time.groupby('CSRTeam')['Confirmation_Days'].agg(['mean', 'count']).sort_values('mean')
                print(f"\n2. Average confirmation time by CSR team:")
                print(team_confirmation_time)
        
        # 3. Top performing team leads by order volume
        if 'CSRTeamLead' in self.df_clean.columns:
            lead_orders = self.df_clean['CSRTeamLead'].value_counts().head(10)
            print(f"\n3. Top 10 CSR team leads by order volume:")
            for i, (lead, orders) in enumerate(lead_orders.items(), 1):
                print(f"   {i}. {lead}: {orders} orders")
        
        # 4. Orders with no confirmation despite being created
        if all(col in self.df_clean.columns for col in ['ConfirmationDate', 'CreatedOn']):
            no_confirmation = (
                self.df_clean['CreatedOn'].notna() & 
                self.df_clean['ConfirmationDate'].isnull()
            ).sum()
            print(f"\n4. Orders with no confirmation despite being created: {no_confirmation}")
        
        # 5. Delay between first customer request and actual delivery
        if all(col in self.df_clean.columns for col in ['FirstCustReqDelDate', 'DelivGIDate']):
            if self.df_clean['FirstCustReqDelDate'].dtype == 'datetime64[ns]' and self.df_clean['DelivGIDate'].dtype == 'datetime64[ns]':
                request_delivery_delay = (
                    self.df_clean['DelivGIDate'] - self.df_clean['FirstCustReqDelDate']
                ).dt.days
                
                avg_delay = request_delivery_delay.mean()
                print(f"\n5. Average delay between first customer request and delivery: {avg_delay:.1f} days")
    
    def financial_pricing_analysis(self):
        """Answer Financial & Pricing Analysis questions"""
        print("\n" + "="*60)
        print("💰 FINANCIAL & PRICING ANALYSIS")
        print("="*60)
        
        # 1. Total value of orders in USD
        if 'NetPriceItemUSD' in self.df_clean.columns:
            total_usd_value = self.df_clean['NetPriceItemUSD'].sum()
            print(f"1. Total value of orders in USD: ${total_usd_value:,.2f}")
        
        # 2. Most common rate condition type
        if 'Rate_Condition_Type' in self.df_clean.columns:
            condition_types = self.df_clean['Rate_Condition_Type'].value_counts().head(5)
            print(f"\n2. Most common rate condition types:")
            for i, (condition, count) in enumerate(condition_types.items(), 1):
                print(f"   {i}. {condition}: {count} orders")
        
        # 3. Most common payment terms across regions
        if all(col in self.df_clean.columns for col in ['PaymentTermsDesc', 'ShiptoRegionState']):
            payment_terms_by_region = self.df_clean.groupby(['ShiptoRegionState', 'PaymentTermsDesc']).size().unstack(fill_value=0)
            print(f"\n3. Payment terms by region:")
            print(payment_terms_by_region)
        
        # 4. Average credit reason count per customer
        if 'CustName' in self.df_clean.columns and 'CreditReason' in self.df_clean.columns:
            customer_credit_reasons = self.df_clean.groupby('CustName')['CreditReason'].apply(
                lambda x: (x.notna() & (x != '')).sum()
            )
            avg_credit_reasons = customer_credit_reasons.mean()
            print(f"\n4. Average credit reason count per customer: {avg_credit_reasons:.2f}")
        
        # 5. Percentage of orders delivered with different price than standard
        if all(col in self.df_clean.columns for col in ['NetPriceItem', 'Rate_Price']):
            price_differences = (self.df_clean['NetPriceItem'] != self.df_clean['Rate_Price']).sum()
            total_orders = len(self.df_clean)
            price_diff_pct = (price_differences / total_orders * 100) if total_orders > 0 else 0
            print(f"\n5. Orders delivered with different price than standard: {price_differences} ({price_diff_pct:.2f}%)")
    
    def run_complete_analysis(self):
        """Run the complete analysis pipeline"""
        print("🚀 Starting Real Company Data Analysis Pipeline")
        print("="*60)
        
        # Step 1: Load data
        if not self.load_data():
            return False
        
        # Step 2: Clean data
        if not self.clean_data():
            return False
        
        # Step 3: Run all analysis sections
        self.sales_revenue_insights()
        self.order_delivery_performance()
        self.customer_behavior_segmentation()
        self.exception_risk_management()
        self.inventory_material_analysis()
        self.operational_efficiency_csr_performance()
        self.financial_pricing_analysis()
        
        print("\n🎉 Analysis completed successfully!")
        print("📊 All 44 business questions have been answered")
        
        return True

def main():
    """Main function to run the analysis"""
    print("IFF Data Analysis Framework")
    print("After cleaning the data, the tasks include:")
    print("- Sales & Revenue Insights")
    print("- Order & Delivery Performance")
    print("- Customer Behavior & Segmentation")
    print("- Exception & Risk Management")
    print("- Inventory & Material Analysis")
    print("- Operational Efficiency & CSR Performance")
    print("- Financial & Pricing Analysis")
    
    # Initialize and run the analyzer
    analyzer = RealDataAnalyzer()
    success = analyzer.run_complete_analysis()
    
    if success:
        print("\n✅ All analysis tasks completed successfully!")
    else:
        print("\n❌ Analysis encountered errors. Check the data file and try again :(.")

if __name__ == "__main__":
    main()