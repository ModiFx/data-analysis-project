#!/usr/bin/env python3
"""
IFF Data Analyzer - Enhanced Version
Comprehensive data analysis class for IFF data with Streamlit integration
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

class IFFDataAnalyzer:
    """
    Enhanced IFF Data Analyzer with comprehensive analysis capabilities
    """
    
    def __init__(self, data_path=None):
        self.data_path = data_path
        self.df = None
        self.df_clean = None
        self.analysis_results = {}
        
    def load_data(self, uploaded_file=None):
        """Load data from uploaded file or default path"""
        try:
            if uploaded_file is not None:
                self.df = pd.read_csv(uploaded_file)
            elif self.data_path:
                self.df = pd.read_csv(self.data_path)
            else:
                return False, "No data source provided"
                
            return True, f"Data loaded successfully! Shape: {self.df.shape}"
        except Exception as e:
            return False, f"Error loading data: {str(e)}"
    
    def clean_data(self):
        """Comprehensive data cleaning process"""
        if self.df is None:
            return False, "No data loaded"
        
        try:
            self.df_clean = self.df.copy()
            
            # Remove duplicates
            initial_rows = len(self.df_clean)
            self.df_clean.drop_duplicates(inplace=True)
            removed_duplicates = initial_rows - len(self.df_clean)
            
            # Convert date columns
            date_columns = [
                'DocDate', 'DlvDate', 'GIDate', 'FirstGIDate', 'FirstPlnGI', 'FirstPromDel',
                'DelivGIDate', 'ReqDelDate', 'ShippingDate', 'LastReqDelDate', 'FirstCustReqDelDate',
                'PlannedETADate', 'AODDate', 'ShipmentCrtdDate', 'ConfirmationDate',
                'ERdate', 'CreatedOn', 'oConfirmationDate', 'PricingDate'
            ]
            
            date_conversion_results = {}
            for col in date_columns:
                if col in self.df_clean.columns:
                    try:
                        self.df_clean[col] = pd.to_datetime(self.df_clean[col], errors='coerce')
                        missing_dates = self.df_clean[col].isnull().sum()
                        date_conversion_results[col] = missing_dates
                    except Exception as e:
                        date_conversion_results[col] = f"Error: {str(e)}"
            
            # Convert numerical columns
            numerical_columns = [
                'OrderQtyBU', 'OrderQty', 'ConfirmedQty', 'CumulatedConfQty', 'UnconfirmedQty',
                'DeliveredQty', 'NetPriceItem', 'NetValueItem', 'NetWeight', 'OpenSalesOrderQty',
                'NetPriceItemUSD', 'NetPrice', 'PricePerUnit', 'Rate_Price', 'TransitTDays',
                'FixedDtQty'
            ]
            
            numerical_conversion_results = {}
            for col in numerical_columns:
                if col in self.df_clean.columns:
                    try:
                        self.df_clean[col] = pd.to_numeric(self.df_clean[col], errors='coerce')
                        missing_nums = self.df_clean[col].isnull().sum()
                        numerical_conversion_results[col] = missing_nums
                    except Exception as e:
                        numerical_conversion_results[col] = f"Error: {str(e)}"
            
            # Handle categorical columns
            categorical_columns = [
                'CustType', 'CustName', 'ShiptoPtName', 'ShiptoCity', 'ShiptoRegionState',
                'Customer_Group_Name', 'Material', 'Description', 'SalesOffice', 'BusinessUnit',
                'Plant', 'CSRTeam', 'CSRTeamLead', 'OverallStatus', 'HoldStatus', 'BlockStatus',
                'GIStatus', 'CreditStaus', 'PaymentTermsDesc', 'Currency'
            ]
            
            for col in categorical_columns:
                if col in self.df_clean.columns:
                    self.df_clean[col] = self.df_clean[col].astype(str).str.strip()
                    self.df_clean[col] = self.df_clean[col].replace(['', 'nan', 'None'], np.nan)
            
            # Create derived columns for analysis
            self._create_derived_columns()
            
            # Store cleaning results
            self.analysis_results['cleaning'] = {
                'removed_duplicates': removed_duplicates,
                'date_conversion_results': date_conversion_results,
                'numerical_conversion_results': numerical_conversion_results,
                'final_shape': self.df_clean.shape
            }
            
            return True, f"Data cleaned successfully! Final shape: {self.df_clean.shape}"
        except Exception as e:
            return False, f"Error cleaning data: {str(e)}"
    
    def _create_derived_columns(self):
        """Create derived columns for analysis"""
        # Delivery performance metrics
        if 'DelivGIDate' in self.df_clean.columns and 'FirstPromDel' in self.df_clean.columns:
            try:
                mask = self.df_clean['DelivGIDate'].notna() & self.df_clean['FirstPromDel'].notna()
                self.df_clean['Delivery_Delay_Days'] = np.nan

                if mask.any():
                    pairs = self.df_clean.loc[mask, ['DelivGIDate', 'FirstPromDel']].copy()
                    pairs['DelivGIDate'] = pd.to_datetime(pairs['DelivGIDate'], errors='coerce')
                    pairs['FirstPromDel'] = pd.to_datetime(pairs['FirstPromDel'], errors='coerce')

                    diff_days = (pairs['DelivGIDate'] - pairs['FirstPromDel']).dt.days
                    self.df_clean.loc[mask, 'Delivery_Delay_Days'] = diff_days
            except Exception as e:
                print(f"Warning: Could not create Delivery_Delay_Days: {e}")
                self.df_clean['Delivery_Delay_Days'] = np.nan
        
        # Order fulfillment rate
        if 'DeliveredQty' in self.df_clean.columns and 'OrderQty' in self.df_clean.columns:
            self.df_clean['Fulfillment_Rate'] = (
                self.df_clean['DeliveredQty'] / self.df_clean['OrderQty']
            ).fillna(0)
        
        # Confirmation rate
        if 'ConfirmedQty' in self.df_clean.columns and 'OrderQty' in self.df_clean.columns:
            self.df_clean['Confirmation_Rate'] = (
                self.df_clean['ConfirmedQty'] / self.df_clean['OrderQty']
            ).fillna(0)
        
        # Price deviation
        if 'NetPriceItem' in self.df_clean.columns and 'Rate_Price' in self.df_clean.columns:
            self.df_clean['Price_Deviation'] = (
                self.df_clean['Rate_Price'] - self.df_clean['NetPriceItem']
            )
        
        # Order processing time
        if 'DelivGIDate' in self.df_clean.columns and 'DocDate' in self.df_clean.columns:
            try:
                mask = self.df_clean['DelivGIDate'].notna() & self.df_clean['DocDate'].notna()
                self.df_clean['Order_Processing_Days'] = np.nan

                if mask.any():
                    pairs = self.df_clean.loc[mask, ['DelivGIDate', 'DocDate']].copy()
                    pairs['DelivGIDate'] = pd.to_datetime(pairs['DelivGIDate'], errors='coerce')
                    pairs['DocDate'] = pd.to_datetime(pairs['DocDate'], errors='coerce')

                    diff_days = (pairs['DelivGIDate'] - pairs['DocDate']).dt.days
                    self.df_clean.loc[mask, 'Order_Processing_Days'] = diff_days
            except Exception as e:
                print(f"Warning: Could not create Order_Processing_Days: {e}")
                self.df_clean['Order_Processing_Days'] = np.nan
    
    def get_sales_metrics(self):
        """Get comprehensive sales metrics"""
        if self.df_clean is None:
            return {}
        
        metrics = {}
        
        if 'NetValueItem' in self.df_clean.columns:
            metrics['total_sales'] = self.df_clean['NetValueItem'].sum()
            metrics['avg_order_value'] = self.df_clean['NetValueItem'].mean()
            metrics['median_order_value'] = self.df_clean['NetValueItem'].median()
            metrics['sales_std'] = self.df_clean['NetValueItem'].std()
        
        if 'OrderQty' in self.df_clean.columns:
            metrics['total_orders'] = len(self.df_clean)
            metrics['total_quantity'] = self.df_clean['OrderQty'].sum()
            metrics['avg_order_quantity'] = self.df_clean['OrderQty'].mean()
        
        if 'Fulfillment_Rate' in self.df_clean.columns:
            metrics['avg_fulfillment_rate'] = self.df_clean['Fulfillment_Rate'].mean() * 100
            metrics['fulfillment_rate_std'] = self.df_clean['Fulfillment_Rate'].std() * 100
        
        if 'Delivery_Delay_Days' in self.df_clean.columns:
            delivery_delays = self.df_clean['Delivery_Delay_Days'].dropna()
            if len(delivery_delays) > 0:
                metrics['avg_delivery_delay'] = delivery_delays.mean()
                metrics['on_time_deliveries'] = (delivery_delays <= 0).sum()
                metrics['late_deliveries'] = (delivery_delays > 0).sum()
                metrics['on_time_percentage'] = (metrics['on_time_deliveries'] / len(delivery_delays)) * 100
        
        return metrics
    
    def get_top_materials(self, n=10):
        """Get top materials by revenue"""
        if self.df_clean is None or 'Material' not in self.df_clean.columns or 'NetValueItem' not in self.df_clean.columns:
            return pd.DataFrame()
        
        return self.df_clean.groupby('Material')['NetValueItem'].sum().nlargest(n).reset_index()
    
    def get_top_customers(self, n=10):
        """Get top customers by revenue"""
        if self.df_clean is None or 'CustName' not in self.df_clean.columns or 'NetValueItem' not in self.df_clean.columns:
            return pd.DataFrame()
        
        return self.df_clean.groupby('CustName')['NetValueItem'].sum().nlargest(n).reset_index()
    
    def get_monthly_sales(self):
        """Get monthly sales trend"""
        if self.df_clean is None or 'DocDate' not in self.df_clean.columns or 'NetValueItem' not in self.df_clean.columns:
            return pd.DataFrame()
        
        try:
            # Ensure DocDate is datetime
            if self.df_clean['DocDate'].dtype != 'datetime64[ns]':
                self.df_clean['DocDate'] = pd.to_datetime(self.df_clean['DocDate'], errors='coerce')
            
            # Filter out null dates
            valid_data = self.df_clean[self.df_clean['DocDate'].notna()]
            
            if len(valid_data) == 0:
                return pd.DataFrame()
            
            monthly_sales = valid_data.groupby(valid_data['DocDate'].dt.to_period('M'))['NetValueItem'].sum()
            return monthly_sales.reset_index()
        except Exception as e:
            print(f"Warning: Could not create monthly sales: {e}")
            return pd.DataFrame()
    
    def get_regional_sales(self):
        """Get sales by region"""
        if self.df_clean is None or 'ShiptoRegionState' not in self.df_clean.columns or 'NetValueItem' not in self.df_clean.columns:
            return pd.DataFrame()
        
        return self.df_clean.groupby('ShiptoRegionState')['NetValueItem'].sum().reset_index()
    
    def get_customer_segmentation(self):
        """Get customer segmentation analysis"""
        if self.df_clean is None or 'CustName' not in self.df_clean.columns:
            return pd.DataFrame()
        
        customer_analysis = self.df_clean.groupby('CustName').agg({
            'NetValueItem': ['sum', 'count', 'mean'],
            'OrderQty': 'sum',
            'Fulfillment_Rate': 'mean'
        }).round(2)
        
        customer_analysis.columns = ['Total Revenue', 'Order Count', 'Avg Revenue', 'Total Quantity', 'Avg Fulfillment Rate']
        
        # Customer segments
        customer_analysis['Customer_Segment'] = pd.cut(
            customer_analysis['Total Revenue'],
            bins=[0, customer_analysis['Total Revenue'].quantile(0.5), 
                  customer_analysis['Total Revenue'].quantile(0.8), float('inf')],
            labels=['Low Value', 'Medium Value', 'High Value']
        )
        
        return customer_analysis
    
    def get_risk_metrics(self):
        """Get risk management metrics"""
        if self.df_clean is None:
            return {}
        
        risk_metrics = {}
        
        # Blocked orders
        if 'BlockStatus' in self.df_clean.columns:
            blocked_orders = (self.df_clean['BlockStatus'].notna() & 
                            (self.df_clean['BlockStatus'] != '') & 
                            (self.df_clean['BlockStatus'] != 'No')).sum()
            risk_metrics['blocked_orders'] = blocked_orders
            risk_metrics['blocked_orders_pct'] = (blocked_orders / len(self.df_clean)) * 100
        
        # Credit issues
        if 'CreditStaus' in self.df_clean.columns:
            credit_issues = (self.df_clean['CreditStaus'].notna() & 
                           (self.df_clean['CreditStaus'] != '') & 
                           (self.df_clean['CreditStaus'] != 'No')).sum()
            risk_metrics['credit_issues'] = credit_issues
            risk_metrics['credit_issues_pct'] = (credit_issues / len(self.df_clean)) * 100
        
        # Late deliveries
        if 'Delivery_Delay_Days' in self.df_clean.columns:
            delivery_delays = self.df_clean['Delivery_Delay_Days'].dropna()
            if len(delivery_delays) > 0:
                late_deliveries = (delivery_delays > 0).sum()
                risk_metrics['late_deliveries'] = late_deliveries
                risk_metrics['late_deliveries_pct'] = (late_deliveries / len(delivery_delays)) * 100
        
        return risk_metrics
    
    def get_operational_metrics(self):
        """Get operational efficiency metrics"""
        if self.df_clean is None:
            return {}
        
        op_metrics = {}
        
        # CSR team performance
        if 'CSRTeam' in self.df_clean.columns:
            team_orders = self.df_clean['CSRTeam'].value_counts()
            op_metrics['top_csr_team'] = team_orders.index[0] if len(team_orders) > 0 else None
            op_metrics['top_team_orders'] = team_orders.iloc[0] if len(team_orders) > 0 else 0
        
        # Order processing time
        if 'Order_Processing_Days' in self.df_clean.columns:
            processing_days = self.df_clean['Order_Processing_Days'].dropna()
            if len(processing_days) > 0:
                op_metrics['avg_processing_days'] = processing_days.mean()
                op_metrics['median_processing_days'] = processing_days.median()
        
        # Confirmation rate
        if 'Confirmation_Rate' in self.df_clean.columns:
            op_metrics['avg_confirmation_rate'] = self.df_clean['Confirmation_Rate'].mean() * 100
        
        return op_metrics
    
    def create_sales_trend_chart(self):
        """Create monthly sales trend chart"""
        monthly_sales = self.get_monthly_sales()
        if monthly_sales.empty:
            return None
        
        fig = px.line(monthly_sales, x='DocDate', y='NetValueItem',
                     title="Monthly Sales Trend",
                     labels={'NetValueItem': 'Sales Value ($)', 'DocDate': 'Month'})
        fig.update_layout(height=400, showlegend=False)
        return fig
    
    def create_regional_sales_chart(self):
        """Create regional sales distribution chart"""
        regional_sales = self.get_regional_sales()
        if regional_sales.empty:
            return None
        
        fig = px.pie(regional_sales, values='NetValueItem', names='ShiptoRegionState',
                    title="Sales by Region")
        fig.update_layout(height=400)
        return fig
    
    def create_top_materials_chart(self, n=10):
        """Create top materials chart"""
        top_materials = self.get_top_materials(n)
        if top_materials.empty:
            return None
        
        fig = px.bar(top_materials, x='Material', y='NetValueItem',
                    title=f"Top {n} Materials by Revenue",
                    labels={'NetValueItem': 'Revenue ($)', 'Material': 'Material'})
        fig.update_xaxes(tickangle=45)
        fig.update_layout(height=400, showlegend=False)
        return fig
    
    def create_top_customers_chart(self, n=10):
        """Create top customers chart"""
        top_customers = self.get_top_customers(n)
        if top_customers.empty:
            return None
        
        fig = px.bar(top_customers, x='CustName', y='NetValueItem',
                    title=f"Top {n} Customers by Revenue",
                    labels={'NetValueItem': 'Revenue ($)', 'CustName': 'Customer'})
        fig.update_xaxes(tickangle=45)
        fig.update_layout(height=400, showlegend=False)
        return fig
    
    def create_delivery_delay_chart(self):
        """Create delivery delay distribution chart"""
        if 'Delivery_Delay_Days' not in self.df_clean.columns:
            return None
        
        delivery_delays = self.df_clean['Delivery_Delay_Days'].dropna()
        if len(delivery_delays) == 0:
            return None
        
        fig = px.histogram(delivery_delays, nbins=30,
                          title="Distribution of Delivery Delays",
                          labels={'value': 'Delay (days)', 'count': 'Number of Orders'})
        fig.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="On-time")
        fig.update_layout(height=400, showlegend=False)
        return fig
    
    def create_fulfillment_rate_chart(self):
        """Create fulfillment rate distribution chart"""
        if 'Fulfillment_Rate' not in self.df_clean.columns:
            return None
        
        fulfillment_rates = self.df_clean['Fulfillment_Rate'].dropna()
        if len(fulfillment_rates) == 0:
            return None
        
        fig = px.histogram(fulfillment_rates, nbins=20,
                          title="Fulfillment Rate Distribution",
                          labels={'value': 'Fulfillment Rate', 'count': 'Number of Orders'})
        fig.update_layout(height=400, showlegend=False)
        return fig
    
    def get_data_summary(self):
        """Get comprehensive data summary"""
        if self.df_clean is None:
            return {}
        
        summary = {
            'shape': self.df_clean.shape,
            'columns': list(self.df_clean.columns),
            'data_types': self.df_clean.dtypes.to_dict(),
            'missing_values': self.df_clean.isnull().sum().to_dict(),
            'numerical_columns': self.df_clean.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': self.df_clean.select_dtypes(include=['object']).columns.tolist(),
            'date_columns': self.df_clean.select_dtypes(include=['datetime64']).columns.tolist()
        }
        
        return summary
    
    def run_complete_analysis(self):
        """Run complete analysis and return all results"""
        if self.df_clean is None:
            return False, "No cleaned data available"
        
        try:
            # Run all analyses
            self.analysis_results['sales_metrics'] = self.get_sales_metrics()
            self.analysis_results['risk_metrics'] = self.get_risk_metrics()
            self.analysis_results['operational_metrics'] = self.get_operational_metrics()
            self.analysis_results['data_summary'] = self.get_data_summary()
            
            return True, "Complete analysis finished successfully"
        except Exception as e:
            return False, f"Error in complete analysis: {str(e)}"
    
    def export_analysis_report(self):
        """Export analysis results to a comprehensive report"""
        if not self.analysis_results:
            return "No analysis results available"
        
        report = []
        report.append("IFF Data Analysis Report")
        report.append("=" * 50)
        report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Data Summary
        if 'data_summary' in self.analysis_results:
            summary = self.analysis_results['data_summary']
            report.append("DATA SUMMARY")
            report.append("-" * 20)
            report.append(f"Dataset shape: {summary['shape']}")
            report.append(f"Total columns: {len(summary['columns'])}")
            report.append(f"Numerical columns: {len(summary['numerical_columns'])}")
            report.append(f"Categorical columns: {len(summary['categorical_columns'])}")
            report.append(f"Date columns: {len(summary['date_columns'])}")
            report.append("")
        
        # Sales Metrics
        if 'sales_metrics' in self.analysis_results:
            metrics = self.analysis_results['sales_metrics']
            report.append("SALES METRICS")
            report.append("-" * 20)
            for key, value in metrics.items():
                if isinstance(value, float):
                    report.append(f"{key.replace('_', ' ').title()}: {value:,.2f}")
                else:
                    report.append(f"{key.replace('_', ' ').title()}: {value:,}")
            report.append("")
        
        # Risk Metrics
        if 'risk_metrics' in self.analysis_results:
            metrics = self.analysis_results['risk_metrics']
            report.append("RISK METRICS")
            report.append("-" * 20)
            for key, value in metrics.items():
                if isinstance(value, float):
                    report.append(f"{key.replace('_', ' ').title()}: {value:.2f}")
                else:
                    report.append(f"{key.replace('_', ' ').title()}: {value:,}")
            report.append("")
        
        return "\n".join(report) 