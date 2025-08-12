#!/usr/bin/env python3
"""
IFF Data Analysis Dashboard
A modern, sleek Streamlit application for IFF data analysis, visualization, and insights
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import io
import base64
from PIL import Image
import requests
from io import BytesIO

# Suppress warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="IFF Data Analytics Dashboard",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for IFF branding
def load_css():
    st.markdown("""
    <style>
    /* IFF Brand Colors */
    :root {
        --color-primary: #2A7FF6;
        --color-secondary: #1F5FB8;
        --color-accent: #A0DFAA;
        --color-bg: #FFFFFF;
        --color-surface: #F2F6FC;
        --color-text-primary: #1A1A1A;
        --color-text-secondary: #666666;
        --color-error: #E74C3C;
    }
    
    /* Main container styling */
    .main {
        background-color: var(--color-bg);
        font-family: 'Inter', system-ui, sans-serif;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, var(--color-primary) 0%, var(--color-secondary) 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    
    .main-header h1 {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .main-header p {
        font-size: 1.1rem;
        opacity: 0.9;
    }
    
    /* Card styling */
    .metric-card {
        background: var(--color-surface);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid var(--color-primary);
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
    }
    
    .metric-card h3 {
        color: var(--color-text-primary);
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    
    .metric-card .value {
        font-size: 2rem;
        font-weight: 700;
        color: var(--color-primary);
    }
    
    /* Button styling */
    .stButton > button {
        background: var(--color-primary);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background: var(--color-secondary);
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(42, 127, 246, 0.3);
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: var(--color-surface);
    }
    
    /* File upload styling */
    .stFileUploader > div {
        border: 2px dashed var(--color-primary);
        border-radius: 8px;
        padding: 2rem;
        text-align: center;
        background: rgba(42, 127, 246, 0.05);
    }
    
    /* Success/Error messages */
    .success-message {
        background: var(--color-accent);
        color: #1a1a1a;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #28a745;
    }
    
    .error-message {
        background: #ffe6e6;
        color: var(--color-error);
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid var(--color-error);
    }
    
    /* Chart containers */
    .chart-container {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        margin-bottom: 1.5rem;
    }
    
    /* Data table styling */
    .dataframe {
        font-family: 'Inter', system-ui, sans-serif;
        border-radius: 8px;
        overflow: hidden;
    }
    
    /* Loading animation */
    .loading {
        text-align: center;
        padding: 2rem;
        color: var(--color-text-secondary);
    }
    
    /* Responsive design */
    @media (max-width: 768px) {
        .main-header h1 {
            font-size: 2rem;
        }
        
        .metric-card .value {
            font-size: 1.5rem;
        }
    }
    </style>
    """, unsafe_allow_html=True)

# Load IFF logo (placeholder - replace with actual logo)
def get_iff_logo():
    # For now, we'll create a text-based logo
    # In production, replace this with actual IFF logo
    return """
    <div style="text-align: center; margin-bottom: 1rem;">
        <h2 style="color: var(--color-primary); font-weight: 700; margin: 0;">
            🌿 IFF
        </h2>
        <p style="color: var(--color-text-secondary); font-size: 0.9rem; margin: 0;">
            International Flavors & Fragrances
        </p>
    </div>
    """

# Data Analysis Class (adapted from main_code.py)
class IFFDataAnalyzer:
    def __init__(self, data_path=None):
        self.data_path = data_path
        self.df = None
        self.df_clean = None
        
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
        """Clean the dataset"""
        if self.df is None:
            return False, "No data loaded"
        
        try:
            self.df_clean = self.df.copy()
            
            # Remove duplicates
            initial_rows = len(self.df_clean)
            self.df_clean.drop_duplicates(inplace=True)
            
            # Convert date columns
            date_columns = [
                'DocDate', 'DlvDate', 'GIDate', 'FirstGIDate', 'FirstPlnGI', 'FirstPromDel', 'DelivGIDate',
                'ReqDelDate', 'ShippingDate', 'LastReqDelDate', 'FirstCustReqDelDate',
                'PlannedETADate', 'AODDate', 'ShipmentCrtdDate', 'ConfirmationDate',
                'ERdate', 'CreatedOn', 'oConfirmationDate', 'PricingDate'
            ]
            
            for col in date_columns:
                if col in self.df_clean.columns:
                    self.df_clean[col] = pd.to_datetime(self.df_clean[col], errors='coerce')
            
            # Convert numerical columns
            numerical_columns = [
                'OrderQtyBU', 'OrderQty', 'ConfirmedQty', 'CumulatedConfQty', 'UnconfirmedQty',
                'DeliveredQty', 'NetPriceItem', 'NetValueItem', 'NetWeight', 'OpenSalesOrderQty',
                'NetPriceItemUSD', 'NetPrice', 'PricePerUnit', 'Rate_Price', 'TransitTDays',
                'FixedDtQty'
            ]
            
            for col in numerical_columns:
                if col in self.df_clean.columns:
                    self.df_clean[col] = pd.to_numeric(self.df_clean[col], errors='coerce')
            
            # Create derived columns
            if 'DelivGIDate' in self.df_clean.columns and 'FirstPromDel' in self.df_clean.columns:
                self.df_clean['Delivery_Delay_Days'] = (
                    self.df_clean['DelivGIDate'] - self.df_clean['FirstPromDel']
                ).dt.days
            
            if 'DeliveredQty' in self.df_clean.columns and 'OrderQty' in self.df_clean.columns:
                self.df_clean['Fulfillment_Rate'] = (
                    self.df_clean['DeliveredQty'] / self.df_clean['OrderQty']
                ).fillna(0)
            
            return True, f"Data cleaned successfully! Final shape: {self.df_clean.shape}"
        except Exception as e:
            return False, f"Error cleaning data: {str(e)}"
    
    def get_sales_metrics(self):
        """Get key sales metrics"""
        if self.df_clean is None:
            return {}
        
        metrics = {}
        
        if 'NetValueItem' in self.df_clean.columns:
            metrics['total_sales'] = self.df_clean['NetValueItem'].sum()
            metrics['avg_order_value'] = self.df_clean['NetValueItem'].mean()
        
        if 'OrderQty' in self.df_clean.columns:
            metrics['total_orders'] = len(self.df_clean)
            metrics['total_quantity'] = self.df_clean['OrderQty'].sum()
        
        if 'Fulfillment_Rate' in self.df_clean.columns:
            metrics['avg_fulfillment_rate'] = self.df_clean['Fulfillment_Rate'].mean() * 100
        
        if 'Delivery_Delay_Days' in self.df_clean.columns:
            metrics['avg_delivery_delay'] = self.df_clean['Delivery_Delay_Days'].mean()
        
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
        
        monthly_sales = self.df_clean.groupby(self.df_clean['DocDate'].dt.to_period('M'))['NetValueItem'].sum()
        return monthly_sales.reset_index()
    
    def get_regional_sales(self):
        """Get sales by region"""
        if self.df_clean is None or 'ShiptoRegionState' not in self.df_clean.columns or 'NetValueItem' not in self.df_clean.columns:
            return pd.DataFrame()
        
        return self.df_clean.groupby('ShiptoRegionState')['NetValueItem'].sum().reset_index()

# Initialize session state
if 'analyzer' not in st.session_state:
    st.session_state.analyzer = IFFDataAnalyzer()
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'data_cleaned' not in st.session_state:
    st.session_state.data_cleaned = False

# Load CSS
load_css()

# Main header
st.markdown("""
<div class="main-header">
    <h1>🌿 IFF Data Analytics Dashboard</h1>
    <p>Comprehensive data analysis, visualization, and insights for International Flavors & Fragrances</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown(get_iff_logo(), unsafe_allow_html=True)
    
    st.markdown("### 📊 Data Management")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload IFF Data File",
        type=['csv'],
        help="Upload your IFF data CSV file"
    )
    
    if uploaded_file is not None:
        if st.button("🔄 Load Data", use_container_width=True):
            with st.spinner("Loading data..."):
                success, message = st.session_state.analyzer.load_data(uploaded_file)
                if success:
                    st.session_state.data_loaded = True
                    st.success(message)
                else:
                    st.error(message)
    
    # Load default data
    elif st.button("📁 Load Default Data", use_container_width=True):
        with st.spinner("Loading default data..."):
            success, message = st.session_state.analyzer.load_data('IFF_data.csv')
            if success:
                st.session_state.data_loaded = True
                st.success(message)
            else:
                st.error(message)
    
    # Data cleaning
    if st.session_state.data_loaded and not st.session_state.data_cleaned:
        if st.button("🧹 Clean Data", use_container_width=True):
            with st.spinner("Cleaning data..."):
                success, message = st.session_state.analyzer.clean_data()
                if success:
                    st.session_state.data_cleaned = True
                    st.success(message)
                else:
                    st.error(message)
    
    st.markdown("---")
    st.markdown("### 📈 Analysis Sections")
    
    # Navigation
    page = st.radio(
        "Select Analysis Section:",
        ["🏠 Dashboard Overview", "💰 Sales & Revenue", "📦 Order & Delivery", 
         "👥 Customer Analysis", "⚠️ Risk Management", "📊 Data Explorer"]
    )

# Main content
if not st.session_state.data_loaded:
    st.markdown("""
    <div style="text-align: center; padding: 4rem;">
        <h2>Welcome to IFF Data Analytics</h2>
        <p>Please upload your data file or load the default dataset to begin analysis.</p>
        <div style="margin-top: 2rem;">
            <p>📊 <strong>Supported Features:</strong></p>
            <ul style="text-align: left; display: inline-block;">
                <li>Data cleaning and preprocessing</li>
                <li>Sales and revenue analysis</li>
                <li>Order and delivery performance</li>
                <li>Customer behavior insights</li>
                <li>Risk management assessment</li>
                <li>Interactive visualizations</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)

elif not st.session_state.data_cleaned:
    st.warning("⚠️ Please clean the data before proceeding with analysis.")
    if st.button("🧹 Clean Data Now"):
        with st.spinner("Cleaning data..."):
            success, message = st.session_state.analyzer.clean_data()
            if success:
                st.session_state.data_cleaned = True
                st.success(message)
            else:
                st.error(message)

else:
    # Dashboard Overview
    if page == "🏠 Dashboard Overview":
        st.markdown("## 📊 Dashboard Overview")
        
        # Key metrics
        metrics = st.session_state.analyzer.get_sales_metrics()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Total Sales</h3>
                <div class="value">${metrics.get('total_sales', 0):,.0f}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Total Orders</h3>
                <div class="value">{metrics.get('total_orders', 0):,}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Avg Order Value</h3>
                <div class="value">${metrics.get('avg_order_value', 0):,.0f}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Fulfillment Rate</h3>
                <div class="value">{metrics.get('avg_fulfillment_rate', 0):.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📈 Monthly Sales Trend")
            monthly_sales = st.session_state.analyzer.get_monthly_sales()
            if not monthly_sales.empty:
                fig = px.line(monthly_sales, x='DocDate', y='NetValueItem', 
                            title="Monthly Sales Trend",
                            labels={'NetValueItem': 'Sales Value ($)', 'DocDate': 'Month'})
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 🌍 Regional Sales Distribution")
            regional_sales = st.session_state.analyzer.get_regional_sales()
            if not regional_sales.empty:
                fig = px.pie(regional_sales, values='NetValueItem', names='ShiptoRegionState',
                           title="Sales by Region")
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        # Top performers
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🏆 Top Materials by Revenue")
            top_materials = st.session_state.analyzer.get_top_materials(10)
            if not top_materials.empty:
                fig = px.bar(top_materials, x='Material', y='NetValueItem',
                           title="Top 10 Materials by Revenue",
                           labels={'NetValueItem': 'Revenue ($)', 'Material': 'Material'})
                fig.update_xaxes(tickangle=45)
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 👥 Top Customers by Revenue")
            top_customers = st.session_state.analyzer.get_top_customers(10)
            if not top_customers.empty:
                fig = px.bar(top_customers, x='CustName', y='NetValueItem',
                           title="Top 10 Customers by Revenue",
                           labels={'NetValueItem': 'Revenue ($)', 'CustName': 'Customer'})
                fig.update_xaxes(tickangle=45)
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

    # Sales & Revenue Analysis
    elif page == "💰 Sales & Revenue":
        st.markdown("## 💰 Sales & Revenue Analysis")
        
        # Sales metrics
        metrics = st.session_state.analyzer.get_sales_metrics()
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Sales", f"${metrics.get('total_sales', 0):,.0f}")
        with col2:
            st.metric("Average Order Value", f"${metrics.get('avg_order_value', 0):,.0f}")
        with col3:
            st.metric("Total Quantity", f"{metrics.get('total_quantity', 0):,.0f}")
        
        # Detailed analysis
        st.markdown("### 📊 Sales Performance Details")
        
        # Material analysis
        if 'Material' in st.session_state.analyzer.df_clean.columns:
            st.markdown("#### Material Performance")
            material_sales = st.session_state.analyzer.df_clean.groupby('Material').agg({
                'NetValueItem': ['sum', 'count', 'mean'],
                'OrderQty': 'sum'
            }).round(2)
            material_sales.columns = ['Total Revenue', 'Order Count', 'Avg Revenue', 'Total Quantity']
            st.dataframe(material_sales.sort_values('Total Revenue', ascending=False).head(20))
        
        # Customer analysis
        if 'CustName' in st.session_state.analyzer.df_clean.columns:
            st.markdown("#### Customer Performance")
            customer_sales = st.session_state.analyzer.df_clean.groupby('CustName').agg({
                'NetValueItem': ['sum', 'count', 'mean'],
                'OrderQty': 'sum'
            }).round(2)
            customer_sales.columns = ['Total Revenue', 'Order Count', 'Avg Revenue', 'Total Quantity']
            st.dataframe(customer_sales.sort_values('Total Revenue', ascending=False).head(20))

    # Order & Delivery Performance
    elif page == "📦 Order & Delivery":
        st.markdown("## 📦 Order & Delivery Performance")
        
        # Delivery metrics
        if 'Delivery_Delay_Days' in st.session_state.analyzer.df_clean.columns:
            delivery_delays = st.session_state.analyzer.df_clean['Delivery_Delay_Days'].dropna()
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Average Delivery Delay", f"{delivery_delays.mean():.1f} days")
            with col2:
                st.metric("On-time Deliveries", f"{(delivery_delays <= 0).sum()}")
            with col3:
                st.metric("Late Deliveries", f"{(delivery_delays > 0).sum()}")
            
            # Delivery delay distribution
            st.markdown("### 📊 Delivery Delay Distribution")
            fig = px.histogram(delivery_delays, nbins=30, 
                             title="Distribution of Delivery Delays",
                             labels={'value': 'Delay (days)', 'count': 'Number of Orders'})
            fig.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="On-time")
            st.plotly_chart(fig, use_container_width=True)
        
        # Fulfillment analysis
        if 'Fulfillment_Rate' in st.session_state.analyzer.df_clean.columns:
            st.markdown("### 📈 Fulfillment Rate Analysis")
            fulfillment_rates = st.session_state.analyzer.df_clean['Fulfillment_Rate'].dropna()
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.histogram(fulfillment_rates, nbins=20,
                                 title="Fulfillment Rate Distribution",
                                 labels={'value': 'Fulfillment Rate', 'count': 'Number of Orders'})
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Fulfillment by material
                if 'Material' in st.session_state.analyzer.df_clean.columns:
                    material_fulfillment = st.session_state.analyzer.df_clean.groupby('Material')['Fulfillment_Rate'].mean().sort_values(ascending=False)
                    fig = px.bar(x=material_fulfillment.head(10).index, y=material_fulfillment.head(10).values,
                               title="Top 10 Materials by Fulfillment Rate",
                               labels={'x': 'Material', 'y': 'Fulfillment Rate'})
                    fig.update_xaxes(tickangle=45)
                    st.plotly_chart(fig, use_container_width=True)

    # Customer Analysis
    elif page == "👥 Customer Analysis":
        st.markdown("## 👥 Customer Analysis")
        
        if 'CustName' in st.session_state.analyzer.df_clean.columns:
            # Customer segmentation
            customer_analysis = st.session_state.analyzer.df_clean.groupby('CustName').agg({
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
            
            st.markdown("### 📊 Customer Segmentation")
            segment_summary = customer_analysis['Customer_Segment'].value_counts()
            fig = px.pie(values=segment_summary.values, names=segment_summary.index,
                        title="Customer Distribution by Value Segment")
            st.plotly_chart(fig, use_container_width=True)
            
            # Top customers table
            st.markdown("### 🏆 Top Customers Analysis")
            st.dataframe(customer_analysis.sort_values('Total Revenue', ascending=False).head(20))
            
            # Customer behavior analysis
            if 'DocDate' in st.session_state.analyzer.df_clean.columns:
                st.markdown("### 📈 Customer Order Trends")
                customer_trends = st.session_state.analyzer.df_clean.groupby([
                    st.session_state.analyzer.df_clean['DocDate'].dt.to_period('M'), 'CustName'
                ])['NetValueItem'].sum().unstack(fill_value=0)
                
                fig = px.line(customer_trends, title="Monthly Sales by Top Customers")
                st.plotly_chart(fig, use_container_width=True)

    # Risk Management
    elif page == "⚠️ Risk Management":
        st.markdown("## ⚠️ Risk Management")
        
        # Risk indicators
        risk_metrics = {}
        
        # Blocked orders
        if 'BlockStatus' in st.session_state.analyzer.df_clean.columns:
            blocked_orders = (st.session_state.analyzer.df_clean['BlockStatus'].notna() & 
                            (st.session_state.analyzer.df_clean['BlockStatus'] != '') & 
                            (st.session_state.analyzer.df_clean['BlockStatus'] != 'No')).sum()
            risk_metrics['Blocked Orders'] = blocked_orders
        
        # Credit issues
        if 'CreditStaus' in st.session_state.analyzer.df_clean.columns:
            credit_issues = (st.session_state.analyzer.df_clean['CreditStaus'].notna() & 
                           (st.session_state.analyzer.df_clean['CreditStaus'] != '') & 
                           (st.session_state.analyzer.df_clean['CreditStaus'] != 'No')).sum()
            risk_metrics['Credit Issues'] = credit_issues
        
        # Late deliveries
        if 'Delivery_Delay_Days' in st.session_state.analyzer.df_clean.columns:
            late_deliveries = (st.session_state.analyzer.df_clean['Delivery_Delay_Days'] > 0).sum()
            risk_metrics['Late Deliveries'] = late_deliveries
        
        # Display risk metrics
        if risk_metrics:
            col1, col2, col3 = st.columns(len(risk_metrics))
            for i, (metric, value) in enumerate(risk_metrics.items()):
                with [col1, col2, col3][i]:
                    st.metric(metric, value)
        
        # Risk analysis charts
        if 'Delivery_Delay_Days' in st.session_state.analyzer.df_clean.columns:
            st.markdown("### 📊 Delivery Risk Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Delivery delay by material
                material_delays = st.session_state.analyzer.df_clean.groupby('Material')['Delivery_Delay_Days'].mean().sort_values(ascending=False)
                fig = px.bar(x=material_delays.head(10).index, y=material_delays.head(10).values,
                           title="Top 10 Materials by Average Delivery Delay",
                           labels={'x': 'Material', 'y': 'Average Delay (days)'})
                fig.update_xaxes(tickangle=45)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Delivery delay by customer
                customer_delays = st.session_state.analyzer.df_clean.groupby('CustName')['Delivery_Delay_Days'].mean().sort_values(ascending=False)
                fig = px.bar(x=customer_delays.head(10).index, y=customer_delays.head(10).values,
                           title="Top 10 Customers by Average Delivery Delay",
                           labels={'x': 'Customer', 'y': 'Average Delay (days)'})
                fig.update_xaxes(tickangle=45)
                st.plotly_chart(fig, use_container_width=True)

    # Data Explorer
    elif page == "📊 Data Explorer":
        st.markdown("## 📊 Data Explorer")
        
        # Data overview
        st.markdown("### 📋 Dataset Overview")
        st.write(f"**Shape:** {st.session_state.analyzer.df_clean.shape}")
        st.write(f"**Columns:** {len(st.session_state.analyzer.df_clean.columns)}")
        
        # Column selector
        st.markdown("### 🔍 Column Analysis")
        selected_column = st.selectbox("Select a column to analyze:", st.session_state.analyzer.df_clean.columns)
        
        if selected_column:
            col_data = st.session_state.analyzer.df_clean[selected_column]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 📊 Column Statistics")
                st.write(f"**Data Type:** {col_data.dtype}")
                st.write(f"**Non-null Count:** {col_data.count()}")
                st.write(f"**Null Count:** {col_data.isnull().sum()}")
                
                if col_data.dtype in ['int64', 'float64']:
                    st.write(f"**Mean:** {col_data.mean():.2f}")
                    st.write(f"**Median:** {col_data.median():.2f}")
                    st.write(f"**Std:** {col_data.std():.2f}")
                    st.write(f"**Min:** {col_data.min()}")
                    st.write(f"**Max:** {col_data.max()}")
            
            with col2:
                st.markdown("#### 📈 Distribution")
                if col_data.dtype in ['int64', 'float64']:
                    fig = px.histogram(col_data.dropna(), title=f"Distribution of {selected_column}")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    value_counts = col_data.value_counts().head(10)
                    fig = px.bar(x=value_counts.index, y=value_counts.values,
                               title=f"Top 10 Values in {selected_column}")
                    fig.update_xaxes(tickangle=45)
                    st.plotly_chart(fig, use_container_width=True)
        
        # Data table
        st.markdown("### 📄 Raw Data")
        rows_to_show = st.slider("Number of rows to display:", 10, 100, 50)
        st.dataframe(st.session_state.analyzer.df_clean.head(rows_to_show))
        
        # Download data
        st.markdown("### 💾 Download Data")
        csv = st.session_state.analyzer.df_clean.to_csv(index=False)
        st.download_button(
            label="📥 Download Cleaned Data as CSV",
            data=csv,
            file_name="iff_cleaned_data.csv",
            mime="text/csv"
        )

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: var(--color-text-secondary); padding: 1rem;">
    <p>🌿 IFF Data Analytics Dashboard | Built with Streamlit</p>
    <p>International Flavors & Fragrances</p>
</div>
""", unsafe_allow_html=True) 