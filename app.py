import streamlit as st
import pandas as pd
import plotly.express as px
import os

def main():
    st.set_page_config(
        page_title="ATCC Traffic Dashboard",
        page_icon="🚗",
        layout="wide"
    )
    
    st.title("🚗 ATCC Traffic Detection Dashboard")
    st.markdown("### Real-time Traffic Analysis System")
    
    # Check for CSV files
    csv_files = [f for f in os.listdir('.') if f.startswith('traffic_analysis_report') and f.endswith('.csv')]
    
    if csv_files:
        st.sidebar.success(f"📊 Found {len(csv_files)} data files")
        # Load first CSV file
        try:
            df = pd.read_csv(csv_files[0])
            st.success(f"✅ Loaded {csv_files[0]} with {len(df)} records")
        except Exception as e:
            st.error(f"❌ Error loading data: {e}")
            df = create_sample_data()
    else:
        st.info("📝 Demo Mode: Using sample data")
        df = create_sample_data()
    
    # Display metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Detections", len(df))
    with col2:
        st.metric("Vehicle Types", df['vehicle_type'].nunique())
    with col3:
        st.metric("Data Source", "Live" if csv_files else "Demo")
    with col4:
        if 'confidence' in df.columns:
            st.metric("Avg Confidence", f"{df['confidence'].mean():.1%}")
    
    # Charts
    col1, col2 = st.columns(2)
    with col1:
        vehicle_counts = df['vehicle_type'].value_counts()
        fig1 = px.pie(values=vehicle_counts.values, names=vehicle_counts.index, title="Vehicle Distribution")
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        if 'confidence' in df.columns:
            fig2 = px.histogram(df, x='confidence', title="Confidence Distribution", nbins=20)
        else:
            fig2 = px.bar(x=vehicle_counts.index, y=vehicle_counts.values, title="Vehicle Counts")
        st.plotly_chart(fig2, use_container_width=True)
    
    # Data table
    st.subheader("📋 Detection Data")
    display_cols = [col for col in ['vehicle_type', 'confidence', 'source_file', 'timestamp'] if col in df.columns]
    st.dataframe(df[display_cols].head(20), use_container_width=True)

def create_sample_data():
    """Create sample data for demo"""
    sample_data = {
        'vehicle_type': ['car', 'truck', 'motorcycle', 'bus', 'car', 'truck', 'motorcycle', 'car'],
        'confidence': [0.95, 0.87, 0.92, 0.78, 0.96, 0.85, 0.88, 0.91],
        'source_file': ['video1.mp4'] * 8,
        'timestamp': pd.date_range('2024-01-01', periods=8, freq='H')
    }
    return pd.DataFrame(sample_data)

if __name__ == "__main__":
    main()
