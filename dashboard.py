"""
Streamlit dashboard for time series analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from config import Config
from data_generator import TimeSeriesGenerator
from hmm_model import HiddenMarkovModel, HMMAnalyzer
from forecasting_models import ARIMAForecaster, ProphetForecaster, LSTMForecaster, AnomalyDetector
from visualization import TimeSeriesVisualizer

# Page configuration
st.set_page_config(
    page_title="Time Series Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'hmm_model' not in st.session_state:
    st.session_state.hmm_model = None
if 'forecasts' not in st.session_state:
    st.session_state.forecasts = {}
if 'anomalies' not in st.session_state:
    st.session_state.anomalies = None

def main():
    """Main dashboard function."""
    
    # Title and description
    st.title("📈 Time Series Analysis Dashboard")
    st.markdown("""
    This dashboard provides comprehensive time series analysis including:
    - Hidden Markov Model (HMM) for regime detection
    - Multiple forecasting methods (ARIMA, Prophet, LSTM)
    - Anomaly detection
    - Interactive visualizations
    """)
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Data generation parameters
    st.sidebar.subheader("Data Generation")
    n_samples = st.sidebar.slider("Number of samples", 100, 2000, 1000)
    noise_level = st.sidebar.slider("Noise level", 0.01, 0.5, 0.1)
    trend_strength = st.sidebar.slider("Trend strength", 0.0, 0.1, 0.02)
    seasonality_strength = st.sidebar.slider("Seasonality strength", 0.0, 1.0, 0.5)
    
    # HMM parameters
    st.sidebar.subheader("HMM Parameters")
    n_components = st.sidebar.selectbox("Number of components", [2, 3, 4], index=0)
    n_iter = st.sidebar.slider("Number of iterations", 50, 200, 100)
    
    # Forecasting parameters
    st.sidebar.subheader("Forecasting")
    forecast_steps = st.sidebar.slider("Forecast steps", 10, 100, 30)
    
    # Generate data button
    if st.sidebar.button("Generate New Data"):
        with st.spinner("Generating time series data..."):
            config = {
                'n_samples': n_samples,
                'noise_level': noise_level,
                'trend_strength': trend_strength,
                'seasonality_strength': seasonality_strength
            }
            
            generator = TimeSeriesGenerator(config)
            st.session_state.data = generator.generate_complex_timeseries(
                include_trend=True,
                include_seasonality=True,
                include_noise=True,
                include_regime_changes=True
            )
            
            st.success("Data generated successfully!")
    
    # Load default data if none exists
    if st.session_state.data is None:
        with st.spinner("Generating default data..."):
            config = {
                'n_samples': n_samples,
                'noise_level': noise_level,
                'trend_strength': trend_strength,
                'seasonality_strength': seasonality_strength
            }
            
            generator = TimeSeriesGenerator(config)
            st.session_state.data = generator.generate_complex_timeseries(
                include_trend=True,
                include_seasonality=True,
                include_noise=True,
                include_regime_changes=True
            )
    
    # Main content
    if st.session_state.data is not None:
        
        # Data overview
        st.header("📊 Data Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Samples", len(st.session_state.data))
        with col2:
            st.metric("Mean Value", f"{st.session_state.data['value'].mean():.4f}")
        with col3:
            st.metric("Std Deviation", f"{st.session_state.data['value'].std():.4f}")
        with col4:
            st.metric("Date Range", f"{(st.session_state.data.index[-1] - st.session_state.data.index[0]).days} days")
        
        # Time series plot
        st.subheader("Time Series Visualization")
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=st.session_state.data.index,
            y=st.session_state.data['value'],
            mode='lines',
            name='Value',
            line=dict(width=2)
        ))
        
        fig.update_layout(
            title="Time Series Data",
            xaxis_title="Time",
            yaxis_title="Value",
            hovermode='x unified',
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Analysis tabs
        tab1, tab2, tab3, tab4 = st.tabs(["HMM Analysis", "Forecasting", "Anomaly Detection", "Model Comparison"])
        
        with tab1:
            hmm_analysis_tab()
        
        with tab2:
            forecasting_tab(forecast_steps)
        
        with tab3:
            anomaly_detection_tab()
        
        with tab4:
            model_comparison_tab()

def hmm_analysis_tab():
    """HMM analysis tab."""
    st.subheader("🔍 Hidden Markov Model Analysis")
    
    if st.button("Run HMM Analysis"):
        with st.spinner("Running HMM analysis..."):
            # Prepare data for HMM
            observations = st.session_state.data['value'].values.reshape(-1, 1)
            
            # Initialize and fit HMM
            hmm_config = {
                'n_components': n_components,
                'n_iter': n_iter,
                'covariance_type': 'diag'
            }
            
            hmm_model = HiddenMarkovModel(hmm_config)
            hmm_model.fit(observations)
            
            # Predict states
            predicted_states = hmm_model.predict(observations)
            state_probabilities = hmm_model.predict_proba(observations)
            
            # Store results
            st.session_state.hmm_model = hmm_model
            
            # Display results
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("HMM Results")
                
                # Model summary
                summary = hmm_model.get_model_summary()
                st.write("**Model Parameters:**")
                st.write(f"- Number of components: {summary['n_components']}")
                st.write(f"- Covariance type: {summary['covariance_type']}")
                
                # Transition matrix
                st.write("**Transition Matrix:**")
                transition_df = pd.DataFrame(
                    summary['transition_matrix'],
                    index=[f'State {i}' for i in range(summary['n_components'])],
                    columns=[f'State {i}' for i in range(summary['n_components'])]
                )
                st.dataframe(transition_df, use_container_width=True)
            
            with col2:
                st.subheader("State Analysis")
                
                # State statistics
                analyzer = HMMAnalyzer(hmm_model)
                regime_stats = analyzer.calculate_regime_statistics(observations)
                
                for state, stats in regime_stats.items():
                    st.write(f"**{state.replace('_', ' ').title()}:**")
                    st.write(f"- Count: {stats['count']} ({stats['percentage']:.1f}%)")
                    st.write(f"- Mean: {stats['mean']:.4f}")
                    st.write(f"- Std: {stats['std']:.4f}")
            
            # Visualization
            st.subheader("HMM Visualization")
            
            # Create subplot
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('Time Series Data', 'Predicted Hidden States'),
                vertical_spacing=0.1
            )
            
            # Add time series
            fig.add_trace(
                go.Scatter(
                    x=st.session_state.data.index,
                    y=st.session_state.data['value'],
                    mode='lines',
                    name='Value',
                    line=dict(width=2)
                ),
                row=1, col=1
            )
            
            # Add predicted states
            fig.add_trace(
                go.Scatter(
                    x=st.session_state.data.index,
                    y=predicted_states,
                    mode='lines',
                    name='Predicted States',
                    line=dict(width=2)
                ),
                row=2, col=1
            )
            
            fig.update_layout(
                height=600,
                showlegend=True,
                template='plotly_white'
            )
            
            st.plotly_chart(fig, use_container_width=True)

def forecasting_tab(forecast_steps):
    """Forecasting analysis tab."""
    st.subheader("🔮 Time Series Forecasting")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        run_arima = st.checkbox("ARIMA", value=True)
    with col2:
        run_prophet = st.checkbox("Prophet", value=True)
    with col3:
        run_lstm = st.checkbox("LSTM", value=False)
    
    if st.button("Run Forecasting Analysis"):
        forecasts = {}
        
        with st.spinner("Running forecasting analysis..."):
            
            if run_arima:
                with st.spinner("Fitting ARIMA model..."):
                    try:
                        arima_model = ARIMAForecaster()
                        arima_model.fit(st.session_state.data['value'])
                        arima_forecast, arima_conf = arima_model.forecast(forecast_steps)
                        forecasts['ARIMA'] = arima_forecast
                        st.success("ARIMA model fitted successfully!")
                    except Exception as e:
                        st.error(f"ARIMA model failed: {str(e)}")
            
            if run_prophet:
                with st.spinner("Fitting Prophet model..."):
                    try:
                        # Prepare data for Prophet
                        prophet_data = pd.DataFrame({
                            'ds': st.session_state.data.index,
                            'y': st.session_state.data['value']
                        })
                        
                        prophet_model = ProphetForecaster()
                        prophet_model.fit(prophet_data)
                        prophet_forecast = prophet_model.forecast(forecast_steps)
                        forecasts['Prophet'] = prophet_forecast['yhat'].tail(forecast_steps).values
                        st.success("Prophet model fitted successfully!")
                    except Exception as e:
                        st.error(f"Prophet model failed: {str(e)}")
            
            if run_lstm:
                with st.spinner("Fitting LSTM model..."):
                    try:
                        lstm_model = LSTMForecaster()
                        lstm_model.fit(st.session_state.data['value'])
                        lstm_forecast = lstm_model.forecast(st.session_state.data['value'], forecast_steps)
                        forecasts['LSTM'] = lstm_forecast
                        st.success("LSTM model fitted successfully!")
                    except Exception as e:
                        st.error(f"LSTM model failed: {str(e)}")
        
        # Store forecasts
        st.session_state.forecasts = forecasts
        
        # Display results
        if forecasts:
            st.subheader("Forecasting Results")
            
            # Create forecast plot
            fig = go.Figure()
            
            # Add historical data
            fig.add_trace(go.Scatter(
                x=st.session_state.data.index,
                y=st.session_state.data['value'],
                mode='lines',
                name='Historical Data',
                line=dict(width=2)
            ))
            
            # Add forecasts
            for model_name, forecast in forecasts.items():
                forecast_index = pd.date_range(
                    start=st.session_state.data.index[-1] + pd.Timedelta(days=1),
                    periods=len(forecast),
                    freq='D'
                )
                
                fig.add_trace(go.Scatter(
                    x=forecast_index,
                    y=forecast,
                    mode='lines',
                    name=f'{model_name} Forecast',
                    line=dict(width=2, dash='dash')
                ))
            
            fig.update_layout(
                title="Time Series Forecasts",
                xaxis_title="Time",
                yaxis_title="Value",
                hovermode='x unified',
                template='plotly_white'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Forecast statistics
            st.subheader("Forecast Statistics")
            
            forecast_df = pd.DataFrame(forecasts)
            forecast_df.index = pd.date_range(
                start=st.session_state.data.index[-1] + pd.Timedelta(days=1),
                periods=len(forecast_df),
                freq='D'
            )
            
            st.dataframe(forecast_df.describe(), use_container_width=True)

def anomaly_detection_tab():
    """Anomaly detection tab."""
    st.subheader("🚨 Anomaly Detection")
    
    contamination = st.slider("Contamination level", 0.01, 0.3, 0.1)
    
    if st.button("Run Anomaly Detection"):
        with st.spinner("Running anomaly detection..."):
            # Initialize anomaly detector
            detector = AnomalyDetector({'contamination': contamination})
            detector.fit(st.session_state.data['value'])
            
            # Detect anomalies
            anomaly_labels, anomaly_scores = detector.detect(st.session_state.data['value'])
            anomaly_indices = detector.get_anomaly_indices(st.session_state.data['value'])
            
            # Store results
            st.session_state.anomalies = anomaly_indices
            
            # Display results
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Total Anomalies", len(anomaly_indices))
                st.metric("Anomaly Rate", f"{len(anomaly_indices) / len(st.session_state.data) * 100:.2f}%")
            
            with col2:
                if anomaly_indices:
                    anomaly_values = st.session_state.data['value'].iloc[anomaly_indices]
                    st.metric("Min Anomaly Value", f"{anomaly_values.min():.4f}")
                    st.metric("Max Anomaly Value", f"{anomaly_values.max():.4f}")
            
            # Visualization
            st.subheader("Anomaly Detection Results")
            
            fig = go.Figure()
            
            # Add normal data
            normal_indices = [i for i in range(len(st.session_state.data)) if i not in anomaly_indices]
            fig.add_trace(go.Scatter(
                x=st.session_state.data.index[normal_indices],
                y=st.session_state.data['value'].iloc[normal_indices],
                mode='lines',
                name='Normal',
                line=dict(width=2)
            ))
            
            # Add anomalies
            if anomaly_indices:
                fig.add_trace(go.Scatter(
                    x=st.session_state.data.index[anomaly_indices],
                    y=st.session_state.data['value'].iloc[anomaly_indices],
                    mode='markers',
                    name='Anomalies',
                    marker=dict(color='red', size=8)
                ))
            
            fig.update_layout(
                title="Anomaly Detection Results",
                xaxis_title="Time",
                yaxis_title="Value",
                hovermode='x unified',
                template='plotly_white'
            )
            
            st.plotly_chart(fig, use_container_width=True)

def model_comparison_tab():
    """Model comparison tab."""
    st.subheader("📊 Model Comparison")
    
    if st.session_state.forecasts:
        st.write("**Forecast Comparison:**")
        
        # Create comparison plot
        fig = go.Figure()
        
        # Add historical data
        fig.add_trace(go.Scatter(
            x=st.session_state.data.index,
            y=st.session_state.data['value'],
            mode='lines',
            name='Historical Data',
            line=dict(width=2)
        ))
        
        # Add forecasts
        for model_name, forecast in st.session_state.forecasts.items():
            forecast_index = pd.date_range(
                start=st.session_state.data.index[-1] + pd.Timedelta(days=1),
                periods=len(forecast),
                freq='D'
            )
            
            fig.add_trace(go.Scatter(
                x=forecast_index,
                y=forecast,
                mode='lines',
                name=f'{model_name}',
                line=dict(width=2, dash='dash')
            ))
        
        fig.update_layout(
            title="Model Comparison",
            xaxis_title="Time",
            yaxis_title="Value",
            hovermode='x unified',
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Model statistics
        st.subheader("Model Statistics")
        
        forecast_df = pd.DataFrame(st.session_state.forecasts)
        forecast_df.index = pd.date_range(
            start=st.session_state.data.index[-1] + pd.Timedelta(days=1),
            periods=len(forecast_df),
            freq='D'
        )
        
        st.dataframe(forecast_df.describe(), use_container_width=True)
        
        # Correlation matrix
        st.subheader("Forecast Correlation")
        correlation_matrix = forecast_df.corr()
        
        fig = px.imshow(
            correlation_matrix,
            text_auto=True,
            aspect="auto",
            title="Forecast Correlation Matrix"
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.info("Please run forecasting analysis first to compare models.")

if __name__ == "__main__":
    main()
