"""
Comprehensive visualization module for time series analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional, Dict, Any, List, Tuple
import logging

from .logger import get_logger

logger = get_logger(__name__)


class TimeSeriesVisualizer:
    """Comprehensive visualization class for time series analysis."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize time series visualizer.
        
        Args:
            config: Configuration dictionary for visualization parameters
        """
        self.config = config or self._default_config()
        self._setup_style()
        
    def _default_config(self) -> Dict[str, Any]:
        """Default configuration for visualization."""
        return {
            'figure_size': (12, 8),
            'dpi': 100,
            'style': 'seaborn-v0_8',
            'color_palette': 'husl',
            'font_size': 12,
            'line_width': 2
        }
    
    def _setup_style(self) -> None:
        """Set up matplotlib style."""
        plt.style.use(self.config['style'])
        plt.rcParams['figure.figsize'] = self.config['figure_size']
        plt.rcParams['figure.dpi'] = self.config['dpi']
        plt.rcParams['font.size'] = self.config['font_size']
        sns.set_palette(self.config['color_palette'])
    
    def plot_time_series(
        self, 
        data: pd.DataFrame, 
        columns: Optional[List[str]] = None,
        title: str = "Time Series Plot",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot time series data.
        
        Args:
            data: DataFrame with datetime index
            columns: Columns to plot (default: all numeric columns)
            title: Plot title
            save_path: Optional path to save the plot
        """
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        plt.figure(figsize=self.config['figure_size'])
        
        for col in columns:
            plt.plot(data.index, data[col], label=col, linewidth=self.config['line_width'])
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Time', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.config['dpi'], bbox_inches='tight')
            logger.info(f"Saved plot to {save_path}")
        
        plt.show()
    
    def plot_hmm_results(
        self,
        observations: np.ndarray,
        predicted_states: np.ndarray,
        hidden_states: Optional[np.ndarray] = None,
        title: str = "Hidden Markov Model Results",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot HMM results with observations and predicted states.
        
        Args:
            observations: Observed time series data
            predicted_states: Predicted hidden states
            hidden_states: True hidden states (optional)
            title: Plot title
            save_path: Optional path to save the plot
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        
        # Plot observations
        ax1.plot(observations, label='Observed Returns', linewidth=self.config['line_width'])
        ax1.set_title('Observed Time Series', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Returns', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot states
        ax2.plot(predicted_states, label='Predicted States', linewidth=self.config['line_width'])
        if hidden_states is not None:
            ax2.plot(hidden_states, label='True States', alpha=0.7, linewidth=self.config['line_width'])
        ax2.set_title('Hidden States', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Time', fontsize=12)
        ax2.set_ylabel('State', fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.config['dpi'], bbox_inches='tight')
            logger.info(f"Saved HMM plot to {save_path}")
        
        plt.show()
    
    def plot_forecasts(
        self,
        historical_data: pd.Series,
        forecasts: Dict[str, np.ndarray],
        title: str = "Time Series Forecasts",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot multiple forecasting results.
        
        Args:
            historical_data: Historical time series data
            forecasts: Dictionary of model forecasts
            title: Plot title
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=self.config['figure_size'])
        
        # Plot historical data
        plt.plot(historical_data.index, historical_data.values, 
                label='Historical Data', linewidth=self.config['line_width'])
        
        # Plot forecasts
        forecast_start = len(historical_data)
        for model_name, forecast in forecasts.items():
            forecast_index = pd.date_range(
                start=historical_data.index[-1] + pd.Timedelta(days=1),
                periods=len(forecast),
                freq='D'
            )
            plt.plot(forecast_index, forecast, 
                    label=f'{model_name} Forecast', linewidth=self.config['line_width'])
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Time', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.config['dpi'], bbox_inches='tight')
            logger.info(f"Saved forecast plot to {save_path}")
        
        plt.show()
    
    def plot_decomposition(
        self,
        data: pd.Series,
        model: str = 'additive',
        period: int = 12,
        title: str = "Time Series Decomposition",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot time series decomposition.
        
        Args:
            data: Time series data
            model: Decomposition model ('additive' or 'multiplicative')
            period: Seasonal period
            title: Plot title
            save_path: Optional path to save the plot
        """
        from statsmodels.tsa.seasonal import seasonal_decompose
        
        decomposition = seasonal_decompose(data, model=model, period=period)
        
        fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
        
        decomposition.observed.plot(ax=axes[0], title='Original', linewidth=self.config['line_width'])
        decomposition.trend.plot(ax=axes[1], title='Trend', linewidth=self.config['line_width'])
        decomposition.seasonal.plot(ax=axes[2], title='Seasonal', linewidth=self.config['line_width'])
        decomposition.resid.plot(ax=axes[3], title='Residual', linewidth=self.config['line_width'])
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.config['dpi'], bbox_inches='tight')
            logger.info(f"Saved decomposition plot to {save_path}")
        
        plt.show()
    
    def plot_anomalies(
        self,
        data: pd.Series,
        anomaly_indices: List[int],
        title: str = "Anomaly Detection Results",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot time series with detected anomalies highlighted.
        
        Args:
            data: Time series data
            anomaly_indices: Indices of detected anomalies
            title: Plot title
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=self.config['figure_size'])
        
        # Plot normal data
        normal_indices = [i for i in range(len(data)) if i not in anomaly_indices]
        plt.plot(data.index[normal_indices], data.iloc[normal_indices], 
                'b-', label='Normal', linewidth=self.config['line_width'])
        
        # Plot anomalies
        if anomaly_indices:
            plt.scatter(data.index[anomaly_indices], data.iloc[anomaly_indices], 
                       color='red', s=50, label='Anomalies', zorder=5)
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Time', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.config['dpi'], bbox_inches='tight')
            logger.info(f"Saved anomaly plot to {save_path}")
        
        plt.show()
    
    def plot_correlation_matrix(
        self,
        data: pd.DataFrame,
        title: str = "Correlation Matrix",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot correlation matrix heatmap.
        
        Args:
            data: DataFrame with numeric columns
            title: Plot title
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=(10, 8))
        
        correlation_matrix = data.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5)
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.config['dpi'], bbox_inches='tight')
            logger.info(f"Saved correlation plot to {save_path}")
        
        plt.show()
    
    def create_interactive_plot(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        title: str = "Interactive Time Series Plot"
    ) -> go.Figure:
        """
        Create interactive Plotly plot.
        
        Args:
            data: DataFrame with datetime index
            columns: Columns to plot
            title: Plot title
            
        Returns:
            Plotly figure object
        """
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        fig = go.Figure()
        
        for col in columns:
            fig.add_trace(go.Scatter(
                x=data.index,
                y=data[col],
                mode='lines',
                name=col,
                line=dict(width=self.config['line_width'])
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Time',
            yaxis_title='Value',
            hovermode='x unified',
            template='plotly_white'
        )
        
        logger.info("Created interactive plot")
        return fig
    
    def create_dashboard(
        self,
        data: pd.DataFrame,
        hmm_results: Optional[Dict[str, Any]] = None,
        forecasts: Optional[Dict[str, np.ndarray]] = None,
        anomalies: Optional[List[int]] = None,
        save_path: Optional[str] = None
    ) -> None:
        """
        Create comprehensive dashboard with multiple plots.
        
        Args:
            data: Time series data
            hmm_results: HMM analysis results
            forecasts: Forecasting results
            anomalies: Anomaly detection results
            save_path: Optional path to save the dashboard
        """
        fig = plt.figure(figsize=(16, 12))
        
        # Main time series plot
        ax1 = plt.subplot(3, 2, 1)
        plt.plot(data.index, data['value'], linewidth=self.config['line_width'])
        plt.title('Time Series Data', fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # HMM results
        if hmm_results:
            ax2 = plt.subplot(3, 2, 2)
            plt.plot(hmm_results['predicted_states'], linewidth=self.config['line_width'])
            plt.title('HMM Predicted States', fontweight='bold')
            plt.grid(True, alpha=0.3)
        
        # Forecasts
        if forecasts:
            ax3 = plt.subplot(3, 2, 3)
            plt.plot(data.index, data['value'], label='Historical', linewidth=self.config['line_width'])
            for model_name, forecast in forecasts.items():
                forecast_index = pd.date_range(
                    start=data.index[-1] + pd.Timedelta(days=1),
                    periods=len(forecast),
                    freq='D'
                )
                plt.plot(forecast_index, forecast, label=f'{model_name}', linewidth=self.config['line_width'])
            plt.title('Forecasts', fontweight='bold')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # Anomalies
        if anomalies:
            ax4 = plt.subplot(3, 2, 4)
            normal_indices = [i for i in range(len(data)) if i not in anomalies]
            plt.plot(data.index[normal_indices], data.iloc[normal_indices], 
                    'b-', label='Normal', linewidth=self.config['line_width'])
            plt.scatter(data.index[anomalies], data.iloc[anomalies], 
                       color='red', s=30, label='Anomalies')
            plt.title('Anomaly Detection', fontweight='bold')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # Distribution
        ax5 = plt.subplot(3, 2, 5)
        plt.hist(data['value'], bins=30, alpha=0.7, edgecolor='black')
        plt.title('Value Distribution', fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # Rolling statistics
        ax6 = plt.subplot(3, 2, 6)
        rolling_mean = data['value'].rolling(window=30).mean()
        rolling_std = data['value'].rolling(window=30).std()
        plt.plot(data.index, rolling_mean, label='Rolling Mean', linewidth=self.config['line_width'])
        plt.fill_between(data.index, 
                        rolling_mean - rolling_std, 
                        rolling_mean + rolling_std, 
                        alpha=0.3, label='Rolling Std')
        plt.title('Rolling Statistics', fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.suptitle('Time Series Analysis Dashboard', fontsize=18, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.config['dpi'], bbox_inches='tight')
            logger.info(f"Saved dashboard to {save_path}")
        
        plt.show()
