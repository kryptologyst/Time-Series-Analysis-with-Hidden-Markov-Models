"""
Time Series Analysis with Hidden Markov Models

A comprehensive, modernized time series analysis project featuring:
- Hidden Markov Models (HMM) for regime detection
- Advanced forecasting methods (ARIMA, Prophet, LSTM)
- Anomaly detection using Isolation Forest
- Interactive Streamlit dashboard
- Comprehensive visualization capabilities
- Modern Python architecture with type hints and logging

Author: AI Assistant
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"
__email__ = "ai@example.com"

# Import main modules
from .config import Config
from .logger import setup_logging, get_logger
from .data_generator import TimeSeriesGenerator
from .hmm_model import HiddenMarkovModel, HMMAnalyzer
from .forecasting_models import (
    ARIMAForecaster, 
    ProphetForecaster, 
    LSTMForecaster, 
    AnomalyDetector,
    ModelEnsemble
)
from .visualization import TimeSeriesVisualizer
from .checkpoint import ModelCheckpoint, ResultsManager, ExperimentTracker

__all__ = [
    # Configuration and logging
    'Config',
    'setup_logging',
    'get_logger',
    
    # Data generation
    'TimeSeriesGenerator',
    
    # HMM models
    'HiddenMarkovModel',
    'HMMAnalyzer',
    
    # Forecasting models
    'ARIMAForecaster',
    'ProphetForecaster',
    'LSTMForecaster',
    'AnomalyDetector',
    'ModelEnsemble',
    
    # Visualization
    'TimeSeriesVisualizer',
    
    # Checkpoint management
    'ModelCheckpoint',
    'ResultsManager',
    'ExperimentTracker',
]
