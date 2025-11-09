"""
Advanced time series forecasting models including ARIMA, Prophet, and LSTM.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any, List
import logging
from datetime import datetime, timedelta

# Forecasting models
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from prophet import Prophet
import pmdarima as pm

# Deep learning
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Anomaly detection
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .logger import get_logger

logger = get_logger(__name__)


class ARIMAForecaster:
    """ARIMA model for time series forecasting."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize ARIMA forecaster.
        
        Args:
            config: Configuration dictionary for ARIMA parameters
        """
        self.config = config or self._default_config()
        self.model = None
        self.is_fitted = False
        
    def _default_config(self) -> Dict[str, Any]:
        """Default configuration for ARIMA."""
        return {
            'order': (1, 1, 1),
            'seasonal_order': (1, 1, 1, 12),
            'auto_arima': True,
            'max_p': 5,
            'max_q': 5,
            'max_P': 2,
            'max_Q': 2,
            'seasonal': True,
            'stepwise': True
        }
    
    def fit(self, data: pd.Series) -> 'ARIMAForecaster':
        """
        Fit ARIMA model to time series data.
        
        Args:
            data: Time series data
            
        Returns:
            Self for method chaining
        """
        logger.info("Fitting ARIMA model")
        
        if self.config['auto_arima']:
            # Use auto-ARIMA to find optimal parameters
            self.model = pm.auto_arima(
                data,
                max_p=self.config['max_p'],
                max_q=self.config['max_q'],
                max_P=self.config['max_P'],
                max_Q=self.config['max_Q'],
                seasonal=self.config['seasonal'],
                stepwise=self.config['stepwise'],
                suppress_warnings=True
            )
        else:
            # Use specified parameters
            self.model = ARIMA(
                data,
                order=self.config['order'],
                seasonal_order=self.config['seasonal_order']
            ).fit()
        
        self.is_fitted = True
        logger.info("ARIMA model fitting completed")
        return self
    
    def forecast(self, steps: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate forecasts.
        
        Args:
            steps: Number of steps to forecast
            
        Returns:
            Tuple of (forecasts, confidence_intervals)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before forecasting")
        
        if self.config['auto_arima']:
            forecasts, conf_int = self.model.predict(n_periods=steps, return_conf_int=True)
        else:
            forecasts = self.model.forecast(steps=steps)
            conf_int = self.model.get_forecast(steps=steps).conf_int()
        
        logger.info(f"Generated {steps} step forecasts")
        return forecasts, conf_int
    
    def get_model_summary(self) -> str:
        """Get model summary."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting summary")
        
        return str(self.model.summary())


class ProphetForecaster:
    """Prophet model for time series forecasting."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize Prophet forecaster.
        
        Args:
            config: Configuration dictionary for Prophet parameters
        """
        self.config = config or self._default_config()
        self.model = None
        self.is_fitted = False
        
    def _default_config(self) -> Dict[str, Any]:
        """Default configuration for Prophet."""
        return {
            'yearly_seasonality': True,
            'weekly_seasonality': True,
            'daily_seasonality': False,
            'seasonality_mode': 'additive',
            'changepoint_prior_scale': 0.05,
            'seasonality_prior_scale': 10.0
        }
    
    def fit(self, data: pd.DataFrame) -> 'ProphetForecaster':
        """
        Fit Prophet model to time series data.
        
        Args:
            data: DataFrame with 'ds' (datetime) and 'y' (values) columns
            
        Returns:
            Self for method chaining
        """
        logger.info("Fitting Prophet model")
        
        self.model = Prophet(
            yearly_seasonality=self.config['yearly_seasonality'],
            weekly_seasonality=self.config['weekly_seasonality'],
            daily_seasonality=self.config['daily_seasonality'],
            seasonality_mode=self.config['seasonality_mode'],
            changepoint_prior_scale=self.config['changepoint_prior_scale'],
            seasonality_prior_scale=self.config['seasonality_prior_scale']
        )
        
        self.model.fit(data)
        self.is_fitted = True
        logger.info("Prophet model fitting completed")
        return self
    
    def forecast(self, periods: int, freq: str = 'D') -> pd.DataFrame:
        """
        Generate forecasts.
        
        Args:
            periods: Number of periods to forecast
            freq: Frequency of the forecast
            
        Returns:
            DataFrame with forecasts and confidence intervals
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before forecasting")
        
        future = self.model.make_future_dataframe(periods=periods, freq=freq)
        forecast = self.model.predict(future)
        
        logger.info(f"Generated {periods} period forecasts")
        return forecast
    
    def plot_components(self) -> None:
        """Plot model components."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before plotting")
        
        self.model.plot_components()


class LSTMForecaster(nn.Module):
    """LSTM neural network for time series forecasting."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize LSTM forecaster.
        
        Args:
            config: Configuration dictionary for LSTM parameters
        """
        super().__init__()
        self.config = config or self._default_config()
        
        self.lstm = nn.LSTM(
            input_size=self.config['input_size'],
            hidden_size=self.config['hidden_size'],
            num_layers=self.config['num_layers'],
            dropout=self.config['dropout'],
            batch_first=True
        )
        
        self.fc = nn.Linear(self.config['hidden_size'], self.config['output_size'])
        self.dropout = nn.Dropout(self.config['dropout'])
        
    def _default_config(self) -> Dict[str, Any]:
        """Default configuration for LSTM."""
        return {
            'input_size': 1,
            'hidden_size': 64,
            'num_layers': 2,
            'output_size': 1,
            'dropout': 0.2,
            'sequence_length': 50,
            'epochs': 100,
            'batch_size': 32,
            'learning_rate': 0.001
        }
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through LSTM."""
        lstm_out, _ = self.lstm(x)
        lstm_out = self.dropout(lstm_out[:, -1, :])  # Take last output
        output = self.fc(lstm_out)
        return output
    
    def fit(self, data: pd.Series) -> 'LSTMForecaster':
        """
        Fit LSTM model to time series data.
        
        Args:
            data: Time series data
            
        Returns:
            Self for method chaining
        """
        logger.info("Fitting LSTM model")
        
        # Prepare data
        X, y = self._prepare_data(data)
        
        # Create data loader
        dataset = TensorDataset(X, y)
        dataloader = DataLoader(
            dataset, 
            batch_size=self.config['batch_size'], 
            shuffle=True
        )
        
        # Training setup
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.parameters(), lr=self.config['learning_rate'])
        
        # Training loop
        self.train()
        for epoch in range(self.config['epochs']):
            total_loss = 0
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                outputs = self(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            if epoch % 20 == 0:
                logger.info(f"Epoch {epoch}, Loss: {total_loss/len(dataloader):.6f}")
        
        logger.info("LSTM model fitting completed")
        return self
    
    def _prepare_data(self, data: pd.Series) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prepare data for LSTM training."""
        # Normalize data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(data.values.reshape(-1, 1))
        
        # Create sequences
        X, y = [], []
        for i in range(self.config['sequence_length'], len(scaled_data)):
            X.append(scaled_data[i-self.config['sequence_length']:i])
            y.append(scaled_data[i])
        
        return torch.FloatTensor(X), torch.FloatTensor(y)
    
    def forecast(self, data: pd.Series, steps: int) -> np.ndarray:
        """
        Generate forecasts.
        
        Args:
            data: Historical data for forecasting
            steps: Number of steps to forecast
            
        Returns:
            Forecasted values
        """
        self.eval()
        
        # Normalize data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(data.values.reshape(-1, 1))
        
        # Generate forecasts
        forecasts = []
        current_sequence = scaled_data[-self.config['sequence_length']:]
        
        with torch.no_grad():
            for _ in range(steps):
                X = torch.FloatTensor(current_sequence).unsqueeze(0)
                pred = self(X)
                forecasts.append(pred.item())
                
                # Update sequence
                current_sequence = np.append(
                    current_sequence[1:], 
                    pred.item()
                ).reshape(-1, 1)
        
        # Inverse transform
        forecasts = scaler.inverse_transform(np.array(forecasts).reshape(-1, 1))
        
        logger.info(f"Generated {steps} step LSTM forecasts")
        return forecasts.flatten()


class AnomalyDetector:
    """Anomaly detection for time series data."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize anomaly detector.
        
        Args:
            config: Configuration dictionary for anomaly detection parameters
        """
        self.config = config or self._default_config()
        self.model = None
        self.is_fitted = False
        
    def _default_config(self) -> Dict[str, Any]:
        """Default configuration for anomaly detection."""
        return {
            'method': 'isolation_forest',
            'contamination': 0.1,
            'random_state': 42
        }
    
    def fit(self, data: pd.Series) -> 'AnomalyDetector':
        """
        Fit anomaly detection model.
        
        Args:
            data: Time series data
            
        Returns:
            Self for method chaining
        """
        logger.info("Fitting anomaly detection model")
        
        if self.config['method'] == 'isolation_forest':
            self.model = IsolationForest(
                contamination=self.config['contamination'],
                random_state=self.config['random_state']
            )
            
            # Reshape data for sklearn
            X = data.values.reshape(-1, 1)
            self.model.fit(X)
        
        self.is_fitted = True
        logger.info("Anomaly detection model fitting completed")
        return self
    
    def detect(self, data: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies in time series data.
        
        Args:
            data: Time series data
            
        Returns:
            Tuple of (anomaly_labels, anomaly_scores)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before detection")
        
        X = data.values.reshape(-1, 1)
        
        if self.config['method'] == 'isolation_forest':
            anomaly_labels = self.model.predict(X)
            anomaly_scores = self.model.decision_function(X)
            
            # Convert to binary labels (1 = normal, -1 = anomaly)
            anomaly_labels = (anomaly_labels == 1).astype(int)
        
        logger.info(f"Detected {np.sum(anomaly_labels == 0)} anomalies")
        return anomaly_labels, anomaly_scores
    
    def get_anomaly_indices(self, data: pd.Series) -> List[int]:
        """
        Get indices of detected anomalies.
        
        Args:
            data: Time series data
            
        Returns:
            List of anomaly indices
        """
        anomaly_labels, _ = self.detect(data)
        return np.where(anomaly_labels == 0)[0].tolist()


class ModelEnsemble:
    """Ensemble of multiple forecasting models."""
    
    def __init__(self, models: List[Any], weights: Optional[List[float]] = None):
        """
        Initialize model ensemble.
        
        Args:
            models: List of fitted forecasting models
            weights: Optional weights for ensemble (default: equal weights)
        """
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        self.logger = get_logger(__name__)
    
    def forecast(self, steps: int) -> np.ndarray:
        """
        Generate ensemble forecasts.
        
        Args:
            steps: Number of steps to forecast
            
        Returns:
            Weighted ensemble forecasts
        """
        forecasts = []
        
        for model in self.models:
            if hasattr(model, 'forecast'):
                if isinstance(model, LSTMForecaster):
                    # LSTM needs historical data
                    forecast = model.forecast(pd.Series([0] * 100), steps)
                else:
                    forecast, _ = model.forecast(steps)
                forecasts.append(forecast)
        
        # Weighted average
        ensemble_forecast = np.average(forecasts, axis=0, weights=self.weights)
        
        self.logger.info(f"Generated ensemble forecast with {len(self.models)} models")
        return ensemble_forecast
