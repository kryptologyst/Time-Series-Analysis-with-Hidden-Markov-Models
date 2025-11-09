"""
Data generation module for creating synthetic time series data.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any
from datetime import datetime, timedelta
import logging

from .logger import get_logger

logger = get_logger(__name__)


class TimeSeriesGenerator:
    """Generator for synthetic time series data with various patterns."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize time series generator.
        
        Args:
            config: Configuration dictionary for data generation
        """
        self.config = config or self._default_config()
        self.random_state = np.random.RandomState(42)
    
    def _default_config(self) -> Dict[str, Any]:
        """Default configuration for data generation."""
        return {
            'n_samples': 1000,
            'n_features': 1,
            'noise_level': 0.1,
            'trend_strength': 0.02,
            'seasonality_period': 12,
            'seasonality_strength': 0.5,
            'start_date': '2020-01-01'
        }
    
    def generate_trend(self, n_samples: int, trend_strength: float = 0.02) -> np.ndarray:
        """
        Generate linear trend component.
        
        Args:
            n_samples: Number of samples
            trend_strength: Strength of the trend
            
        Returns:
            Trend component array
        """
        return np.linspace(0, trend_strength * n_samples, n_samples)
    
    def generate_seasonality(
        self, 
        n_samples: int, 
        period: int = 12, 
        strength: float = 0.5
    ) -> np.ndarray:
        """
        Generate seasonal component.
        
        Args:
            n_samples: Number of samples
            period: Seasonal period
            strength: Strength of seasonality
            
        Returns:
            Seasonal component array
        """
        t = np.arange(n_samples)
        return strength * np.sin(2 * np.pi * t / period)
    
    def generate_noise(self, n_samples: int, noise_level: float = 0.1) -> np.ndarray:
        """
        Generate random noise component.
        
        Args:
            n_samples: Number of samples
            noise_level: Standard deviation of noise
            
        Returns:
            Noise component array
        """
        return self.random_state.normal(0, noise_level, n_samples)
    
    def generate_hmm_data(
        self, 
        n_samples: int = 300,
        n_states: int = 2,
        state_means: Optional[list] = None,
        state_stds: Optional[list] = None,
        transition_probs: Optional[list] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate time series data with hidden Markov model structure.
        
        Args:
            n_samples: Number of samples
            n_states: Number of hidden states
            state_means: Mean values for each state
            state_stds: Standard deviations for each state
            transition_probs: Transition probabilities between states
            
        Returns:
            Tuple of (observations, hidden_states)
        """
        if state_means is None:
            state_means = [0.02, -0.02]  # Bull and Bear market
        if state_stds is None:
            state_stds = [0.01, 0.02]
        if transition_probs is None:
            transition_probs = [0.7, 0.3]  # Probability of staying in each state
        
        # Generate hidden states
        hidden_states = self.random_state.choice(
            range(n_states), 
            size=n_samples, 
            p=transition_probs
        )
        
        # Generate observations based on hidden states
        observations = np.array([
            self.random_state.normal(state_means[state], state_stds[state])
            for state in hidden_states
        ]).reshape(-1, 1)
        
        logger.info(f"Generated HMM data with {n_samples} samples and {n_states} states")
        return observations, hidden_states
    
    def generate_complex_timeseries(
        self,
        n_samples: Optional[int] = None,
        include_trend: bool = True,
        include_seasonality: bool = True,
        include_noise: bool = True,
        include_regime_changes: bool = False
    ) -> pd.DataFrame:
        """
        Generate complex time series with multiple components.
        
        Args:
            n_samples: Number of samples (uses config default if None)
            include_trend: Whether to include trend component
            include_seasonality: Whether to include seasonal component
            include_noise: Whether to include noise component
            include_regime_changes: Whether to include regime changes
            
        Returns:
            DataFrame with time series data
        """
        n_samples = n_samples or self.config['n_samples']
        
        # Generate base components
        trend = self.generate_trend(n_samples, self.config['trend_strength']) if include_trend else 0
        seasonality = self.generate_seasonality(
            n_samples, 
            self.config['seasonality_period'], 
            self.config['seasonality_strength']
        ) if include_seasonality else 0
        noise = self.generate_noise(n_samples, self.config['noise_level']) if include_noise else 0
        
        # Combine components
        values = trend + seasonality + noise
        
        # Add regime changes if requested
        if include_regime_changes:
            regime_changes = self._generate_regime_changes(n_samples)
            values += regime_changes
        
        # Create DataFrame with datetime index
        start_date = pd.to_datetime(self.config['start_date'])
        dates = pd.date_range(start=start_date, periods=n_samples, freq='D')
        
        df = pd.DataFrame({
            'value': values,
            'trend': trend,
            'seasonality': seasonality,
            'noise': noise
        }, index=dates)
        
        logger.info(f"Generated complex time series with {n_samples} samples")
        return df
    
    def _generate_regime_changes(self, n_samples: int) -> np.ndarray:
        """Generate regime change component."""
        # Random regime changes
        n_changes = self.random_state.poisson(3)  # Average 3 regime changes
        change_points = self.random_state.choice(
            range(50, n_samples - 50), 
            size=n_changes, 
            replace=False
        )
        
        regime_changes = np.zeros(n_samples)
        for i, change_point in enumerate(change_points):
            regime_strength = self.random_state.uniform(-0.1, 0.1)
            regime_changes[change_point:] += regime_strength
        
        return regime_changes
    
    def save_data(self, data: pd.DataFrame, filename: str) -> None:
        """
        Save generated data to file.
        
        Args:
            data: DataFrame to save
            filename: Output filename
        """
        filepath = f"data/{filename}"
        data.to_csv(filepath)
        logger.info(f"Saved data to {filepath}")
    
    def load_data(self, filename: str) -> pd.DataFrame:
        """
        Load data from file.
        
        Args:
            filename: Input filename
            
        Returns:
            Loaded DataFrame
        """
        filepath = f"data/{filename}"
        data = pd.read_csv(filepath, index_col=0, parse_dates=True)
        logger.info(f"Loaded data from {filepath}")
        return data
