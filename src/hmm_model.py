"""
Hidden Markov Model implementation for time series analysis.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any, List
from hmmlearn import hmm
import logging

from .logger import get_logger

logger = get_logger(__name__)


class HiddenMarkovModel:
    """Enhanced Hidden Markov Model for time series analysis."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize HMM model.
        
        Args:
            config: Configuration dictionary for HMM parameters
        """
        self.config = config or self._default_config()
        self.model = None
        self.is_fitted = False
        self.predicted_states = None
        self.state_probabilities = None
        
    def _default_config(self) -> Dict[str, Any]:
        """Default configuration for HMM."""
        return {
            'n_components': 2,
            'covariance_type': 'diag',
            'n_iter': 100,
            'random_state': 42
        }
    
    def fit(self, observations: np.ndarray) -> 'HiddenMarkovModel':
        """
        Fit the HMM model to observations.
        
        Args:
            observations: Input observations (n_samples, n_features)
            
        Returns:
            Self for method chaining
        """
        logger.info(f"Fitting HMM with {self.config['n_components']} components")
        
        # Initialize and fit model
        self.model = hmm.GaussianHMM(
            n_components=self.config['n_components'],
            covariance_type=self.config['covariance_type'],
            n_iter=self.config['n_iter'],
            random_state=self.config['random_state']
        )
        
        self.model.fit(observations)
        self.is_fitted = True
        
        logger.info("HMM fitting completed successfully")
        return self
    
    def predict(self, observations: np.ndarray) -> np.ndarray:
        """
        Predict hidden states using Viterbi algorithm.
        
        Args:
            observations: Input observations
            
        Returns:
            Predicted hidden states
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        self.predicted_states = self.model.predict(observations)
        logger.info(f"Predicted {len(self.predicted_states)} hidden states")
        return self.predicted_states
    
    def predict_proba(self, observations: np.ndarray) -> np.ndarray:
        """
        Predict state probabilities.
        
        Args:
            observations: Input observations
            
        Returns:
            State probabilities for each observation
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        self.state_probabilities = self.model.predict_proba(observations)
        logger.info(f"Computed state probabilities for {len(observations)} observations")
        return self.state_probabilities
    
    def score(self, observations: np.ndarray) -> float:
        """
        Compute log-likelihood of observations.
        
        Args:
            observations: Input observations
            
        Returns:
            Log-likelihood score
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before scoring")
        
        score = self.model.score(observations)
        logger.info(f"Computed log-likelihood score: {score:.4f}")
        return score
    
    def get_transition_matrix(self) -> np.ndarray:
        """
        Get transition probability matrix.
        
        Returns:
            Transition probability matrix
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before accessing parameters")
        
        return self.model.transmat_
    
    def get_emission_means(self) -> np.ndarray:
        """
        Get emission means for each state.
        
        Returns:
            Emission means
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before accessing parameters")
        
        return self.model.means_
    
    def get_emission_covars(self) -> np.ndarray:
        """
        Get emission covariances for each state.
        
        Returns:
            Emission covariances
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before accessing parameters")
        
        return self.model.covars_
    
    def get_model_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive model summary.
        
        Returns:
            Dictionary with model parameters and statistics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting summary")
        
        summary = {
            'n_components': self.config['n_components'],
            'covariance_type': self.config['covariance_type'],
            'transition_matrix': self.get_transition_matrix(),
            'emission_means': self.get_emission_means(),
            'emission_covars': self.get_emission_covars(),
            'is_fitted': self.is_fitted
        }
        
        return summary
    
    def detect_regime_changes(self, threshold: float = 0.5) -> List[int]:
        """
        Detect regime change points in the time series.
        
        Args:
            threshold: Probability threshold for regime change detection
            
        Returns:
            List of regime change indices
        """
        if self.state_probabilities is None:
            raise ValueError("Must call predict_proba before detecting regime changes")
        
        # Find points where state probabilities cross threshold
        regime_changes = []
        for i in range(1, len(self.state_probabilities)):
            if abs(self.state_probabilities[i, 0] - self.state_probabilities[i-1, 0]) > threshold:
                regime_changes.append(i)
        
        logger.info(f"Detected {len(regime_changes)} regime changes")
        return regime_changes
    
    def save_model(self, filepath: str) -> None:
        """
        Save fitted model to file.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        import joblib
        joblib.dump(self.model, filepath)
        logger.info(f"Saved HMM model to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load fitted model from file.
        
        Args:
            filepath: Path to load the model from
        """
        import joblib
        self.model = joblib.load(filepath)
        self.is_fitted = True
        logger.info(f"Loaded HMM model from {filepath}")


class HMMAnalyzer:
    """Analyzer for HMM results and time series patterns."""
    
    def __init__(self, hmm_model: HiddenMarkovModel):
        """
        Initialize HMM analyzer.
        
        Args:
            hmm_model: Fitted HMM model
        """
        self.hmm_model = hmm_model
        self.logger = get_logger(__name__)
    
    def analyze_regime_duration(self) -> Dict[str, Any]:
        """
        Analyze duration of different regimes.
        
        Returns:
            Dictionary with regime duration statistics
        """
        if self.hmm_model.predicted_states is None:
            raise ValueError("Must predict states before analyzing regime duration")
        
        states = self.hmm_model.predicted_states
        durations = []
        current_state = states[0]
        current_duration = 1
        
        for i in range(1, len(states)):
            if states[i] == current_state:
                current_duration += 1
            else:
                durations.append((current_state, current_duration))
                current_state = states[i]
                current_duration = 1
        
        durations.append((current_state, current_duration))
        
        # Calculate statistics
        state_durations = {}
        for state, duration in durations:
            if state not in state_durations:
                state_durations[state] = []
            state_durations[state].append(duration)
        
        statistics = {}
        for state, durations_list in state_durations.items():
            statistics[f'state_{state}'] = {
                'mean_duration': np.mean(durations_list),
                'std_duration': np.std(durations_list),
                'min_duration': np.min(durations_list),
                'max_duration': np.max(durations_list),
                'count': len(durations_list)
            }
        
        self.logger.info("Analyzed regime duration statistics")
        return statistics
    
    def calculate_regime_statistics(self, observations: np.ndarray) -> Dict[str, Any]:
        """
        Calculate statistics for each regime.
        
        Args:
            observations: Input observations
            
        Returns:
            Dictionary with regime statistics
        """
        if self.hmm_model.predicted_states is None:
            raise ValueError("Must predict states before calculating regime statistics")
        
        states = self.hmm_model.predicted_states
        statistics = {}
        
        for state in range(self.hmm_model.config['n_components']):
            state_mask = states == state
            state_observations = observations[state_mask]
            
            if len(state_observations) > 0:
                statistics[f'state_{state}'] = {
                    'count': len(state_observations),
                    'percentage': len(state_observations) / len(observations) * 100,
                    'mean': np.mean(state_observations),
                    'std': np.std(state_observations),
                    'min': np.min(state_observations),
                    'max': np.max(state_observations)
                }
        
        self.logger.info("Calculated regime statistics")
        return statistics
