"""
Unit tests for time series analysis project.
"""

import unittest
import numpy as np
import pandas as pd
import sys
import os
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from config import Config
from data_generator import TimeSeriesGenerator
from hmm_model import HiddenMarkovModel, HMMAnalyzer
from forecasting_models import ARIMAForecaster, ProphetForecaster, AnomalyDetector
from visualization import TimeSeriesVisualizer


class TestConfig(unittest.TestCase):
    """Test configuration management."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = Config('config/config.yaml')
    
    def test_config_loading(self):
        """Test configuration loading."""
        self.assertIsNotNone(self.config._config)
        self.assertIn('data', self.config._config)
        self.assertIn('models', self.config._config)
    
    def test_get_method(self):
        """Test configuration get method."""
        n_samples = self.config.get('data.n_samples')
        self.assertIsInstance(n_samples, int)
        self.assertGreater(n_samples, 0)
    
    def test_get_data_config(self):
        """Test data configuration retrieval."""
        data_config = self.config.get_data_config()
        self.assertIn('n_samples', data_config)
        self.assertIn('noise_level', data_config)
    
    def test_get_model_config(self):
        """Test model configuration retrieval."""
        hmm_config = self.config.get_model_config('hmm')
        self.assertIn('n_components', hmm_config)
        self.assertIn('covariance_type', hmm_config)


class TestTimeSeriesGenerator(unittest.TestCase):
    """Test time series data generation."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'n_samples': 100,
            'noise_level': 0.1,
            'trend_strength': 0.02,
            'seasonality_period': 12,
            'seasonality_strength': 0.5,
            'start_date': '2020-01-01'
        }
        self.generator = TimeSeriesGenerator(self.config)
    
    def test_generate_trend(self):
        """Test trend generation."""
        trend = self.generator.generate_trend(100, 0.02)
        self.assertEqual(len(trend), 100)
        self.assertGreater(trend[-1], trend[0])  # Positive trend
    
    def test_generate_seasonality(self):
        """Test seasonality generation."""
        seasonality = self.generator.generate_seasonality(100, 12, 0.5)
        self.assertEqual(len(seasonality), 100)
        self.assertAlmostEqual(np.mean(seasonality), 0, places=1)
    
    def test_generate_noise(self):
        """Test noise generation."""
        noise = self.generator.generate_noise(100, 0.1)
        self.assertEqual(len(noise), 100)
        self.assertAlmostEqual(np.mean(noise), 0, places=1)
    
    def test_generate_hmm_data(self):
        """Test HMM data generation."""
        observations, hidden_states = self.generator.generate_hmm_data(100)
        self.assertEqual(len(observations), 100)
        self.assertEqual(len(hidden_states), 100)
        self.assertEqual(observations.shape[1], 1)  # Single feature
    
    def test_generate_complex_timeseries(self):
        """Test complex time series generation."""
        data = self.generator.generate_complex_timeseries(100)
        self.assertIsInstance(data, pd.DataFrame)
        self.assertEqual(len(data), 100)
        self.assertIn('value', data.columns)
        self.assertIn('trend', data.columns)
        self.assertIn('seasonality', data.columns)
        self.assertIn('noise', data.columns)


class TestHiddenMarkovModel(unittest.TestCase):
    """Test Hidden Markov Model implementation."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'n_components': 2,
            'covariance_type': 'diag',
            'n_iter': 50,
            'random_state': 42
        }
        self.hmm_model = HiddenMarkovModel(self.config)
        
        # Generate test data
        generator = TimeSeriesGenerator()
        self.observations, self.hidden_states = generator.generate_hmm_data(200)
    
    def test_hmm_initialization(self):
        """Test HMM initialization."""
        self.assertIsNone(self.hmm_model.model)
        self.assertFalse(self.hmm_model.is_fitted)
    
    def test_hmm_fitting(self):
        """Test HMM fitting."""
        self.hmm_model.fit(self.observations)
        self.assertTrue(self.hmm_model.is_fitted)
        self.assertIsNotNone(self.hmm_model.model)
    
    def test_hmm_prediction(self):
        """Test HMM prediction."""
        self.hmm_model.fit(self.observations)
        predicted_states = self.hmm_model.predict(self.observations)
        
        self.assertEqual(len(predicted_states), len(self.observations))
        self.assertTrue(all(state in [0, 1] for state in predicted_states))
    
    def test_hmm_probabilities(self):
        """Test HMM state probabilities."""
        self.hmm_model.fit(self.observations)
        state_probabilities = self.hmm_model.predict_proba(self.observations)
        
        self.assertEqual(state_probabilities.shape, (len(self.observations), 2))
        self.assertTrue(np.allclose(np.sum(state_probabilities, axis=1), 1.0))
    
    def test_hmm_scoring(self):
        """Test HMM scoring."""
        self.hmm_model.fit(self.observations)
        score = self.hmm_model.score(self.observations)
        
        self.assertIsInstance(score, float)
        self.assertLess(score, 0)  # Log-likelihood should be negative


class TestHMMAnalyzer(unittest.TestCase):
    """Test HMM analyzer functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        config = {'n_components': 2, 'covariance_type': 'diag', 'n_iter': 50}
        self.hmm_model = HiddenMarkovModel(config)
        
        # Generate and fit test data
        generator = TimeSeriesGenerator()
        self.observations, _ = generator.generate_hmm_data(200)
        self.hmm_model.fit(self.observations)
        self.hmm_model.predict(self.observations)
        
        self.analyzer = HMMAnalyzer(self.hmm_model)
    
    def test_regime_statistics(self):
        """Test regime statistics calculation."""
        stats = self.analyzer.calculate_regime_statistics(self.observations)
        
        self.assertIn('state_0', stats)
        self.assertIn('state_1', stats)
        self.assertIn('count', stats['state_0'])
        self.assertIn('mean', stats['state_0'])
    
    def test_regime_duration(self):
        """Test regime duration analysis."""
        duration_stats = self.analyzer.analyze_regime_duration()
        
        self.assertIn('state_0', duration_stats)
        self.assertIn('state_1', duration_stats)
        self.assertIn('mean_duration', duration_stats['state_0'])


class TestARIMAForecaster(unittest.TestCase):
    """Test ARIMA forecasting."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'order': (1, 1, 1),
            'auto_arima': False
        }
        self.arima_model = ARIMAForecaster(self.config)
        
        # Generate test data
        generator = TimeSeriesGenerator({'n_samples': 100})
        self.data = generator.generate_complex_timeseries(100)['value']
    
    def test_arima_initialization(self):
        """Test ARIMA initialization."""
        self.assertIsNone(self.arima_model.model)
        self.assertFalse(self.arima_model.is_fitted)
    
    def test_arima_fitting(self):
        """Test ARIMA fitting."""
        self.arima_model.fit(self.data)
        self.assertTrue(self.arima_model.is_fitted)
        self.assertIsNotNone(self.arima_model.model)
    
    def test_arima_forecasting(self):
        """Test ARIMA forecasting."""
        self.arima_model.fit(self.data)
        forecast, conf_int = self.arima_model.forecast(10)
        
        self.assertEqual(len(forecast), 10)
        self.assertEqual(len(conf_int), 10)


class TestProphetForecaster(unittest.TestCase):
    """Test Prophet forecasting."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'yearly_seasonality': True,
            'weekly_seasonality': False,
            'daily_seasonality': False
        }
        self.prophet_model = ProphetForecaster(self.config)
        
        # Generate test data
        generator = TimeSeriesGenerator({'n_samples': 100})
        data = generator.generate_complex_timeseries(100)
        self.prophet_data = pd.DataFrame({
            'ds': data.index,
            'y': data['value']
        })
    
    def test_prophet_initialization(self):
        """Test Prophet initialization."""
        self.assertIsNone(self.prophet_model.model)
        self.assertFalse(self.prophet_model.is_fitted)
    
    def test_prophet_fitting(self):
        """Test Prophet fitting."""
        self.prophet_model.fit(self.prophet_data)
        self.assertTrue(self.prophet_model.is_fitted)
        self.assertIsNotNone(self.prophet_model.model)
    
    def test_prophet_forecasting(self):
        """Test Prophet forecasting."""
        self.prophet_model.fit(self.prophet_data)
        forecast = self.prophet_model.forecast(10)
        
        self.assertIn('yhat', forecast.columns)
        self.assertEqual(len(forecast), 110)  # 100 historical + 10 forecast


class TestAnomalyDetector(unittest.TestCase):
    """Test anomaly detection."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'method': 'isolation_forest',
            'contamination': 0.1,
            'random_state': 42
        }
        self.detector = AnomalyDetector(self.config)
        
        # Generate test data
        generator = TimeSeriesGenerator({'n_samples': 100})
        self.data = generator.generate_complex_timeseries(100)['value']
    
    def test_detector_initialization(self):
        """Test anomaly detector initialization."""
        self.assertIsNone(self.detector.model)
        self.assertFalse(self.detector.is_fitted)
    
    def test_detector_fitting(self):
        """Test anomaly detector fitting."""
        self.detector.fit(self.data)
        self.assertTrue(self.detector.is_fitted)
        self.assertIsNotNone(self.detector.model)
    
    def test_anomaly_detection(self):
        """Test anomaly detection."""
        self.detector.fit(self.data)
        anomaly_labels, anomaly_scores = self.detector.detect(self.data)
        
        self.assertEqual(len(anomaly_labels), len(self.data))
        self.assertEqual(len(anomaly_scores), len(self.data))
        self.assertTrue(all(label in [0, 1] for label in anomaly_labels))
    
    def test_anomaly_indices(self):
        """Test anomaly indices retrieval."""
        self.detector.fit(self.data)
        anomaly_indices = self.detector.get_anomaly_indices(self.data)
        
        self.assertIsInstance(anomaly_indices, list)
        self.assertTrue(all(0 <= idx < len(self.data) for idx in anomaly_indices))


class TestTimeSeriesVisualizer(unittest.TestCase):
    """Test visualization functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'figure_size': (10, 6),
            'dpi': 100,
            'style': 'seaborn-v0_8',
            'color_palette': 'husl'
        }
        self.visualizer = TimeSeriesVisualizer(self.config)
        
        # Generate test data
        generator = TimeSeriesGenerator({'n_samples': 50})
        self.data = generator.generate_complex_timeseries(50)
    
    def test_visualizer_initialization(self):
        """Test visualizer initialization."""
        self.assertEqual(self.visualizer.config['figure_size'], (10, 6))
        self.assertEqual(self.visualizer.config['dpi'], 100)
    
    def test_interactive_plot_creation(self):
        """Test interactive plot creation."""
        fig = self.visualizer.create_interactive_plot(
            self.data,
            columns=['value'],
            title='Test Plot'
        )
        
        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.data), 1)


if __name__ == '__main__':
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [
        TestConfig,
        TestTimeSeriesGenerator,
        TestHiddenMarkovModel,
        TestHMMAnalyzer,
        TestARIMAForecaster,
        TestProphetForecaster,
        TestAnomalyDetector,
        TestTimeSeriesVisualizer
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success rate: {(result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100:.1f}%")
    print(f"{'='*50}")
