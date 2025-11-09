#!/usr/bin/env python3
"""
Demo script for the Time Series Analysis project.
This script demonstrates the key features of the modernized project.
"""

import sys
import os
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from config import Config
from logger import setup_logging
from data_generator import TimeSeriesGenerator
from hmm_model import HiddenMarkovModel, HMMAnalyzer
from forecasting_models import ARIMAForecaster, ProphetForecaster, AnomalyDetector
from visualization import TimeSeriesVisualizer
from checkpoint import ModelCheckpoint, ResultsManager


def main():
    """Run the demo analysis."""
    
    print("=" * 60)
    print("TIME SERIES ANALYSIS PROJECT - DEMO")
    print("=" * 60)
    
    # Setup logging
    logger = setup_logging("INFO", "logs/demo.log")
    logger.info("Starting demo analysis")
    
    try:
        # Load configuration
        print("\n1. Loading configuration...")
        config = Config('config/config.yaml')
        print(f"   Configuration loaded successfully")
        print(f"   Data samples: {config.get('data.n_samples')}")
        print(f"   HMM components: {config.get('models.hmm.n_components')}")
        
        # Generate synthetic data
        print("\n2. Generating synthetic time series data...")
        data_config = config.get_data_config()
        generator = TimeSeriesGenerator(data_config)
        
        data = generator.generate_complex_timeseries(
            include_trend=True,
            include_seasonality=True,
            include_noise=True,
            include_regime_changes=True
        )
        
        print(f"   Generated {len(data)} samples")
        print(f"   Date range: {data.index[0].date()} to {data.index[-1].date()}")
        print(f"   Value range: {data['value'].min():.4f} to {data['value'].max():.4f}")
        
        # Initialize managers
        print("\n3. Initializing managers...")
        checkpoint_manager = ModelCheckpoint("models")
        results_manager = ResultsManager("results")
        
        # HMM Analysis
        print("\n4. Running Hidden Markov Model analysis...")
        observations = data['value'].values.reshape(-1, 1)
        
        hmm_config = config.get_model_config('hmm')
        hmm_model = HiddenMarkovModel(hmm_config)
        hmm_model.fit(observations)
        
        predicted_states = hmm_model.predict(observations)
        state_probabilities = hmm_model.predict_proba(observations)
        
        print(f"   HMM fitted with {hmm_config['n_components']} components")
        print(f"   Log-likelihood score: {hmm_model.score(observations):.4f}")
        
        # Analyze HMM results
        analyzer = HMMAnalyzer(hmm_model)
        regime_stats = analyzer.calculate_regime_statistics(observations)
        duration_stats = analyzer.analyze_regime_duration()
        
        print("   Regime statistics:")
        for state, stats in regime_stats.items():
            print(f"     {state}: {stats['count']} samples ({stats['percentage']:.1f}%)")
        
        # Forecasting
        print("\n5. Running forecasting analysis...")
        forecasts = {}
        
        # ARIMA
        try:
            print("   Fitting ARIMA model...")
            arima_model = ARIMAForecaster()
            arima_model.fit(data['value'])
            arima_forecast, arima_conf = arima_model.forecast(30)
            forecasts['ARIMA'] = arima_forecast
            print(f"     ARIMA: Generated 30-step forecast")
        except Exception as e:
            print(f"     ARIMA failed: {e}")
        
        # Prophet
        try:
            print("   Fitting Prophet model...")
            prophet_data = data.reset_index()
            prophet_data.columns = ['ds', 'y']
            
            prophet_model = ProphetForecaster()
            prophet_model.fit(prophet_data)
            prophet_forecast = prophet_model.forecast(30)
            forecasts['Prophet'] = prophet_forecast['yhat'].tail(30).values
            print(f"     Prophet: Generated 30-step forecast")
        except Exception as e:
            print(f"     Prophet failed: {e}")
        
        # Anomaly Detection
        print("\n6. Running anomaly detection...")
        detector = AnomalyDetector({'contamination': 0.1})
        detector.fit(data['value'])
        
        anomaly_labels, anomaly_scores = detector.detect(data['value'])
        anomaly_indices = detector.get_anomaly_indices(data['value'])
        
        print(f"   Detected {len(anomaly_indices)} anomalies")
        print(f"   Anomaly rate: {len(anomaly_indices) / len(data) * 100:.2f}%")
        
        # Visualization
        print("\n7. Creating visualizations...")
        visualizer = TimeSeriesVisualizer(config.get_visualization_config())
        
        # Save plots
        visualizer.plot_time_series(
            data,
            columns=['value', 'trend', 'seasonality', 'noise'],
            title='Generated Time Series Components',
            save_path='results/time_series_components.png'
        )
        
        visualizer.plot_hmm_results(
            observations.flatten(),
            predicted_states,
            title='HMM Analysis Results',
            save_path='results/hmm_analysis.png'
        )
        
        if forecasts:
            visualizer.plot_forecasts(
                data['value'],
                forecasts,
                title='Time Series Forecasts',
                save_path='results/forecasts.png'
            )
        
        visualizer.plot_anomalies(
            data['value'],
            anomaly_indices,
            title='Anomaly Detection Results',
            save_path='results/anomaly_detection.png'
        )
        
        print("   Visualizations saved to 'results' directory")
        
        # Save results
        print("\n8. Saving results...")
        
        # Save HMM results
        hmm_results = {
            'predicted_states': predicted_states,
            'state_probabilities': state_probabilities,
            'regime_statistics': regime_stats,
            'duration_statistics': duration_stats,
            'model_summary': hmm_model.get_model_summary()
        }
        results_manager.save_results(hmm_results, 'hmm_results')
        
        # Save forecasts
        if forecasts:
            results_manager.save_results(forecasts, 'forecasts')
        
        # Save anomaly results
        anomaly_results = {
            'anomaly_labels': anomaly_labels,
            'anomaly_scores': anomaly_scores,
            'anomaly_indices': anomaly_indices
        }
        results_manager.save_results(anomaly_results, 'anomaly_results')
        
        # Save models
        checkpoint_manager.save_model(hmm_model, 'hmm_model', {'config': hmm_config})
        if forecasts:
            checkpoint_manager.save_model(forecasts, 'forecast_models')
        checkpoint_manager.save_model(detector, 'anomaly_detector')
        
        print("   Results and models saved successfully")
        
        # Summary
        print("\n" + "=" * 60)
        print("DEMO COMPLETED SUCCESSFULLY")
        print("=" * 60)
        print(f"\nSummary:")
        print(f"  - Generated {len(data)} time series samples")
        print(f"  - HMM detected {hmm_config['n_components']} regimes")
        print(f"  - {len(forecasts)} forecasting models fitted")
        print(f"  - {len(anomaly_indices)} anomalies detected")
        print(f"  - Results saved to 'results' directory")
        print(f"  - Models saved to 'models' directory")
        print(f"  - Visualizations saved as PNG files")
        
        print(f"\nNext steps:")
        print(f"  - Run 'streamlit run dashboard.py' for interactive analysis")
        print(f"  - Open 'notebooks/time_series_analysis.ipynb' for detailed exploration")
        print(f"  - Check 'logs/demo.log' for detailed execution log")
        
        logger.info("Demo analysis completed successfully")
        return 0
        
    except Exception as e:
        print(f"\nERROR: Demo failed with error: {e}")
        logger.error(f"Demo failed: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
