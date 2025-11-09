"""
Main application for time series analysis project.
"""

import sys
import os
import argparse
import logging
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from config import Config
from logger import setup_logging
from data_generator import TimeSeriesGenerator
from hmm_model import HiddenMarkovModel, HMMAnalyzer
from forecasting_models import ARIMAForecaster, ProphetForecaster, LSTMForecaster, AnomalyDetector
from visualization import TimeSeriesVisualizer


def main():
    """Main application function."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Time Series Analysis Project')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                      help='Path to configuration file')
    parser.add_argument('--mode', type=str, choices=['demo', 'hmm', 'forecast', 'anomaly', 'all'],
                      default='demo', help='Analysis mode')
    parser.add_argument('--output', type=str, default='results',
                      help='Output directory for results')
    parser.add_argument('--verbose', action='store_true',
                      help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Load configuration
    try:
        config = Config(args.config)
    except Exception as e:
        print(f"Error loading configuration: {e}")
        return 1
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else config.get('logging.level', 'INFO')
    log_file = config.get('logging.file', 'logs/time_series_analysis.log')
    logger = setup_logging(log_level, log_file)
    
    logger.info("Starting Time Series Analysis Project")
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Configuration: {args.config}")
    
    try:
        # Create output directory
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate or load data
        logger.info("Generating time series data")
        data_config = config.get_data_config()
        generator = TimeSeriesGenerator(data_config)
        
        # Generate complex time series
        data = generator.generate_complex_timeseries(
            include_trend=True,
            include_seasonality=True,
            include_noise=True,
            include_regime_changes=True
        )
        
        # Save generated data
        data_path = output_dir / 'generated_data.csv'
        data.to_csv(data_path)
        logger.info(f"Saved generated data to {data_path}")
        
        # Initialize visualizer
        viz_config = config.get_visualization_config()
        visualizer = TimeSeriesVisualizer(viz_config)
        
        # Run analysis based on mode
        if args.mode in ['demo', 'hmm', 'all']:
            run_hmm_analysis(data, config, visualizer, output_dir, logger)
        
        if args.mode in ['demo', 'forecast', 'all']:
            run_forecasting_analysis(data, config, visualizer, output_dir, logger)
        
        if args.mode in ['demo', 'anomaly', 'all']:
            run_anomaly_detection(data, config, visualizer, output_dir, logger)
        
        logger.info("Analysis completed successfully")
        return 0
        
    except Exception as e:
        logger.error(f"Error during analysis: {e}")
        return 1


def run_hmm_analysis(data, config, visualizer, output_dir, logger):
    """Run HMM analysis."""
    logger.info("Running HMM analysis")
    
    # Prepare data for HMM
    observations = data['value'].values.reshape(-1, 1)
    
    # Initialize and fit HMM
    hmm_config = config.get_model_config('hmm')
    hmm_model = HiddenMarkovModel(hmm_config)
    hmm_model.fit(observations)
    
    # Predict states
    predicted_states = hmm_model.predict(observations)
    state_probabilities = hmm_model.predict_proba(observations)
    
    # Analyze results
    analyzer = HMMAnalyzer(hmm_model)
    regime_stats = analyzer.calculate_regime_statistics(observations)
    duration_stats = analyzer.analyze_regime_duration()
    
    # Save results
    results = {
        'predicted_states': predicted_states,
        'state_probabilities': state_probabilities,
        'regime_statistics': regime_stats,
        'duration_statistics': duration_stats,
        'model_summary': hmm_model.get_model_summary()
    }
    
    import joblib
    joblib.dump(results, output_dir / 'hmm_results.pkl')
    
    # Create visualizations
    visualizer.plot_hmm_results(
        observations.flatten(),
        predicted_states,
        title="HMM Analysis Results",
        save_path=str(output_dir / 'hmm_analysis.png')
    )
    
    logger.info("HMM analysis completed")


def run_forecasting_analysis(data, config, visualizer, output_dir, logger):
    """Run forecasting analysis."""
    logger.info("Running forecasting analysis")
    
    forecasts = {}
    
    # ARIMA forecasting
    try:
        logger.info("Fitting ARIMA model")
        arima_config = config.get_model_config('arima')
        arima_model = ARIMAForecaster(arima_config)
        arima_model.fit(data['value'])
        arima_forecast, arima_conf = arima_model.forecast(30)
        forecasts['ARIMA'] = arima_forecast
        logger.info("ARIMA model fitted successfully")
    except Exception as e:
        logger.warning(f"ARIMA model failed: {e}")
    
    # Prophet forecasting
    try:
        logger.info("Fitting Prophet model")
        prophet_config = config.get_model_config('prophet')
        prophet_model = ProphetForecaster(prophet_config)
        
        # Prepare data for Prophet
        prophet_data = data.reset_index()
        prophet_data.columns = ['ds', 'y']
        
        prophet_model.fit(prophet_data)
        prophet_forecast = prophet_model.forecast(30)
        forecasts['Prophet'] = prophet_forecast['yhat'].tail(30).values
        logger.info("Prophet model fitted successfully")
    except Exception as e:
        logger.warning(f"Prophet model failed: {e}")
    
    # Save results
    if forecasts:
        import joblib
        joblib.dump(forecasts, output_dir / 'forecasts.pkl')
        
        # Create visualization
        visualizer.plot_forecasts(
            data['value'],
            forecasts,
            title="Time Series Forecasts",
            save_path=str(output_dir / 'forecasts.png')
        )
    
    logger.info("Forecasting analysis completed")


def run_anomaly_detection(data, config, visualizer, output_dir, logger):
    """Run anomaly detection analysis."""
    logger.info("Running anomaly detection analysis")
    
    # Initialize anomaly detector
    detector = AnomalyDetector({'contamination': 0.1})
    detector.fit(data['value'])
    
    # Detect anomalies
    anomaly_labels, anomaly_scores = detector.detect(data['value'])
    anomaly_indices = detector.get_anomaly_indices(data['value'])
    
    # Save results
    results = {
        'anomaly_labels': anomaly_labels,
        'anomaly_scores': anomaly_scores,
        'anomaly_indices': anomaly_indices
    }
    
    import joblib
    joblib.dump(results, output_dir / 'anomaly_results.pkl')
    
    # Create visualization
    visualizer.plot_anomalies(
        data['value'],
        anomaly_indices,
        title="Anomaly Detection Results",
        save_path=str(output_dir / 'anomaly_detection.png')
    )
    
    logger.info(f"Detected {len(anomaly_indices)} anomalies")
    logger.info("Anomaly detection analysis completed")


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
