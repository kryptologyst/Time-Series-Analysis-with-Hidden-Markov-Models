# Time Series Analysis with Hidden Markov Models

A comprehensive, modernized time series analysis project featuring Hidden Markov Models (HMM), advanced forecasting methods, anomaly detection, and interactive visualizations.

## Features

- **Hidden Markov Models**: Regime detection and state analysis using HMM with Viterbi algorithm
- **Advanced Forecasting**: Multiple methods including ARIMA, Prophet, and LSTM neural networks
- **Anomaly Detection**: Isolation Forest-based anomaly detection for time series data
- **Interactive Dashboard**: Streamlit-based web interface for comprehensive analysis
- **Synthetic Data Generation**: Realistic time series with trends, seasonality, and regime changes
- **Modern Architecture**: Type hints, comprehensive logging, configuration management, and unit tests

## Project Structure

```
├── src/                          # Source code modules
│   ├── config.py                # Configuration management
│   ├── logger.py                # Logging setup
│   ├── data_generator.py        # Synthetic data generation
│   ├── hmm_model.py            # Hidden Markov Model implementation
│   ├── forecasting_models.py   # ARIMA, Prophet, LSTM models
│   └── visualization.py        # Plotting and visualization
├── config/                       # Configuration files
│   └── config.yaml              # Main configuration
├── data/                        # Data storage
├── models/                      # Saved model files
├── notebooks/                   # Jupyter notebooks
│   └── time_series_analysis.ipynb
├── tests/                       # Unit tests
│   └── test_time_series_analysis.py
├── results/                     # Analysis results
├── dashboard.py                 # Streamlit dashboard
├── main.py                      # Main application
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kryptologyst/Time-Series-Analysis-with-Hidden-Markov-Models.git
   cd Time-Series-Analysis-with-Hidden-Markov-Models
   ```

2. **Create virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation**:
   ```bash
   python -c "import numpy, pandas, hmmlearn, statsmodels, prophet; print('All dependencies installed successfully')"
   ```

## Quick Start

### 1. Command Line Interface

Run the main application with different analysis modes:

```bash
# Run complete analysis (default)
python main.py

# Run only HMM analysis
python main.py --mode hmm

# Run only forecasting
python main.py --mode forecast

# Run only anomaly detection
python main.py --mode anomaly

# Run with custom configuration
python main.py --config config/config.yaml --output results/

# Enable verbose logging
python main.py --verbose
```

### 2. Interactive Dashboard

Launch the Streamlit dashboard:

```bash
streamlit run dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501` with:
- Interactive data generation controls
- Real-time HMM analysis
- Multiple forecasting methods
- Anomaly detection visualization
- Model comparison tools

### 3. Jupyter Notebook

Open the included notebook for detailed analysis:

```bash
jupyter notebook notebooks/time_series_analysis.ipynb
```

## Usage Examples

### Basic HMM Analysis

```python
from src.config import Config
from src.data_generator import TimeSeriesGenerator
from src.hmm_model import HiddenMarkovModel, HMMAnalyzer

# Load configuration
config = Config('config/config.yaml')

# Generate synthetic data
generator = TimeSeriesGenerator(config.get_data_config())
data = generator.generate_complex_timeseries(include_regime_changes=True)

# Fit HMM model
hmm_model = HiddenMarkovModel(config.get_model_config('hmm'))
observations = data['value'].values.reshape(-1, 1)
hmm_model.fit(observations)

# Predict hidden states
predicted_states = hmm_model.predict(observations)

# Analyze results
analyzer = HMMAnalyzer(hmm_model)
regime_stats = analyzer.calculate_regime_statistics(observations)
print(f"HMM log-likelihood: {hmm_model.score(observations):.4f}")
```

### Forecasting with Multiple Methods

```python
from src.forecasting_models import ARIMAForecaster, ProphetForecaster

# ARIMA forecasting
arima_model = ARIMAForecaster()
arima_model.fit(data['value'])
arima_forecast, arima_conf = arima_model.forecast(30)

# Prophet forecasting
prophet_data = pd.DataFrame({
    'ds': data.index,
    'y': data['value']
})
prophet_model = ProphetForecaster()
prophet_model.fit(prophet_data)
prophet_forecast = prophet_model.forecast(30)

# Compare forecasts
forecasts = {
    'ARIMA': arima_forecast,
    'Prophet': prophet_forecast['yhat'].tail(30).values
}
```

### Anomaly Detection

```python
from src.forecasting_models import AnomalyDetector

# Initialize detector
detector = AnomalyDetector({'contamination': 0.1})
detector.fit(data['value'])

# Detect anomalies
anomaly_labels, anomaly_scores = detector.detect(data['value'])
anomaly_indices = detector.get_anomaly_indices(data['value'])

print(f"Detected {len(anomaly_indices)} anomalies")
```

## Configuration

The project uses YAML configuration files for easy customization. Key configuration sections:

### Data Generation (`config/config.yaml`)

```yaml
data:
  n_samples: 1000
  noise_level: 0.1
  trend_strength: 0.02
  seasonality_period: 12
  seasonality_strength: 0.5
```

### Model Parameters

```yaml
models:
  hmm:
    n_components: 2
    covariance_type: "diag"
    n_iter: 100
  
  arima:
    order: [1, 1, 1]
    seasonal_order: [1, 1, 1, 12]
    auto_arima: true
  
  prophet:
    yearly_seasonality: true
    weekly_seasonality: true
    daily_seasonality: false
```

## Testing

Run the comprehensive test suite:

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python tests/test_time_series_analysis.py

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html
```

## Model Performance

The project includes multiple state-of-the-art methods:

### Hidden Markov Models
- **Purpose**: Regime detection and state analysis
- **Algorithm**: Gaussian HMM with Viterbi decoding
- **Features**: Transition probabilities, emission parameters, state duration analysis

### Forecasting Methods
- **ARIMA**: Auto-ARIMA with seasonal components
- **Prophet**: Facebook's forecasting tool with trend and seasonality
- **LSTM**: Deep learning approach with neural networks

### Anomaly Detection
- **Method**: Isolation Forest
- **Features**: Configurable contamination level, anomaly scoring

## Visualization

The project includes comprehensive visualization capabilities:

- **Time Series Plots**: Multiple components (trend, seasonality, noise)
- **HMM Results**: Hidden states and regime changes
- **Forecasting**: Multi-model comparison with confidence intervals
- **Anomaly Detection**: Highlighted anomalies in time series
- **Interactive Dashboards**: Plotly-based interactive plots
- **Comprehensive Dashboard**: All analysis results in one view

## Dependencies

### Core Libraries
- `numpy>=1.24.0`: Numerical computing
- `pandas>=2.0.0`: Data manipulation
- `scipy>=1.10.0`: Scientific computing

### Time Series Analysis
- `statsmodels>=0.14.0`: Statistical models
- `pmdarima>=2.0.0`: Auto-ARIMA
- `prophet>=1.1.0`: Facebook Prophet
- `hmmlearn>=0.3.0`: Hidden Markov Models

### Machine Learning
- `scikit-learn>=1.3.0`: Machine learning
- `torch>=2.0.0`: PyTorch for LSTM

### Visualization
- `matplotlib>=3.7.0`: Basic plotting
- `seaborn>=0.12.0`: Statistical visualization
- `plotly>=5.15.0`: Interactive plots
- `streamlit>=1.25.0`: Web dashboard

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt
pip install pytest pytest-cov black flake8 mypy

# Run code formatting
black src/ tests/

# Run linting
flake8 src/ tests/

# Run type checking
mypy src/
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{time_series_analysis_hmm,
  title={Time Series Analysis with Hidden Markov Models},
  author={Kryptologyst},
  year={2025},
  url={https://github.com/kryptologyst/Time-Series-Analysis-with-Hidden-Markov-Models}
}
```

## Acknowledgments

- Original HMM implementation inspired by the hmmlearn library
- Forecasting methods based on established statistical and machine learning techniques
- Visualization components built on matplotlib, seaborn, and plotly
- Dashboard framework provided by Streamlit

## Support

For questions, issues, or contributions:

- Create an issue on GitHub
- Check the documentation in the `notebooks/` directory
- Review the test cases in `tests/` for usage examples

## Changelog

### Version 1.0.0
- Initial release with HMM, forecasting, and anomaly detection
- Streamlit dashboard implementation
- Comprehensive test suite
- Modern Python architecture with type hints and logging
- Configuration management system
# Time-Series-Analysis-with-Hidden-Markov-Models
