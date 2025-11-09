"""
Model persistence and checkpoint management for time series analysis.
"""

import os
import pickle
import joblib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union
import logging

from .logger import get_logger

logger = get_logger(__name__)


class ModelCheckpoint:
    """Model checkpoint manager for saving and loading trained models."""
    
    def __init__(self, checkpoint_dir: str = "models"):
        """
        Initialize model checkpoint manager.
        
        Args:
            checkpoint_dir: Directory to store model checkpoints
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger(__name__)
    
    def save_model(
        self, 
        model: Any, 
        model_name: str, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Save a trained model with metadata.
        
        Args:
            model: Trained model object
            model_name: Name for the model file
            metadata: Optional metadata dictionary
            
        Returns:
            Path to saved model file
        """
        model_path = self.checkpoint_dir / f"{model_name}.pkl"
        
        # Prepare save data
        save_data = {
            'model': model,
            'metadata': metadata or {},
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        # Save model
        joblib.dump(save_data, model_path)
        
        self.logger.info(f"Saved model {model_name} to {model_path}")
        return str(model_path)
    
    def load_model(self, model_name: str) -> Dict[str, Any]:
        """
        Load a saved model with metadata.
        
        Args:
            model_name: Name of the model file (without extension)
            
        Returns:
            Dictionary containing model and metadata
        """
        model_path = self.checkpoint_dir / f"{model_name}.pkl"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        
        save_data = joblib.load(model_path)
        
        self.logger.info(f"Loaded model {model_name} from {model_path}")
        return save_data
    
    def list_models(self) -> list:
        """
        List all available model checkpoints.
        
        Returns:
            List of model names
        """
        model_files = list(self.checkpoint_dir.glob("*.pkl"))
        model_names = [f.stem for f in model_files]
        
        self.logger.info(f"Found {len(model_names)} model checkpoints")
        return model_names
    
    def delete_model(self, model_name: str) -> bool:
        """
        Delete a model checkpoint.
        
        Args:
            model_name: Name of the model to delete
            
        Returns:
            True if deleted successfully, False otherwise
        """
        model_path = self.checkpoint_dir / f"{model_name}.pkl"
        
        if model_path.exists():
            model_path.unlink()
            self.logger.info(f"Deleted model checkpoint: {model_name}")
            return True
        else:
            self.logger.warning(f"Model checkpoint not found: {model_name}")
            return False


class ResultsManager:
    """Results manager for saving and loading analysis results."""
    
    def __init__(self, results_dir: str = "results"):
        """
        Initialize results manager.
        
        Args:
            results_dir: Directory to store analysis results
        """
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger(__name__)
    
    def save_results(
        self, 
        results: Dict[str, Any], 
        filename: str,
        format: str = 'pkl'
    ) -> str:
        """
        Save analysis results to file.
        
        Args:
            results: Results dictionary to save
            filename: Name for the results file
            format: File format ('pkl', 'json', 'csv')
            
        Returns:
            Path to saved results file
        """
        if format == 'pkl':
            file_path = self.results_dir / f"{filename}.pkl"
            joblib.dump(results, file_path)
        elif format == 'json':
            file_path = self.results_dir / f"{filename}.json"
            with open(file_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
        elif format == 'csv':
            if isinstance(results, dict) and all(isinstance(v, (list, np.ndarray)) for v in results.values()):
                df = pd.DataFrame(results)
                file_path = self.results_dir / f"{filename}.csv"
                df.to_csv(file_path, index=False)
            else:
                raise ValueError("CSV format requires results to be convertible to DataFrame")
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        self.logger.info(f"Saved results to {file_path}")
        return str(file_path)
    
    def load_results(self, filename: str, format: str = 'pkl') -> Dict[str, Any]:
        """
        Load analysis results from file.
        
        Args:
            filename: Name of the results file (without extension)
            format: File format ('pkl', 'json', 'csv')
            
        Returns:
            Loaded results dictionary
        """
        if format == 'pkl':
            file_path = self.results_dir / f"{filename}.pkl"
            results = joblib.load(file_path)
        elif format == 'json':
            file_path = self.results_dir / f"{filename}.json"
            with open(file_path, 'r') as f:
                results = json.load(f)
        elif format == 'csv':
            file_path = self.results_dir / f"{filename}.csv"
            results = pd.read_csv(file_path).to_dict('list')
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        self.logger.info(f"Loaded results from {file_path}")
        return results
    
    def list_results(self) -> list:
        """
        List all available results files.
        
        Returns:
            List of result filenames
        """
        result_files = []
        for ext in ['pkl', 'json', 'csv']:
            result_files.extend(list(self.results_dir.glob(f"*.{ext}")))
        
        result_names = [f.stem for f in result_files]
        self.logger.info(f"Found {len(result_names)} result files")
        return result_names


class ExperimentTracker:
    """Experiment tracker for managing multiple analysis runs."""
    
    def __init__(self, experiments_dir: str = "experiments"):
        """
        Initialize experiment tracker.
        
        Args:
            experiments_dir: Directory to store experiment data
        """
        self.experiments_dir = Path(experiments_dir)
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger(__name__)
    
    def create_experiment(
        self, 
        experiment_name: str,
        config: Dict[str, Any],
        description: Optional[str] = None
    ) -> str:
        """
        Create a new experiment.
        
        Args:
            experiment_name: Name for the experiment
            config: Configuration dictionary
            description: Optional experiment description
            
        Returns:
            Path to experiment directory
        """
        experiment_path = self.experiments_dir / experiment_name
        experiment_path.mkdir(parents=True, exist_ok=True)
        
        # Save experiment metadata
        metadata = {
            'name': experiment_name,
            'config': config,
            'description': description,
            'created_at': pd.Timestamp.now().isoformat(),
            'status': 'created'
        }
        
        metadata_path = experiment_path / 'metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        self.logger.info(f"Created experiment: {experiment_name}")
        return str(experiment_path)
    
    def save_experiment_results(
        self, 
        experiment_name: str,
        results: Dict[str, Any],
        step: str = 'final'
    ) -> str:
        """
        Save results for an experiment.
        
        Args:
            experiment_name: Name of the experiment
            results: Results dictionary
            step: Step identifier (e.g., 'final', 'epoch_100')
            
        Returns:
            Path to saved results file
        """
        experiment_path = self.experiments_dir / experiment_name
        
        if not experiment_path.exists():
            raise FileNotFoundError(f"Experiment not found: {experiment_name}")
        
        results_path = experiment_path / f"results_{step}.pkl"
        joblib.dump(results, results_path)
        
        # Update experiment status
        self._update_experiment_status(experiment_name, 'completed')
        
        self.logger.info(f"Saved results for experiment {experiment_name} (step: {step})")
        return str(results_path)
    
    def load_experiment_results(
        self, 
        experiment_name: str,
        step: str = 'final'
    ) -> Dict[str, Any]:
        """
        Load results for an experiment.
        
        Args:
            experiment_name: Name of the experiment
            step: Step identifier
            
        Returns:
            Loaded results dictionary
        """
        experiment_path = self.experiments_dir / experiment_name
        results_path = experiment_path / f"results_{step}.pkl"
        
        if not results_path.exists():
            raise FileNotFoundError(f"Results not found for experiment {experiment_name} (step: {step})")
        
        results = joblib.load(results_path)
        
        self.logger.info(f"Loaded results for experiment {experiment_name} (step: {step})")
        return results
    
    def list_experiments(self) -> list:
        """
        List all available experiments.
        
        Returns:
            List of experiment names
        """
        experiment_dirs = [d for d in self.experiments_dir.iterdir() if d.is_dir()]
        experiment_names = [d.name for d in experiment_dirs]
        
        self.logger.info(f"Found {len(experiment_names)} experiments")
        return experiment_names
    
    def get_experiment_info(self, experiment_name: str) -> Dict[str, Any]:
        """
        Get experiment metadata.
        
        Args:
            experiment_name: Name of the experiment
            
        Returns:
            Experiment metadata dictionary
        """
        experiment_path = self.experiments_dir / experiment_name
        metadata_path = experiment_path / 'metadata.json'
        
        if not metadata_path.exists():
            raise FileNotFoundError(f"Experiment metadata not found: {experiment_name}")
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        return metadata
    
    def _update_experiment_status(self, experiment_name: str, status: str) -> None:
        """Update experiment status in metadata."""
        experiment_path = self.experiments_dir / experiment_name
        metadata_path = experiment_path / 'metadata.json'
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        metadata['status'] = status
        metadata['updated_at'] = pd.Timestamp.now().isoformat()
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)


# Import pandas for timestamp handling
import pandas as pd
import numpy as np
