#!/usr/bin/env python3
"""
NCF Hyperparameter Tuning with Random Search (No external dependencies)
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
from datetime import datetime
import os
import json
import logging
from typing import Dict, List, Tuple, Any
import random

warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ncf_hyperparameter_tuning.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class NCFHyperparameterTuner:
    """
    Neural Collaborative Filtering hyperparameter tuner using random search.
    """
    
    def __init__(self, data_path="data", results_path="results"):
        self.data_path = data_path
        self.results_path = results_path
        self.user_mapping = None
        self.item_mapping = None
        self.id_to_user = None
        self.id_to_item = None
        self.n_users = 0
        self.n_items = 0
        self.ratings_df = None
        self.user_ids = None
        self.item_ids = None
        self.ratings = None
        
        os.makedirs(self.results_path, exist_ok=True)
        
    def load_data(self):
        """
        Load the XWines_Slim dataset.
        
        Returns:
            tuple: (ratings_df, wines_df)
        """
        logger.info("Loading XWines_Slim dataset...")
        
        # Load ratings data
        self.ratings_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_150K_ratings.csv"))
        
        # Load wines data (for reference, but won't use features)
        wines_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_1K_wines.csv"))
        
        logger.info(f"Loaded {len(self.ratings_df)} ratings and {len(wines_df)} wines")
        logger.info(f"Rating range: {self.ratings_df['Rating'].min()} - {self.ratings_df['Rating'].max()}")
        logger.info(f"Unique users: {self.ratings_df['UserID'].nunique()}")
        logger.info(f"Unique wines: {self.ratings_df['WineID'].nunique()}")
        
        return self.ratings_df, wines_df
    
    def prepare_data_for_ncf(self):
        """
        Prepare data for Neural Collaborative Filtering.
        """
        logger.info("Preparing data for Neural Collaborative Filtering...")
        
        # Create user and item mappings
        unique_users = sorted(self.ratings_df['UserID'].unique())
        unique_items = sorted(self.ratings_df['WineID'].unique())
        
        self.user_mapping = {user_id: idx for idx, user_id in enumerate(unique_users)}
        self.item_mapping = {item_id: idx for idx, item_id in enumerate(unique_items)}
        
        self.id_to_user = {idx: user_id for user_id, idx in self.user_mapping.items()}
        self.id_to_item = {idx: item_id for item_id, idx in self.item_mapping.items()}
        
        self.n_users = len(unique_users)
        self.n_items = len(unique_items)
        
        # Map user and item IDs to indices
        self.user_ids = self.ratings_df['UserID'].map(self.user_mapping).values
        self.item_ids = self.ratings_df['WineID'].map(self.item_mapping).values
        self.ratings = self.ratings_df['Rating'].values
        
        logger.info(f"Prepared data: {len(self.user_ids)} interactions")
        logger.info(f"Users: {self.n_users}, Items: {self.n_items}")
    
    def create_ncf_model(self, params: Dict[str, Any]) -> keras.Model:
        """
        Create Neural Collaborative Filtering model with given hyperparameters.
        
        Args:
            params: Dictionary of hyperparameters
            
        Returns:
            keras.Model: NCF model
        """
        # Input layers
        user_input = layers.Input(shape=(), name='user_id', dtype=tf.int32)
        item_input = layers.Input(shape=(), name='item_id', dtype=tf.int32)
        
        # Embedding layers
        user_embedding = layers.Embedding(
            input_dim=self.n_users,
            output_dim=params['embedding_size'],
            name='user_embedding'
        )(user_input)
        
        item_embedding = layers.Embedding(
            input_dim=self.n_items,
            output_dim=params['embedding_size'],
            name='item_embedding'
        )(item_input)
        
        # Flatten embeddings
        user_vector = layers.Flatten()(user_embedding)
        item_vector = layers.Flatten()(item_embedding)
        
        # Concatenate user and item vectors
        concat_vector = layers.Concatenate()([user_vector, item_vector])
        
        # Deep neural network
        x = concat_vector
        hidden_units = [params['hidden_units_1'], params['hidden_units_2'], params['hidden_units_3']]
        
        for units in hidden_units:
            x = layers.Dense(units, activation='relu')(x)
            if params['batch_norm']:
                x = layers.BatchNormalization()(x)
            x = layers.Dropout(params['dropout_rate'])(x)
        
        # Output layer
        output = layers.Dense(1, activation='linear', name='rating')(x)
        
        # Create model
        model = keras.Model(inputs=[user_input, item_input], outputs=output)
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=params['learning_rate']),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def calculate_user_metrics(self, predictions: np.ndarray, actual_ratings: np.ndarray, 
                              user_ids: np.ndarray) -> Tuple[float, float]:
        """
        Calculate UserRMSE and UserMAE metrics.
        
        Args:
            predictions: Predicted ratings
            actual_ratings: Actual ratings
            user_ids: User IDs for each prediction
            
        Returns:
            tuple: (UserRMSE, UserMAE)
        """
        user_rmse_scores = []
        user_mae_scores = []
        
        for user_id in np.unique(user_ids):
            user_mask = user_ids == user_id
            user_predictions = predictions[user_mask]
            user_actual = actual_ratings[user_mask]
            
            if len(user_predictions) > 0:
                user_rmse = np.sqrt(mean_squared_error(user_actual, user_predictions))
                user_mae = mean_absolute_error(user_actual, user_predictions)
                user_rmse_scores.append(user_rmse)
                user_mae_scores.append(user_mae)
        
        return np.mean(user_rmse_scores), np.mean(user_mae_scores)
    
    def evaluate_fold(self, model: keras.Model, test_data: Dict, test_ratings: np.ndarray, 
                     test_user_ids: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model on a single fold.
        
        Args:
            model: Trained model
            test_data: Test data dictionary
            test_ratings: True ratings
            test_user_ids: User IDs for test data
            
        Returns:
            dict: Evaluation metrics
        """
        # Make predictions
        predictions = model.predict(test_data, verbose=0).flatten()
        
        # Calculate standard metrics
        rmse = np.sqrt(mean_squared_error(test_ratings, predictions))
        mae = mean_absolute_error(test_ratings, predictions)
        
        # Calculate user-level metrics
        user_rmse, user_mae = self.calculate_user_metrics(predictions, test_ratings, test_user_ids)
        
        return {
            'rmse': rmse,
            'mae': mae,
            'user_rmse': user_rmse,
            'user_mae': user_mae
        }
    
    def cross_validate_trial(self, params: Dict[str, Any], n_folds: int = 5) -> Dict[str, float]:
        """
        Perform cross-validation for a single trial.
        
        Args:
            params: Hyperparameter dictionary
            n_folds: Number of folds
            
        Returns:
            dict: Average metrics across folds
        """
        logger.info(f"Starting trial with hyperparameters: {params}")
        
        # Prepare cross-validation
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        fold_metrics = {
            'rmse': [],
            'mae': [],
            'user_rmse': [],
            'user_mae': []
        }
        
        for fold, (train_idx, test_idx) in enumerate(kf.split(self.user_ids)):
            logger.info(f"Trial, Fold {fold + 1}/{n_folds}")
            
            # Split data
            train_user_ids = self.user_ids[train_idx]
            train_item_ids = self.item_ids[train_idx]
            train_ratings = self.ratings[train_idx]
            
            test_user_ids = self.user_ids[test_idx]
            test_item_ids = self.item_ids[test_idx]
            test_ratings = self.ratings[test_idx]
            
            # Clear session to avoid memory issues
            tf.keras.backend.clear_session()
            
            # Create model for this fold
            model = self.create_ncf_model(params)
            
            # Prepare training data
            train_data = {
                'user_id': train_user_ids,
                'item_id': train_item_ids
            }
            
            test_data = {
                'user_id': test_user_ids,
                'item_id': test_item_ids
            }
            
            # Train model
            model.fit(
                train_data,
                train_ratings,
                validation_data=(test_data, test_ratings),
                epochs=20,
                batch_size=256,
                verbose=0,
                callbacks=[
                    keras.callbacks.EarlyStopping(
                        monitor='val_loss',
                        patience=5,
                        restore_best_weights=True
                    ),
                    keras.callbacks.ReduceLROnPlateau(
                        monitor='val_loss',
                        factor=0.5,
                        patience=3,
                        min_lr=1e-6
                    )
                ]
            )
            
            # Evaluate model
            metrics = self.evaluate_fold(model, test_data, test_ratings, test_user_ids)
            
            # Store metrics
            for metric_name, value in metrics.items():
                fold_metrics[metric_name].append(value)
            
            logger.info(f"Fold {fold + 1} - RMSE: {metrics['rmse']:.4f}, "
                       f"MAE: {metrics['mae']:.4f}, UserRMSE: {metrics['user_rmse']:.4f}, "
                       f"UserMAE: {metrics['user_mae']:.4f}")
        
        # Calculate average metrics
        avg_metrics = {metric: np.mean(values) for metric, values in fold_metrics.items()}
        
        logger.info(f"Trial completed - Average RMSE: {avg_metrics['rmse']:.4f}, "
                   f"Average MAE: {avg_metrics['mae']:.4f}, Average UserRMSE: {avg_metrics['user_rmse']:.4f}, "
                   f"Average UserMAE: {avg_metrics['user_mae']:.4f}")
        
        return avg_metrics
    
    def generate_random_params(self) -> Dict[str, Any]:
        """
        Generate random hyperparameters for a trial.
        
        Returns:
            dict: Random hyperparameter configuration
        """
        return {
            'embedding_size': random.choice([32, 64, 96, 128, 160, 192, 224, 256]),
            'hidden_units_1': random.choice([64, 128, 192, 256, 320, 384, 448, 512]),
            'hidden_units_2': random.choice([32, 64, 96, 128, 160, 192, 224, 256]),
            'hidden_units_3': random.choice([16, 32, 48, 64, 80, 96, 112, 128]),
            'dropout_rate': random.choice([0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]),
            'learning_rate': random.choice([1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2]),
            'batch_norm': random.choice([True, False])
        }
    
    def optimize_hyperparameters(self, n_trials: int = 50, n_folds: int = 5) -> List[Dict[str, Any]]:
        """
        Optimize hyperparameters using random search.
        
        Args:
            n_trials: Number of optimization trials
            n_folds: Number of cross-validation folds
            
        Returns:
            list: List of trial results
        """
        logger.info(f"Starting hyperparameter optimization with {n_trials} trials and {n_folds} folds")
        
        results = []
        
        for trial in range(n_trials):
            logger.info(f"\n{'='*50}")
            logger.info(f"TRIAL {trial + 1}/{n_trials}")
            logger.info(f"{'='*50}")
            
            # Generate random parameters
            params = self.generate_random_params()
            
            # Run cross-validation
            try:
                metrics = self.cross_validate_trial(params, n_folds)
                
                # Store results
                trial_result = {
                    'trial': trial + 1,
                    'params': params,
                    'metrics': metrics
                }
                results.append(trial_result)
                
                logger.info(f"Trial {trial + 1} completed successfully")
                
            except Exception as e:
                logger.error(f"Trial {trial + 1} failed: {str(e)}")
                continue
        
        # Sort results by RMSE (ascending)
        results.sort(key=lambda x: x['metrics']['rmse'])
        
        logger.info(f"\n{'='*50}")
        logger.info("HYPERPARAMETER OPTIMIZATION COMPLETED")
        logger.info(f"{'='*50}")
        
        if results:
            best_result = results[0]
            logger.info(f"Best trial: {best_result['trial']}")
            logger.info(f"Best RMSE: {best_result['metrics']['rmse']:.4f}")
            logger.info(f"Best parameters: {best_result['params']}")
        else:
            logger.error("No successful trials completed!")
        
        return results
    
    def save_results(self, results: List[Dict[str, Any]], filename: str = None):
        """
        Save hyperparameter tuning results to file.
        
        Args:
            results: List of trial results
            filename: Output filename
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"ncf_hyperparameter_tuning_{timestamp}.json"
        
        filepath = os.path.join(self.results_path, filename)
        
        # Save to JSON
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save detailed results to text file
        txt_filename = filename.replace('.json', '.txt')
        txt_filepath = os.path.join(self.results_path, txt_filename)
        
        with open(txt_filepath, 'w') as f:
            f.write("NCF Hyperparameter Tuning Results\n")
            f.write("=" * 50 + "\n\n")
            
            if results:
                best_result = results[0]
                f.write(f"Best Trial: {best_result['trial']}\n")
                f.write(f"Best RMSE: {best_result['metrics']['rmse']:.4f}\n")
                f.write(f"Best Parameters:\n")
                for param, value in best_result['params'].items():
                    f.write(f"  {param}: {value}\n")
                
                f.write(f"\nBest Trial Metrics:\n")
                f.write(f"  Average RMSE: {best_result['metrics']['rmse']:.4f}\n")
                f.write(f"  Average MAE: {best_result['metrics']['mae']:.4f}\n")
                f.write(f"  Average UserRMSE: {best_result['metrics']['user_rmse']:.4f}\n")
                f.write(f"  Average UserMAE: {best_result['metrics']['user_mae']:.4f}\n")
                
                f.write(f"\nAll Trials Summary:\n")
                f.write("-" * 30 + "\n")
                for result in results:
                    f.write(f"Trial {result['trial']}: RMSE={result['metrics']['rmse']:.4f}, "
                           f"MAE={result['metrics']['mae']:.4f}, "
                           f"UserRMSE={result['metrics']['user_rmse']:.4f}, "
                           f"UserMAE={result['metrics']['user_mae']:.4f}\n")
            else:
                f.write("No successful trials completed.\n")
        
        logger.info(f"Results saved to {filepath} and {txt_filepath}")
    
    def run_hyperparameter_tuning(self, n_trials: int = 50, n_folds: int = 5):
        """
        Run the complete hyperparameter tuning pipeline.
        
        Args:
            n_trials: Number of optimization trials
            n_folds: Number of cross-validation folds
            
        Returns:
            list: List of trial results
        """
        logger.info("Starting NCF Hyperparameter Tuning Pipeline")
        logger.info("=" * 50)
        
        # Load and prepare data
        self.load_data()
        self.prepare_data_for_ncf()
        
        # Run optimization
        results = self.optimize_hyperparameters(n_trials, n_folds)
        
        # Save results
        self.save_results(results)
        
        logger.info("Hyperparameter tuning completed successfully!")
        return results

def main():
    """Main function to run hyperparameter tuning."""
    tuner = NCFHyperparameterTuner()
    results = tuner.run_hyperparameter_tuning(n_trials=50, n_folds=5)
    return results

if __name__ == "__main__":
    main()

