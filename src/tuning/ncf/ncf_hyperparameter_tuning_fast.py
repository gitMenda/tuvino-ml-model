#!/usr/bin/env python3
"""
Fast NCF Hyperparameter Tuning with Optimizations
Optimized for 10-20x speed improvement while maintaining evaluation quality
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
from datetime import datetime
import os
import json
import logging
from typing import Dict, List, Tuple, Any
import optuna
from optuna.samplers import TPESampler
from optuna.integration import TFKerasPruningCallback

warnings.filterwarnings('ignore')

# Set up minimal logging for speed
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ncf_hyperparameter_tuning_fast.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class FastNCFHyperparameterTuner:
    """
    Fast Neural Collaborative Filtering hyperparameter tuner with optimizations.
    """
    
    def __init__(self, data_path="data", results_path="results", subsample_frac=0.3):
        self.data_path = data_path
        self.results_path = results_path
        self.subsample_frac = subsample_frac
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
        
        # Pre-split data for reuse across trials
        self.train_user_ids = None
        self.train_item_ids = None
        self.train_ratings = None
        self.val_user_ids = None
        self.val_item_ids = None
        self.val_ratings = None
        
        os.makedirs(self.results_path, exist_ok=True)
        
    def load_data(self):
        """
        Load the XWines_Slim dataset and apply subsampling for faster tuning.
        """
        logger.info("Loading XWines_Slim dataset...")
        
        # Load ratings data
        self.ratings_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_150K_ratings.csv"))
        
        # Apply subsampling for faster tuning
        if self.subsample_frac < 1.0:
            self.ratings_df = self.ratings_df.sample(frac=self.subsample_frac, random_state=42)
            logger.info(f"Subsampled to {len(self.ratings_df)} ratings ({self.subsample_frac*100:.1f}% of original)")
        
        logger.info(f"Loaded {len(self.ratings_df)} ratings")
        logger.info(f"Unique users: {self.ratings_df['UserID'].nunique()}")
        logger.info(f"Unique wines: {self.ratings_df['WineID'].nunique()}")
    
    def prepare_data_for_ncf(self):
        """
        Prepare data for Neural Collaborative Filtering and create train/validation split.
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
        
        # Create single train/validation split (80/20) for reuse across trials
        self.train_user_ids, self.val_user_ids, self.train_item_ids, self.val_item_ids, self.train_ratings, self.val_ratings = train_test_split(
            self.user_ids, self.item_ids, self.ratings, 
            test_size=0.2, random_state=42, stratify=None
        )
        
        logger.info(f"Prepared data: {len(self.user_ids)} interactions")
        logger.info(f"Train: {len(self.train_user_ids)}, Validation: {len(self.val_user_ids)}")
        logger.info(f"Users: {self.n_users}, Items: {self.n_items}")
    
    def create_ncf_model(self, trial: optuna.Trial) -> keras.Model:
        """
        Create Neural Collaborative Filtering model with optimized hyperparameter ranges.
        
        Args:
            trial: Optuna trial object
            
        Returns:
            keras.Model: NCF model
        """
        # Narrowed hyperparameter ranges for faster convergence
        embedding_size = trial.suggest_int('embedding_size', 64, 128, step=32)
        hidden_units_1 = trial.suggest_int('hidden_units_1', 128, 256, step=64)
        hidden_units_2 = trial.suggest_int('hidden_units_2', 64, 128, step=32)
        hidden_units_3 = trial.suggest_int('hidden_units_3', 32, 64, step=16)
        dropout_rate = trial.suggest_float('dropout_rate', 0.2, 0.4, step=0.1)
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 5e-3, log=True)
        batch_norm = trial.suggest_categorical('batch_norm', [True, False])
        
        # Input layers
        user_input = layers.Input(shape=(), name='user_id', dtype=tf.int32)
        item_input = layers.Input(shape=(), name='item_id', dtype=tf.int32)
        
        # Embedding layers
        user_embedding = layers.Embedding(
            input_dim=self.n_users,
            output_dim=embedding_size,
            name='user_embedding'
        )(user_input)
        
        item_embedding = layers.Embedding(
            input_dim=self.n_items,
            output_dim=embedding_size,
            name='item_embedding'
        )(item_input)
        
        # Flatten embeddings
        user_vector = layers.Flatten()(user_embedding)
        item_vector = layers.Flatten()(item_embedding)
        
        # Concatenate user and item vectors
        concat_vector = layers.Concatenate()([user_vector, item_vector])
        
        # Deep neural network
        x = concat_vector
        hidden_units = [hidden_units_1, hidden_units_2, hidden_units_3]
        
        for units in hidden_units:
            x = layers.Dense(units, activation='relu')(x)
            if batch_norm:
                x = layers.BatchNormalization()(x)
            x = layers.Dropout(dropout_rate)(x)
        
        # Output layer
        output = layers.Dense(1, activation='linear', name='rating')(x)
        
        # Create model
        model = keras.Model(inputs=[user_input, item_input], outputs=output)
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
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
    
    def evaluate_trial(self, trial: optuna.Trial) -> float:
        """
        Evaluate a single trial using pre-split train/validation data.
        
        Args:
            trial: Optuna trial object
            
        Returns:
            float: Validation RMSE score (for minimization)
        """
        # Clear session to avoid memory issues and backend conflicts
        tf.keras.backend.clear_session()
        
        # Create model
        model = self.create_ncf_model(trial)
        
        # Prepare training and validation data
        train_data = {
            'user_id': self.train_user_ids,
            'item_id': self.train_item_ids
        }
        
        val_data = {
            'user_id': self.val_user_ids,
            'item_id': self.val_item_ids
        }
        
        # Clear session to avoid memory issues and backend conflicts
        tf.keras.backend.clear_session()
        
        # Train model with pruning callback
        history = model.fit(
            train_data,
            self.train_ratings,
            validation_data=(val_data, self.val_ratings),
            epochs=15,  # Reduced epochs for faster tuning
            batch_size=256,
            verbose=0,
            callbacks=[
                TFKerasPruningCallback(trial, "val_loss"),  # Enable pruning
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
        
        # Make predictions on validation set
        predictions = model.predict(val_data, verbose=0).flatten()
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(self.val_ratings, predictions))
        mae = mean_absolute_error(self.val_ratings, predictions)
        user_rmse, user_mae = self.calculate_user_metrics(predictions, self.val_ratings, self.val_user_ids)
        
        # Store trial results
        trial.set_user_attr('rmse', rmse)
        trial.set_user_attr('mae', mae)
        trial.set_user_attr('user_rmse', user_rmse)
        trial.set_user_attr('user_mae', user_mae)
        trial.set_user_attr('epochs_trained', len(history.history['loss']))
        
        # Log only summary metrics per trial
        if trial.number % 5 == 0:  # Log every 5th trial
            logger.info(f"Trial {trial.number}: RMSE={rmse:.4f}, MAE={mae:.4f}, "
                       f"UserRMSE={user_rmse:.4f}, Epochs={len(history.history['loss'])}")
        
        return rmse
    
    def optimize_hyperparameters(self, n_trials: int = 30, n_jobs: int = 4) -> optuna.Study:
        """
        Optimize hyperparameters using Bayesian optimization with parallel trials.
        
        Args:
            n_trials: Number of optimization trials
            n_jobs: Number of parallel jobs
            
        Returns:
            optuna.Study: Optimization study results
        """
        logger.info(f"Starting hyperparameter optimization with {n_trials} trials (parallel: {n_jobs})")
        
        # Create study with pruning enabled
        study = optuna.create_study(
            direction='minimize',
            sampler=TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3)
        )
        
        # Optimize with parallel trials
        study.optimize(
            self.evaluate_trial,
            n_trials=n_trials,
            n_jobs=n_jobs,
            show_progress_bar=True
        )
        
        logger.info("Hyperparameter optimization completed!")
        logger.info(f"Best trial: {study.best_trial.number}")
        logger.info(f"Best RMSE: {study.best_value:.4f}")
        logger.info(f"Best parameters: {study.best_params}")
        
        return study
    
    def train_final_model(self, best_params: Dict, full_dataset: bool = True, epochs: int = 30) -> keras.Model:
        """
        Train final model with best hyperparameters on full dataset.
        
        Args:
            best_params: Best hyperparameters from tuning
            full_dataset: Whether to use full dataset (True) or subsample (False)
            epochs: Number of epochs for final training
            
        Returns:
            keras.Model: Final trained model
        """
        logger.info("Training final model with best hyperparameters...")
        
        if full_dataset:
            # Reload full dataset for final training
            logger.info("Loading full dataset for final model training...")
            full_ratings_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_150K_ratings.csv"))
            
            # Create mappings for full dataset
            unique_users = sorted(full_ratings_df['UserID'].unique())
            unique_items = sorted(full_ratings_df['WineID'].unique())
            
            user_mapping = {user_id: idx for idx, user_id in enumerate(unique_users)}
            item_mapping = {item_id: idx for idx, item_id in enumerate(unique_items)}
            
            n_users = len(unique_users)
            n_items = len(unique_items)
            
            # Map user and item IDs to indices
            user_ids = full_ratings_df['UserID'].map(user_mapping).values
            item_ids = full_ratings_df['WineID'].map(item_mapping).values
            ratings = full_ratings_df['Rating'].values
            
            # Create train/validation split for final model
            train_user_ids, val_user_ids, train_item_ids, val_item_ids, train_ratings, val_ratings = train_test_split(
                user_ids, item_ids, ratings, test_size=0.2, random_state=42
            )
        else:
            # Use existing subsampled data
            n_users = self.n_users
            n_items = self.n_items
            train_user_ids = self.train_user_ids
            val_user_ids = self.val_user_ids
            train_item_ids = self.train_item_ids
            val_item_ids = self.val_item_ids
            train_ratings = self.train_ratings
            val_ratings = self.val_ratings
        
        # Create final model with best parameters
        user_input = layers.Input(shape=(), name='user_id', dtype=tf.int32)
        item_input = layers.Input(shape=(), name='item_id', dtype=tf.int32)
        
        # Embedding layers
        user_embedding = layers.Embedding(
            input_dim=n_users,
            output_dim=best_params['embedding_size'],
            name='user_embedding'
        )(user_input)
        
        item_embedding = layers.Embedding(
            input_dim=n_items,
            output_dim=best_params['embedding_size'],
            name='item_embedding'
        )(item_input)
        
        # Flatten embeddings
        user_vector = layers.Flatten()(user_embedding)
        item_vector = layers.Flatten()(item_embedding)
        
        # Concatenate user and item vectors
        concat_vector = layers.Concatenate()([user_vector, item_vector])
        
        # Deep neural network
        x = concat_vector
        hidden_units = [best_params['hidden_units_1'], best_params['hidden_units_2'], best_params['hidden_units_3']]
        
        for units in hidden_units:
            x = layers.Dense(units, activation='relu')(x)
            if best_params['batch_norm']:
                x = layers.BatchNormalization()(x)
            x = layers.Dropout(best_params['dropout_rate'])(x)
        
        # Output layer
        output = layers.Dense(1, activation='linear', name='rating')(x)
        
        # Create model
        model = keras.Model(inputs=[user_input, item_input], outputs=output)
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=best_params['learning_rate']),
            loss='mse',
            metrics=['mae']
        )
        
        # Prepare training data
        train_data = {
            'user_id': train_user_ids,
            'item_id': train_item_ids
        }
        
        val_data = {
            'user_id': val_user_ids,
            'item_id': val_item_ids
        }
        
        # Train final model
        model.fit(
            train_data,
            train_ratings,
            validation_data=(val_data, val_ratings),
            epochs=epochs,
            batch_size=256,
            verbose=1,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-6
                )
            ]
        )
        
        logger.info("Final model training completed!")
        return model
    
    def save_results(self, study: optuna.Study, filename: str = None):
        """
        Save hyperparameter tuning results to file.
        
        Args:
            study: Optuna study results
            filename: Output filename
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"ncf_hyperparameter_tuning_fast_{timestamp}.json"
        
        filepath = os.path.join(self.results_path, filename)
        
        # Prepare results data
        results_data = {
            'best_trial': {
                'number': study.best_trial.number,
                'value': study.best_value,
                'params': study.best_params,
                'user_attrs': study.best_trial.user_attrs
            },
            'all_trials': []
        }
        
        for trial in study.trials:
            trial_data = {
                'number': trial.number,
                'value': trial.value,
                'params': trial.params,
                'user_attrs': trial.user_attrs,
                'state': trial.state.name
            }
            results_data['all_trials'].append(trial_data)
        
        # Save to JSON
        with open(filepath, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        # Save detailed results to text file
        txt_filename = filename.replace('.json', '.txt')
        txt_filepath = os.path.join(self.results_path, txt_filename)
        
        with open(txt_filepath, 'w') as f:
            f.write("Fast NCF Hyperparameter Tuning Results\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Subsample Fraction: {self.subsample_frac}\n")
            f.write(f"Total Trials: {len(study.trials)}\n")
            f.write(f"Pruned Trials: {len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])}\n\n")
            
            f.write(f"Best Trial: {study.best_trial.number}\n")
            f.write(f"Best RMSE: {study.best_value:.4f}\n")
            f.write(f"Best Parameters:\n")
            for param, value in study.best_params.items():
                f.write(f"  {param}: {value}\n")
            
            f.write(f"\nBest Trial Metrics:\n")
            f.write(f"  RMSE: {study.best_trial.user_attrs['rmse']:.4f}\n")
            f.write(f"  MAE: {study.best_trial.user_attrs['mae']:.4f}\n")
            f.write(f"  UserRMSE: {study.best_trial.user_attrs['user_rmse']:.4f}\n")
            f.write(f"  UserMAE: {study.best_trial.user_attrs['user_mae']:.4f}\n")
            f.write(f"  Epochs Trained: {study.best_trial.user_attrs['epochs_trained']}\n")
            
            f.write(f"\nAll Trials Summary:\n")
            f.write("-" * 30 + "\n")
            for trial in study.trials:
                if trial.value is not None:
                    mae_val = trial.user_attrs.get('mae', 'N/A')
                    user_rmse_val = trial.user_attrs.get('user_rmse', 'N/A')
                    epochs_val = trial.user_attrs.get('epochs_trained', 'N/A')
                    
                    if isinstance(mae_val, (int, float)):
                        mae_str = f"{mae_val:.4f}"
                    else:
                        mae_str = str(mae_val)
                        
                    if isinstance(user_rmse_val, (int, float)):
                        user_rmse_str = f"{user_rmse_val:.4f}"
                    else:
                        user_rmse_str = str(user_rmse_val)
                    
                    f.write(f"Trial {trial.number}: RMSE={trial.value:.4f}, "
                           f"MAE={mae_str}, UserRMSE={user_rmse_str}, Epochs={epochs_val}\n")
        
        logger.info(f"Results saved to {filepath} and {txt_filepath}")
    
    def run_hyperparameter_tuning(self, n_trials: int = 30, n_jobs: int = 4, 
                                 subsample_frac: float = 0.3, train_final: bool = True):
        """
        Run the complete fast hyperparameter tuning pipeline.
        
        Args:
            n_trials: Number of optimization trials
            n_jobs: Number of parallel jobs
            subsample_frac: Fraction of data to use for tuning
            train_final: Whether to train final model on full dataset
            
        Returns:
            tuple: (study, final_model) or (study, None)
        """
        logger.info("Starting Fast NCF Hyperparameter Tuning Pipeline")
        logger.info("=" * 60)
        
        # Update subsample fraction if provided
        self.subsample_frac = subsample_frac
        
        # Load and prepare data
        self.load_data()
        self.prepare_data_for_ncf()
        
        # Run optimization
        study = self.optimize_hyperparameters(n_trials, n_jobs)
        
        # Save results
        self.save_results(study)
        
        # Train final model if requested
        final_model = None
        if train_final:
            final_model = self.train_final_model(study.best_params, full_dataset=True)
        
        logger.info("Fast hyperparameter tuning completed successfully!")
        return study, final_model

def main():
    """Main function to run fast hyperparameter tuning."""
    tuner = FastNCFHyperparameterTuner()
    study, final_model = tuner.run_hyperparameter_tuning(
        n_trials=30, 
        n_jobs=1,  # Start with single job to avoid backend conflicts
        subsample_frac=0.3,
        train_final=True
    )
    return study, final_model

if __name__ == "__main__":
    main()
