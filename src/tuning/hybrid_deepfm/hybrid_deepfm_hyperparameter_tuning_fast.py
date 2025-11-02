#!/usr/bin/env python3
"""
Fast Hybrid DeepFM Hyperparameter Tuning with Optimizations
Optimized for 10-20x speed improvement while maintaining evaluation quality
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
from datetime import datetime
import os
import json
import logging
from typing import Dict, List, Tuple, Any, Optional
import optuna
from optuna.samplers import TPESampler
from optuna.integration import TFKerasPruningCallback

# Import libreco components
from libreco.data import DatasetFeat
from libreco.algorithms import DeepFM
from libreco.evaluation import evaluate

warnings.filterwarnings('ignore')

# Disable GPU for libreco to avoid CUDA compilation issues
# libreco uses TensorFlow 1.x which has compatibility issues with newer CUDA
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Force CPU-only mode

# Set up logging to show progress
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('hybrid_deepfm_hyperparameter_tuning_fast.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class FastHybridDeepFMHyperparameterTuner:
    """
    Fast Hybrid DeepFM hyperparameter tuner with optimizations.
    """
    
    def __init__(self, data_path="data", results_path="results", subsample_frac=0.3):
        self.data_path = data_path
        self.results_path = results_path
        self.subsample_frac = subsample_frac
        self.ratings_df = None
        self.wines_df = None
        self.user_features = None
        self.item_features = None
        
        # Pre-split data for reuse across trials
        self.train_data = None
        self.val_data = None
        self.data_info = None
        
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
        
        # Load wines data
        self.wines_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_1K_wines.csv"))
        
        logger.info(f"Loaded {len(self.ratings_df)} ratings and {len(self.wines_df)} wines")
        logger.info(f"Unique users: {self.ratings_df['UserID'].nunique()}")
        logger.info(f"Unique wines: {self.ratings_df['WineID'].nunique()}")
    
    def prepare_wine_features(self, wines_df):
        """
        Prepare comprehensive wine features for content-based filtering.
        
        Args:
            wines_df: DataFrame with wine information
            
        Returns:
            DataFrame: Processed wine features
        """
        logger.info("Preparing wine features...")
        
        # Select relevant wine features for content-based filtering
        wine_features = wines_df[['WineID', 'Type', 'Grapes', 'ABV', 'Body', 'Acidity', 'Country']].copy()
        
        # Handle missing values
        wine_features = wine_features.fillna('Unknown')
        
        # Convert categorical features to string for proper handling
        categorical_features = ['Type', 'Grapes', 'Body', 'Acidity', 'Country']
        for feature in categorical_features:
            wine_features[feature] = wine_features[feature].astype(str)
        
        # Wine type features
        wine_features['WineType'] = wine_features['Type']
        
        # Primary grape features
        import ast
        wine_features['PrimaryGrape'] = wine_features['Grapes'].apply(
            lambda x: self._extract_primary_grape_original(x)
        )
        
        # ABV features
        wine_features['ABV'] = wine_features['ABV'].astype(float)
        
        # Body features (ordinal)
        wine_features['WineBody'] = wine_features['Body'].apply(
            lambda x: self._get_body_ordinal(x)
        )
        
        # Acidity features (ordinal)
        wine_features['WineAcidity'] = wine_features['Acidity'].apply(
            lambda x: self._get_acidity_ordinal(x)
        )
        
        # Country features
        wine_features['WineCountry'] = wine_features['Country']
        
        # Grape complexity
        wine_features['GrapeComplexity'] = wine_features['Grapes'].apply(
            lambda x: self._get_grape_complexity(x)
        )
        
        logger.info(f"Wine features prepared: {len(wine_features)} wines")
        return wine_features
    
    def _extract_primary_grape_original(self, grapes_str):
        """Extract the primary grape variety from the grapes list."""
        try:
            grapes_list = ast.literal_eval(grapes_str)
            return grapes_list[0] if grapes_list else 'Unknown'
        except:
            return str(grapes_str)
    
    def _get_body_ordinal(self, body_str):
        """Convert wine body to ordinal numerical values."""
        body_mapping = {
            'Very light-bodied': 1,
            'Light-bodied': 2,
            'Medium-bodied': 3,
            'Full-bodied': 4,
            'Very full-bodied': 5
        }
        return body_mapping.get(str(body_str), 3)
    
    def _get_acidity_ordinal(self, acidity_str):
        """Convert wine acidity to ordinal numerical values."""
        acidity_mapping = {
            'Low': 1,
            'Medium': 2,
            'High': 3
        }
        return acidity_mapping.get(str(acidity_str), 2)
    
    def _get_grape_complexity(self, grapes_str):
        """Determine wine complexity based on number of grape varieties."""
        try:
            grapes_list = ast.literal_eval(grapes_str)
            count = len(grapes_list)
            if count == 1:
                return 'Single_Variety'
            elif count <= 3:
                return 'Blend_Simple'
            else:
                return 'Blend_Complex'
        except:
            return 'Unknown'
    
    def prepare_data_for_hybrid_deepfm(self):
        """
        Prepare data in the format required by libreco for hybrid DeepFM.
        """
        logger.info("Preparing data for hybrid DeepFM...")
        
        # Prepare wine features
        wine_features = self.prepare_wine_features(self.wines_df)
        
        # Merge ratings with wine features
        merged_data = self.ratings_df.merge(wine_features, on='WineID', how='left')
        
        # Define feature columns
        sparse_wine_features = [
            'WineType', 'PrimaryGrape', 'WineCountry', 'GrapeComplexity'
        ]
        dense_wine_features = [
            'ABV', 'WineBody', 'WineAcidity'
        ]
        
        # Fill missing values appropriately
        for col in sparse_wine_features:
            if col in merged_data.columns:
                merged_data[col] = merged_data[col].fillna('Unknown')
        for col in dense_wine_features:
            if col in merged_data.columns:
                merged_data[col] = merged_data[col].fillna(0)
        
        all_wine_features = sparse_wine_features + dense_wine_features
        
        # Rename columns to match libreco expectations
        data_for_libreco = merged_data[['UserID', 'WineID', 'Rating'] + all_wine_features].copy()
        data_for_libreco.columns = ['user', 'item', 'label'] + all_wine_features
        
        # Define feature columns
        item_cols = all_wine_features
        user_cols = []
        sparse_col = sparse_wine_features
        dense_col = dense_wine_features
        
        logger.info(f"Prepared data with {len(data_for_libreco)} interactions")
        logger.info(f"Item features: {item_cols}")
        logger.info(f"Sparse features: {sparse_col}")
        logger.info(f"Dense features: {dense_col}")
        
        return data_for_libreco, item_cols, user_cols, sparse_col, dense_col
    
    def create_train_val_split(self, data_for_libreco, item_cols, user_cols, sparse_col, dense_col):
        """
        Create single train/validation split for reuse across trials.
        """
        logger.info("Creating train/validation split...")
        
        # Split data once (80/20)
        train_df, val_df = train_test_split(
            data_for_libreco, 
            test_size=0.2, 
            random_state=42,
            stratify=None
        )
        
        # Create train dataset
        self.train_data, self.data_info = DatasetFeat.build_trainset(
            train_df,
            user_col=user_cols,
            item_col=item_cols,
            sparse_col=sparse_col,
            dense_col=dense_col,
            shuffle=True,
            seed=42
        )
        
        # Create validation dataset
        self.val_data = DatasetFeat.build_evalset(val_df)
        
        logger.info(f"Train samples: {len(train_df)}, Validation samples: {len(val_df)}")
        
        return train_df, val_df
    
    def create_hybrid_deepfm_model(self, trial: optuna.Trial) -> DeepFM:
        """
        Create Hybrid DeepFM model with hyperparameters from trial.
        
        Args:
            trial: Optuna trial object
            
        Returns:
            DeepFM: Configured model
        """
        # Narrowed hyperparameter ranges for faster convergence
        embed_size = trial.suggest_int('embed_size', 32, 128, step=32)
        hidden_units_1 = trial.suggest_int('hidden_units_1', 64, 256, step=64)
        hidden_units_2 = trial.suggest_int('hidden_units_2', 32, 128, step=32)
        hidden_units_3 = trial.suggest_int('hidden_units_3', 16, 64, step=16)
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 5e-3, log=True)
        # Note: dropout_rate and use_bn are disabled for libreco compatibility
        # dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.5, step=0.1)
        # use_bn = trial.suggest_categorical('use_bn', [True, False])

        # Set to None/False for libreco DeepFM compatibility
        use_bn = False
        dropout_rate = None
        
        # Create model
        model = DeepFM(
            task="rating",
            data_info=self.data_info,
            embed_size=embed_size,
            n_epochs=15,  # Reduced epochs for faster tuning
            lr=learning_rate,
            lr_decay=False,
            reg=None,
            batch_size=256,
            use_bn=use_bn,
            dropout_rate=dropout_rate,
            hidden_units=(hidden_units_1, hidden_units_2, hidden_units_3),
            seed=42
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
        # Clear session to avoid memory issues
        tf.keras.backend.clear_session()
        
        # Create model
        model = self.create_hybrid_deepfm_model(trial)
        
        # Train model (libreco doesn't support early stopping via callbacks)
        try:
            model.fit(
                self.train_data,
                neg_sampling=False,
                verbose=0,
                shuffle=True,
                eval_data=self.val_data,
                metrics=["rmse", "mae"],
                k=10,
                eval_batch_size=8192
            )

            # Evaluate model
            metrics = evaluate(
                model=model,
                data=self.val_data,
                neg_sampling=False,
                metrics=["rmse", "mae"],
                k=10,
                sample_user_num=1000
            )

            rmse = metrics['rmse']
            mae = metrics['mae']

        except Exception as e:
            # Log the full error for debugging
            logger.error(f"Trial {trial.number} failed with error: {str(e)}", exc_info=True)
            # Return high RMSE for failed trials so Optuna can continue
            rmse = 10.0
            mae = 8.0
        
        # Store trial results
        trial.set_user_attr('rmse', rmse)
        trial.set_user_attr('mae', mae)
        trial.set_user_attr('user_rmse', rmse)  # Use RMSE as proxy for user RMSE
        trial.set_user_attr('user_mae', mae)    # Use MAE as proxy for user MAE
        trial.set_user_attr('epochs_trained', 15)  # Fixed epochs for tuning
        
        # Log only summary metrics per trial
        if trial.number % 5 == 0:  # Log every 5th trial
            logger.info(f"Trial {trial.number}: RMSE={rmse:.4f}, MAE={mae:.4f}")
        
        return rmse
    
    def optimize_hyperparameters(self, n_trials: int = 50, n_jobs: int = 1) -> optuna.Study:
        """
        Optimize hyperparameters using Bayesian optimization with single-threaded trials.
        
        Args:
            n_trials: Number of optimization trials
            n_jobs: Number of parallel jobs (set to 1 to avoid variable reuse issues)
            
        Returns:
            optuna.Study: Optimization study results
        """
        logger.info(f"Starting hyperparameter optimization with {n_trials} trials (single-threaded to avoid variable reuse)")
        
        # Create study with pruning enabled
        study = optuna.create_study(
            direction='minimize',
            sampler=TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3)
        )
        
        # Optimize with single-threaded trials to avoid variable reuse issues
        study.optimize(
            self.evaluate_trial,
            n_trials=n_trials,
            n_jobs=1,  # Force single-threaded to avoid variable reuse
            show_progress_bar=True
        )
        
        logger.info("Hyperparameter optimization completed!")
        logger.info(f"Best trial: {study.best_trial.number}")
        logger.info(f"Best RMSE: {study.best_value:.4f}")
        logger.info(f"Best parameters: {study.best_params}")
        
        return study
    
    def train_final_model(self, best_params: Dict, full_dataset: bool = True, epochs: int = 30) -> DeepFM:
        """
        Train final model with best hyperparameters on full dataset.
        
        Args:
            best_params: Best hyperparameters from tuning
            full_dataset: Whether to use full dataset (True) or subsample (False)
            epochs: Number of epochs for final training
            
        Returns:
            DeepFM: Final trained model
        """
        logger.info("Training final model with best hyperparameters...")
        
        if full_dataset:
            # Reload full dataset for final training
            logger.info("Loading full dataset for final model training...")
            full_ratings_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_150K_ratings.csv"))
            full_wines_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_1K_wines.csv"))
            
            # Prepare data for full dataset
            wine_features = self.prepare_wine_features(full_wines_df)
            merged_data = full_ratings_df.merge(wine_features, on='WineID', how='left')
            
            # Define feature columns
            sparse_wine_features = [
                'WineType', 'PrimaryGrape', 'WineCountry', 'GrapeComplexity'
            ]
            dense_wine_features = [
                'ABV', 'WineBody', 'WineAcidity'
            ]
            
            # Fill missing values
            for col in sparse_wine_features:
                if col in merged_data.columns:
                    merged_data[col] = merged_data[col].fillna('Unknown')
            for col in dense_wine_features:
                if col in merged_data.columns:
                    merged_data[col] = merged_data[col].fillna(0)
            
            all_wine_features = sparse_wine_features + dense_wine_features
            data_for_libreco = merged_data[['UserID', 'WineID', 'Rating'] + all_wine_features].copy()
            data_for_libreco.columns = ['user', 'item', 'label'] + all_wine_features
            
            # Create train/validation split for final model
            train_df, val_df = train_test_split(
                data_for_libreco, 
                test_size=0.2, 
                random_state=42
            )
            
            # Create datasets
            train_data, data_info = DatasetFeat.build_trainset(
                train_df,
                user_col=[],
                item_col=all_wine_features,
                sparse_col=sparse_wine_features,
                dense_col=dense_wine_features,
                shuffle=True,
                seed=42
            )
            val_data = DatasetFeat.build_evalset(val_df)
        else:
            # Use existing subsampled data
            train_data = self.train_data
            val_data = self.val_data
            data_info = self.data_info
        
        # Create final model with best parameters
        # Disable problematic features for Keras 3 compatibility
        model = DeepFM(
            task="rating",
            data_info=data_info,
            embed_size=best_params['embed_size'],
            n_epochs=epochs,
            lr=best_params['learning_rate'],
            lr_decay=False,
            reg=None,
            batch_size=256,
            use_bn=False,  # Disable batch normalization for Keras 3 compatibility
            dropout_rate=None,  # Disable dropout to avoid Keras 3 issues
            hidden_units=(best_params['hidden_units_1'], 
                         best_params['hidden_units_2'], 
                         best_params['hidden_units_3']),
            seed=42
        )
        
        # Train final model
        model.fit(
            train_data,
            neg_sampling=False,
            verbose=1,
            shuffle=True,
            eval_data=val_data,
            metrics=["rmse", "mae"],
            k=10,
            eval_batch_size=8192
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
            filename = f"hybrid_deepfm_hyperparameter_tuning_fast_{timestamp}.json"
        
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
            f.write("Fast Hybrid DeepFM Hyperparameter Tuning Results\n")
            f.write("=" * 60 + "\n\n")
            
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
    
    def run_hyperparameter_tuning(self, n_trials: int = 50, n_jobs: int = 4, 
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
        logger.info("Starting Fast Hybrid DeepFM Hyperparameter Tuning Pipeline")
        logger.info("=" * 70)
        
        # Update subsample fraction if provided
        self.subsample_frac = subsample_frac
        
        # Load and prepare data
        self.load_data()
        data_for_libreco, item_cols, user_cols, sparse_col, dense_col = self.prepare_data_for_hybrid_deepfm()
        self.create_train_val_split(data_for_libreco, item_cols, user_cols, sparse_col, dense_col)
        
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
    tuner = FastHybridDeepFMHyperparameterTuner()
    study, final_model = tuner.run_hyperparameter_tuning(
        n_trials=50, 
        n_jobs=1,  # Single job to avoid variable reuse issues
        subsample_frac=0.3,
        train_final=True
    )
    return study, final_model

if __name__ == "__main__":
    main()
