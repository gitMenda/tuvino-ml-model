#!/usr/bin/env python3
"""
Train final Hybrid DeepFM model with best hyperparameters on full XWines_Slim dataset.

Uses 5-fold cross-validation and the best hyperparameters from tuning:
- embed_size: 64
- hidden_units: (256, 96, 48)
- learning_rate: 0.0001829860262066825

Metrics measured: MAE, RMSE, user_MAE, user_RMSE
"""

import pandas as pd
import numpy as np
from libreco.data import DatasetFeat
from libreco.algorithms import DeepFM
import warnings
from datetime import datetime
import os
import json
import logging
from typing import Dict, Tuple
import sys
import tensorflow as tf
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Add the src directory to the path to import the Hybrid DeepFM model
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from baseline_models.hybrid_deepfm_recommender import HybridDeepFMRecommender

warnings.filterwarnings('ignore')

# Force CPU usage for TensorFlow to avoid GPU/CUDA issues
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
tf.config.set_visible_devices([], 'GPU')

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('final_hybrid_deepfm_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

logger.info("TensorFlow configured to use CPU only (GPU disabled)")


class FinalHybridDeepFMTrainer:
    """
    Train final Hybrid DeepFM model with best hyperparameters on full dataset using 5-fold CV.
    """

    def __init__(self, data_path="data", results_path="results/tuned_models"):
        self.data_path = data_path
        self.results_path = results_path
        self.ratings_df = None
        self.wines_df = None

        # Best hyperparameters from tuning (Trial 29 - best RMSE: 0.5323)
        self.best_params = {
            'embed_size': 64,
            'hidden_units_1': 256,
            'hidden_units_2': 96,
            'hidden_units_3': 48,
            'learning_rate': 0.0001829860262066825,
            'n_epochs': 20,
            'batch_size': 256
        }

        os.makedirs(self.results_path, exist_ok=True)

        # Create base recommender for helper methods
        self.base_recommender = HybridDeepFMRecommender(data_path=data_path)

    def load_data(self):
        """
        Load the full XWines_Slim dataset.
        """
        logger.info("Loading full XWines_Slim dataset...")

        # Load ratings data
        self.ratings_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_150K_ratings.csv"))

        # Load wines data
        self.wines_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_1K_wines.csv"))

        logger.info(f"Loaded {len(self.ratings_df)} ratings and {len(self.wines_df)} wines")
        logger.info(f"Unique users: {self.ratings_df['UserID'].nunique()}")
        logger.info(f"Unique wines: {self.ratings_df['WineID'].nunique()}")
        logger.info(f"Rating range: {self.ratings_df['Rating'].min()} - {self.ratings_df['Rating'].max()}")

    def prepare_data_for_fold(self, train_indices: np.ndarray, test_indices: np.ndarray,
                              fold_seed: int) -> Tuple:
        """
        Prepare train and test data for a specific fold.

        Args:
            train_indices: Indices for training data
            test_indices: Indices for test data
            fold_seed: Random seed for this fold

        Returns:
            tuple: (train_data, test_data, data_info, test_df_with_features)
        """
        # Get train/test splits
        train_ratings = self.ratings_df.iloc[train_indices]
        test_ratings = self.ratings_df.iloc[test_indices]

        # Prepare wine features
        wine_features = self.base_recommender.prepare_wine_features(self.wines_df)

        # Merge with wine features
        train_merged = train_ratings.merge(wine_features, on='WineID', how='left')
        test_merged = test_ratings.merge(wine_features, on='WineID', how='left')

        # Define feature columns
        sparse_wine_features = ['WineType', 'PrimaryGrape', 'WineCountry', 'GrapeComplexity']
        dense_wine_features = ['ABV', 'WineBody', 'WineAcidity']
        all_wine_features = sparse_wine_features + dense_wine_features

        # Fill missing values
        for col in sparse_wine_features:
            if col in train_merged.columns:
                train_merged[col] = train_merged[col].fillna('Unknown')
                test_merged[col] = test_merged[col].fillna('Unknown')
        for col in dense_wine_features:
            if col in train_merged.columns:
                train_merged[col] = train_merged[col].fillna(0)
                test_merged[col] = test_merged[col].fillna(0)

        # Prepare data for libreco
        train_data_df = train_merged[['UserID', 'WineID', 'Rating'] + all_wine_features].copy()
        test_data_df = test_merged[['UserID', 'WineID', 'Rating'] + all_wine_features].copy()

        train_data_df.columns = ['user', 'item', 'label'] + all_wine_features
        test_data_df.columns = ['user', 'item', 'label'] + all_wine_features

        # Create DatasetFeat objects
        train_data, data_info = DatasetFeat.build_trainset(
            train_data_df,
            user_col=[],
            item_col=all_wine_features,
            sparse_col=sparse_wine_features,
            dense_col=dense_wine_features,
            shuffle=True,
            seed=fold_seed
        )
        test_data = DatasetFeat.build_evalset(test_data_df)

        logger.info(f"Fold prepared - Train: {len(train_data_df)}, Test: {len(test_data_df)}")

        return train_data, test_data, data_info, test_data_df

    def train_model_fold(self, train_data, data_info, fold_seed: int) -> DeepFM:
        """
        Train Hybrid DeepFM model for a single fold.

        Args:
            train_data: Training dataset
            data_info: Data information object
            fold_seed: Random seed for this fold

        Returns:
            DeepFM: Trained model
        """
        # Initialize model with best hyperparameters
        hidden_units = (
            self.best_params['hidden_units_1'],
            self.best_params['hidden_units_2'],
            self.best_params['hidden_units_3']
        )

        model = DeepFM(
            task="rating",
            data_info=data_info,
            embed_size=self.best_params['embed_size'],
            n_epochs=self.best_params['n_epochs'],
            lr=self.best_params['learning_rate'],
            lr_decay=False,
            reg=None,
            batch_size=self.best_params['batch_size'],
            use_bn=False,
            dropout_rate=None,
            hidden_units=hidden_units,
            seed=fold_seed
        )

        # Train the model
        logger.info(f"Training with hyperparameters: {self.best_params}")
        model.fit(
            train_data,
            neg_sampling=False,
            verbose=1,
            shuffle=True,
            eval_data=None,
            metrics=["rmse", "mae"]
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

    def evaluate_model_fold(self, model: DeepFM, test_data, test_df: pd.DataFrame) -> Dict:
        """
        Evaluate model on test data with comprehensive metrics.

        Args:
            model: Trained DeepFM model
            test_data: Test dataset
            test_df: Test dataframe with user IDs

        Returns:
            dict: Evaluation metrics including MAE, RMSE, user_MAE, user_RMSE
        """
        logger.info("Evaluating model on test data...")

        # Get predictions using user and item IDs from test dataframe
        users = test_df['user'].values
        items = test_df['item'].values

        # Get predictions for each user-item pair
        predictions = []
        batch_size = 1000  # Process in batches to avoid memory issues

        for i in range(0, len(users), batch_size):
            batch_users = users[i:i+batch_size]
            batch_items = items[i:i+batch_size]
            batch_predictions = model.predict(user=batch_users, item=batch_items)
            predictions.extend(batch_predictions)

        predictions = np.array(predictions)
        actual_ratings = test_df['label'].values
        user_ids = test_df['user'].values

        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(actual_ratings, predictions))
        mae = mean_absolute_error(actual_ratings, predictions)
        user_rmse, user_mae = self.calculate_user_metrics(predictions, actual_ratings, user_ids)

        metrics = {
            'rmse': float(rmse),
            'mae': float(mae),
            'user_rmse': float(user_rmse),
            'user_mae': float(user_mae)
        }

        logger.info(f"Fold metrics - RMSE: {rmse:.4f}, MAE: {mae:.4f}, "
                   f"UserRMSE: {user_rmse:.4f}, UserMAE: {user_mae:.4f}")

        return metrics

    def train_with_cross_validation(self, n_folds: int = 5) -> Dict:
        """
        Train final model with 5-fold cross-validation.

        Args:
            n_folds: Number of folds for cross-validation

        Returns:
            dict: Cross-validation results with all metrics
        """
        logger.info("=" * 80)
        logger.info("Training final Hybrid DeepFM model with 5-fold cross-validation")
        logger.info("=" * 80)
        logger.info(f"Best hyperparameters: {self.best_params}")

        # Load data
        self.load_data()

        # Prepare K-Fold
        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)

        # Store results for each fold
        fold_results = []

        # Perform cross-validation
        for fold_idx, (train_indices, test_indices) in enumerate(kfold.split(self.ratings_df)):
            logger.info(f"\n{'='*80}")
            logger.info(f"FOLD {fold_idx + 1}/{n_folds}")
            logger.info(f"{'='*80}")

            fold_seed = 42 + fold_idx

            # Clear TensorFlow session between folds
            if fold_idx > 0:
                tf.keras.backend.clear_session()

            # Prepare data for this fold
            train_data, test_data, data_info, test_df = self.prepare_data_for_fold(
                train_indices, test_indices, fold_seed
            )

            # Train model
            model = self.train_model_fold(train_data, data_info, fold_seed)

            # Evaluate model
            fold_metrics = self.evaluate_model_fold(model, test_data, test_df)
            fold_metrics['fold'] = fold_idx + 1
            fold_results.append(fold_metrics)

            logger.info(f"Fold {fold_idx + 1} completed successfully")

        # Calculate mean and std for all metrics
        metrics_to_aggregate = ['rmse', 'mae', 'user_rmse', 'user_mae']
        aggregated_results = {}

        for metric in metrics_to_aggregate:
            values = [fold[metric] for fold in fold_results]
            aggregated_results[f'mean_{metric}'] = float(np.mean(values))
            aggregated_results[f'std_{metric}'] = float(np.std(values))

        # Prepare final results
        results = {
            'hyperparameters': self.best_params,
            'cross_validation': {
                'n_folds': n_folds,
                'fold_results': fold_results,
                **aggregated_results
            },
            'data_info': {
                'total_samples': len(self.ratings_df),
                'n_users': self.ratings_df['UserID'].nunique(),
                'n_wines': self.ratings_df['WineID'].nunique()
            },
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        # Print summary
        logger.info("\n" + "="*80)
        logger.info("CROSS-VALIDATION SUMMARY")
        logger.info("="*80)
        logger.info(f"Mean RMSE: {aggregated_results['mean_rmse']:.4f} ± {aggregated_results['std_rmse']:.4f}")
        logger.info(f"Mean MAE: {aggregated_results['mean_mae']:.4f} ± {aggregated_results['std_mae']:.4f}")
        logger.info(f"Mean UserRMSE: {aggregated_results['mean_user_rmse']:.4f} ± {aggregated_results['std_user_rmse']:.4f}")
        logger.info(f"Mean UserMAE: {aggregated_results['mean_user_mae']:.4f} ± {aggregated_results['std_user_mae']:.4f}")

        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = os.path.join(self.results_path, f"final_hybrid_deepfm_model_results_{timestamp}.json")

        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)

        logger.info(f"\nResults saved to {results_file}")

        return results

    def run_final_training(self, n_folds: int = 5):
        """
        Run the complete final training pipeline with 5-fold cross-validation.

        Args:
            n_folds: Number of folds for cross-validation

        Returns:
            dict: Complete results
        """
        logger.info("Starting Final Hybrid DeepFM Model Training Pipeline")
        logger.info("=" * 80)

        # Train with cross-validation
        results = self.train_with_cross_validation(n_folds)

        logger.info("\nFinal model training completed successfully!")
        return results


def main():
    """Main function to run final model training with 5-fold CV."""
    trainer = FinalHybridDeepFMTrainer()
    results = trainer.run_final_training(n_folds=5)
    return results


if __name__ == "__main__":
    main()
