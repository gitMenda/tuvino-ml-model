"""
DeepFM Recommender System using Libreco

This module implements a DeepFM recommender system using the libreco library
with 5-fold cross-validation on the XWines_Slim dataset.
"""

import pandas as pd
import numpy as np
from libreco.data import random_split, DatasetPure
from libreco.algorithms import DeepFM
from libreco.evaluation import evaluate
import warnings
from datetime import datetime
import os
from sklearn.model_selection import KFold
import tensorflow as tf

warnings.filterwarnings('ignore')


class DeepFMRecommender:
    """
    DeepFM Recommender System using the libreco library.
    
    This class provides a complete DeepFM implementation with cross-validation
    capabilities using the XWines_Slim dataset.
    """
    
    def __init__(self, data_path="data", model_save_path="models"):
        """
        Initialize the DeepFM Recommender.
        
        Args:
            data_path: Path to the data directory
            model_save_path: Path to save trained models
        """
        self.data_path = data_path
        self.model_save_path = model_save_path
        self.model = None
        self.data_info = None
        
        # Create models directory if it doesn't exist
        os.makedirs(model_save_path, exist_ok=True)
    
    def load_data(self):
        """
        Load and preprocess the XWines_Slim dataset.
        
        Returns:
            tuple: (ratings_df, wines_df) containing the loaded data
        """
        print("Loading XWines_Slim dataset...")
        
        # Load ratings data
        ratings_path = os.path.join(self.data_path, "XWines_Slim_150K_ratings.csv")
        ratings_df = pd.read_csv(ratings_path)
        
        # Load wines data
        wines_path = os.path.join(self.data_path, "XWines_Slim_1K_wines.csv")
        wines_df = pd.read_csv(wines_path)
        
        print(f"Loaded {len(ratings_df)} ratings and {len(wines_df)} wines")
        print(f"Rating range: {ratings_df['Rating'].min()} - {ratings_df['Rating'].max()}")
        print(f"Unique users: {ratings_df['UserID'].nunique()}")
        print(f"Unique wines: {ratings_df['WineID'].nunique()}")
        
        return ratings_df, wines_df
    
    def prepare_data_for_libreco(self, ratings_df):
        """
        Prepare data in the format required by libreco.
        
        Args:
            ratings_df: DataFrame with ratings data
            
        Returns:
            DatasetPure: Dataset object for libreco
        """
        print("Preparing data for libreco...")
        
        # Prepare ratings data (libreco expects specific column names)
        ratings_data = ratings_df[['UserID', 'WineID', 'Rating']].copy()
        ratings_data.columns = ['user', 'item', 'label']
        
        # Create DatasetPure object
        train_data, data_info = DatasetPure.build_trainset(
            ratings_data,
            shuffle=True,
            seed=42
        )
        
        # Create a simple dataset object for compatibility
        class SimpleDataset:
            def __init__(self, train_data, data_info, original_data):
                self.train_data = train_data
                self.data_info = data_info
                self.n_users = data_info.n_users
                self.n_items = data_info.n_items
                self.original_data = original_data  # Store original data for splitting
        
        dataset = SimpleDataset(train_data, data_info, ratings_data)
        
        print(f"Dataset created with {len(ratings_data)} interactions")
        print(f"Users: {dataset.n_users}, Items: {dataset.n_items}")
        
        return dataset
    
    def train_model(self, dataset, fold=0, test_size=0.2):
        """
        Train DeepFM model on the given dataset.
        
        Args:
            dataset: SimpleDataset object
            fold: Fold number for logging
            test_size: Proportion of data to use for testing
            
        Returns:
            tuple: (trained_model, train_data, test_data)
        """
        print(f"\nTraining DeepFM model (Fold {fold + 1})...")
        
        # Split the data for this specific fold
        # We'll use a different random seed for each fold to ensure different splits
        fold_seed = 42 + fold
        
        # Get the original data from the dataset
        original_data = dataset.original_data
        
        # Create train/test split for this fold
        from sklearn.model_selection import train_test_split
        train_df, test_df = train_test_split(
            original_data, 
            test_size=test_size, 
            random_state=fold_seed,
            stratify=None  # No stratification for rating data
        )
        
        print(f"Fold {fold + 1} - Training samples: {len(train_df)}, Test samples: {len(test_df)}")
        
        # Create new datasets for this fold
        train_data, data_info = DatasetPure.build_trainset(train_df, shuffle=True, seed=fold_seed)
        test_data = DatasetPure.build_evalset(test_df)
        
        # Initialize DeepFM model
        model = DeepFM(
            task="rating",
            data_info=data_info,
            embed_size=32,
            n_epochs=20,
            lr=0.001,
            lr_decay=False,
            reg=None,  # Disable regularization to avoid compatibility issues
            batch_size=256,
            use_bn=False,  # Disable batch normalization to avoid compatibility issues
            dropout_rate=None,  # Disable dropout to avoid compatibility issues
            hidden_units=(128, 64, 32),
            seed=42
        )
        
        # Train the model
        model.fit(
            train_data,
            neg_sampling=False,  # For rating task, we don't need negative sampling
            verbose=1,
            shuffle=True,
            eval_data=test_data,
            metrics=["rmse", "mae"],
            k=10,
            eval_batch_size=8192
        )
        
        return model, train_data, test_data
    
    def evaluate_model(self, model, test_data):
        """
        Evaluate the trained model on test data.
        
        Args:
            model: Trained DeepFM model
            test_data: Test dataset
            
        Returns:
            dict: Evaluation metrics
        """
        print("Evaluating model...")
        
        try:
            # Try to use the libreco evaluate function
            metrics = evaluate(
                model=model,
                data=test_data,
                neg_sampling=False,  # For rating task, we don't need negative sampling
                metrics=["rmse", "mae"],
                k=10,
                sample_user_num=1000
            )
        except Exception as e:
            print(f"Evaluation failed with libreco evaluate: {e}")
        
        print(f"Evaluation completed - RMSE: {metrics['rmse']:.4f}, MAE: {metrics['mae']:.4f}")
        
        return metrics
    
    def cross_validate(self, n_folds=5):
        """
        Perform k-fold cross-validation.
        
        Args:
            n_folds: Number of folds for cross-validation
            
        Returns:
            dict: Cross-validation results
        """
        print(f"Starting {n_folds}-fold cross-validation...")
        
        # Load and prepare data
        ratings_df, wines_df = self.load_data()
        dataset = self.prepare_data_for_libreco(ratings_df)
        
        # Store results
        cv_results = {
            'fold_results': [],
            'mean_rmse': 0,
            'std_rmse': 0,
            'mean_mae': 0,
            'std_mae': 0
        }
        
        # Perform cross-validation
        for fold in range(n_folds):
            print(f"\n{'='*50}")
            print(f"FOLD {fold + 1}/{n_folds}")
            print(f"{'='*50}")
            
            # Clear TensorFlow session between folds
            if fold > 0:
                tf.keras.backend.clear_session()
            
            # Train model
            model, train_data, test_data = self.train_model(dataset, fold, test_size=0.2)
            
            # Evaluate model
            metrics = self.evaluate_model(model, test_data)
            
            # Store results
            fold_result = {
                'fold': fold + 1,
                'rmse': metrics['rmse'],
                'mae': metrics['mae']
            }
            cv_results['fold_results'].append(fold_result)
            
            print(f"Fold {fold + 1} Results:")
            print(f"  RMSE: {metrics['rmse']:.4f}")
            print(f"  MAE: {metrics['mae']:.4f}")
            
            # Save model for this fold
            model_name = f"deepfm_fold_{fold + 1}"
            model.save(
                path=self.model_save_path,
                model_name=model_name,
                manual=True,
                inference_only=True
            )
            print(f"Model saved as {model_name}")
        
        # Calculate mean and std
        rmse_scores = [result['rmse'] for result in cv_results['fold_results']]
        mae_scores = [result['mae'] for result in cv_results['fold_results']]
        
        cv_results['mean_rmse'] = np.mean(rmse_scores)
        cv_results['std_rmse'] = np.std(rmse_scores)
        cv_results['mean_mae'] = np.mean(mae_scores)
        cv_results['std_mae'] = np.std(mae_scores)
        
        return cv_results
    
    def save_results(self, cv_results, filename=None):
        """
        Save cross-validation results to file.
        
        Args:
            cv_results: Cross-validation results dictionary
            filename: Optional filename for results
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"deepfm_cv_results_{timestamp}.txt"
        
        results_path = os.path.join("results", filename)
        os.makedirs("results", exist_ok=True)
        
        with open(results_path, 'w') as f:
            f.write("DeepFM Cross-Validation Results\n")
            f.write("=" * 40 + "\n\n")
            
            f.write(f"Number of folds: {len(cv_results['fold_results'])}\n")
            f.write(f"Mean RMSE: {cv_results['mean_rmse']:.4f} ± {cv_results['std_rmse']:.4f}\n")
            f.write(f"Mean MAE: {cv_results['mean_mae']:.4f} ± {cv_results['std_mae']:.4f}\n\n")
            
            f.write("Per-fold results:\n")
            f.write("-" * 20 + "\n")
            for result in cv_results['fold_results']:
                f.write(f"Fold {result['fold']}: RMSE={result['rmse']:.4f}, MAE={result['mae']:.4f}\n")
        
        print(f"\nResults saved to {results_path}")
    
    def run_full_pipeline(self, n_folds=5):
        """
        Run the complete DeepFM pipeline with cross-validation.
        
        Args:
            n_folds: Number of folds for cross-validation
        """
        print("DeepFM Recommender System")
        print("=" * 30)
        print(f"Using libreco library for DeepFM implementation")
        print(f"Dataset: XWines_Slim")
        print(f"Cross-validation: {n_folds} folds")
        print()
        
        # Run cross-validation
        cv_results = self.cross_validate(n_folds)
        
        # Print summary
        print(f"\n{'='*50}")
        print("CROSS-VALIDATION SUMMARY")
        print(f"{'='*50}")
        print(f"Mean RMSE: {cv_results['mean_rmse']:.4f} ± {cv_results['std_rmse']:.4f}")
        print(f"Mean MAE: {cv_results['mean_mae']:.4f} ± {cv_results['std_mae']:.4f}")
        
        # Save results
        self.save_results(cv_results)
        
        return cv_results


def main():
    """
    Main function to run the DeepFM recommender system.
    """
    # Initialize recommender
    recommender = DeepFMRecommender()
    
    # Run full pipeline with 5-fold cross-validation
    results = recommender.run_full_pipeline(n_folds=5)
    
    print("\nDeepFM training completed successfully!")
    return results


if __name__ == "__main__":
    main()