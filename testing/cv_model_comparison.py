"""
Cross-Validation Model Comparison Script

This script compares the Two Tower Model with other available recommender models
using 5-fold cross-validation with rating-based splits.
"""

import pandas as pd
import numpy as np
import pickle
import os
import psutil
import gc
import torch
from datetime import datetime
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
from src.two_tower_recommender import TwoTowerRecommender
from src.baseline_model import BaselineRecommender
from src.nmf_recommender import NMFRecommender
from src.ncf_recommender import NCFRecommender
from src.hybrid_deepfm_recommender import HybridDeepFMRecommender
from src.deepfm_recommender import DeepFMRecommender
import warnings
warnings.filterwarnings('ignore')


class CVModelComparison:
    """
    Cross-validation comparison of different recommender models.
    """
    
    def __init__(self, ratings_path, wines_path, n_folds=5, min_ratings_per_user=20):
        self.ratings_path = ratings_path
        self.wines_path = wines_path
        self.n_folds = n_folds
        self.min_ratings_per_user = min_ratings_per_user
        self.kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        # Results storage
        self.fold_results = []
        self.overall_results = {}
        
    def _print_memory_usage(self, stage=""):
        """Print current memory usage."""
        memory = psutil.virtual_memory()
        print(f"Memory usage {stage}: {memory.percent:.1f}% ({memory.used / 1024**3:.1f}GB / {memory.total / 1024**3:.1f}GB)")
    
    def load_and_prepare_data(self):
        """Load and prepare data for cross-validation."""
        print("=== LOADING AND PREPARING DATA ===")
        self._print_memory_usage("before loading")
        
        # Load ratings data
        print("Loading ratings data...")
        self.ratings = pd.read_csv(self.ratings_path)
        print(f"Loaded {len(self.ratings)} ratings")
        
        # Load wines data
        print("Loading wines data...")
        self.wines = pd.read_csv(self.wines_path)
        print(f"Loaded {len(self.wines)} wines")
        
        # Filter ratings to only include wines that exist
        self.ratings = self.ratings[self.ratings['WineID'].isin(self.wines['WineID'])]
        print(f"After filtering for existing wines: {len(self.ratings)} ratings")
        
        # Remove duplicate ratings
        self.ratings = self.ratings.drop_duplicates(subset=['UserID', 'WineID', 'Vintage'])
        print(f"After removing duplicates: {len(self.ratings)} ratings")
        
        # Count ratings per user
        user_rating_counts = self.ratings['UserID'].value_counts()
        print(f"Total unique users: {len(user_rating_counts)}")
        
        # Filter users with at least min_ratings_per_user ratings
        self.valid_users = user_rating_counts[user_rating_counts >= self.min_ratings_per_user]
        print(f"Users with at least {self.min_ratings_per_user} ratings: {len(self.valid_users)}")
        
        if len(self.valid_users) == 0:
            raise ValueError(f"No users found with at least {self.min_ratings_per_user} ratings!")
        
        # Filter ratings to only include valid users
        self.ratings = self.ratings[self.ratings['UserID'].isin(self.valid_users.index)]
        print(f"Ratings from valid users: {len(self.ratings)}")
        
        print(f"Valid users range: {self.valid_users.min()} to {self.valid_users.max()} ratings per user")
        print(f"Average ratings per valid user: {self.valid_users.mean():.1f}")
        
        self._print_memory_usage("after filtering")
        gc.collect()
    
    def create_rating_folds(self):
        """Create rating-based folds for cross-validation."""
        print("=== CREATING RATING FOLDS ===")
        
        # Get all ratings
        all_ratings = self.ratings.index.tolist()
        print(f"Creating {self.n_folds} folds from {len(all_ratings)} ratings")
        
        # Create folds
        self.rating_folds = list(self.kfold.split(all_ratings))
        
        for i, (train_idx, test_idx) in enumerate(self.rating_folds):
            train_ratings = len(train_idx)
            test_ratings = len(test_idx)
            print(f"Fold {i+1}: {train_ratings} train ratings, {test_ratings} test ratings")
    
    def train_and_evaluate_model(self, model_name, train_ratings, test_ratings, fold_num):
        """Train and evaluate a specific model on a fold."""
        print(f"\n=== {model_name.upper()} - FOLD {fold_num + 1} ===")
        
        try:
            if model_name == 'Two Tower':
                return self._train_two_tower_model(train_ratings, test_ratings, fold_num)
            elif model_name == 'Baseline':
                return self._train_baseline_model(train_ratings, test_ratings, fold_num)
            elif model_name == 'NMF':
                return self._train_nmf_model(train_ratings, test_ratings, fold_num)
            elif model_name == 'Hybrid DeepFM':
                return self._train_hybrid_deepfm_model(train_ratings, test_ratings, fold_num)
            elif model_name == 'DeepFM':
                return self._train_deepfm_model(train_ratings, test_ratings, fold_num)
            elif model_name == 'NCF':
                return self._train_ncf_model(train_ratings, test_ratings, fold_num)
            else:
                raise ValueError(f"Unknown model: {model_name}")
                
        except Exception as e:
            print(f"Error in {model_name} fold {fold_num + 1}: {e}")
            import traceback
            traceback.print_exc()
            
            return {
                'model': model_name,
                'fold': fold_num + 1,
                'train_ratings': len(train_ratings),
                'test_ratings': len(test_ratings),
                'rmse': np.nan,
                'mae': np.nan,
                'predictions_made': 0,
                'users_evaluated': 0,
                'error': str(e)
            }
    
    def _train_two_tower_model(self, train_ratings, test_ratings, fold_num):
        """Train and evaluate Two Tower Model."""
        print(f"Training Two Tower Model on fold {fold_num + 1}...")
        
        # Initialize Two Tower Recommender
        recommender = TwoTowerRecommender(
            data_path=".",
            model_save_path="models"
        )
        
        # Set data
        recommender.ratings_df = train_ratings
        recommender.wines_df = self.wines
        
        # Prepare features
        print("Preparing user features...")
        user_features = recommender.prepare_user_features(train_ratings, self.wines)
        
        print("Preparing wine features...")
        item_features = recommender.prepare_item_features(self.wines)
        
        # Create dataset
        dataset = recommender.create_dataset(train_ratings, user_features, item_features)
        
        # Train model
        print("Training Two Tower Model...")
        training_results = recommender.train_model(
            dataset, 
            epochs=20,  # Reduced for faster training
            batch_size=512,
            learning_rate=0.001
        )
        
        # Store features for prediction
        recommender.user_features = user_features
        recommender.item_features = item_features
        
        # Evaluate on test set
        print(f"Evaluating Two Tower Model on fold {fold_num + 1} test set...")
        fold_results = self._evaluate_two_tower_model(recommender, test_ratings)
        
        # Add fold metadata
        fold_results.update({
            'model': 'Two Tower',
            'fold': fold_num + 1,
            'train_ratings': len(train_ratings),
            'test_ratings': len(test_ratings),
            'training_rmse': training_results['final_rmse'],
            'training_mae': training_results['final_mae']
        })
        
        return fold_results
    
    def _train_baseline_model(self, train_ratings, test_ratings, fold_num):
        """Train and evaluate Baseline Model."""
        print(f"Training Baseline Model on fold {fold_num + 1}...")
        
        # Initialize Baseline Recommender
        recommender = BaselineRecommender()
        
        # Train model
        recommender.fit(train_ratings)
        
        # Evaluate on test set
        print(f"Evaluating Baseline Model on fold {fold_num + 1} test set...")
        fold_results = self._evaluate_baseline_model(recommender, test_ratings)
        
        # Add fold metadata
        fold_results.update({
            'model': 'Baseline',
            'fold': fold_num + 1,
            'train_ratings': len(train_ratings),
            'test_ratings': len(test_ratings)
        })
        
        return fold_results
    
    def _train_nmf_model(self, train_ratings, test_ratings, fold_num):
        """Train and evaluate NMF Model."""
        print(f"Training NMF Model on fold {fold_num + 1}...")
        
        # Initialize NMF Recommender
        recommender = NMFRecommender()
        
        # Train model
        recommender.fit(train_ratings)
        
        # Evaluate on test set
        print(f"Evaluating NMF Model on fold {fold_num + 1} test set...")
        fold_results = self._evaluate_nmf_model(recommender, test_ratings)
        
        # Add fold metadata
        fold_results.update({
            'model': 'NMF',
            'fold': fold_num + 1,
            'train_ratings': len(train_ratings),
            'test_ratings': len(test_ratings)
        })
        
        return fold_results
    
    def _train_hybrid_deepfm_model(self, train_ratings, test_ratings, fold_num):
        return None
    
    def _train_deepfm_model(self, train_ratings, test_ratings, fold_num):
        return None
    
    def _train_ncf_model(self, train_ratings, test_ratings, fold_num):    
        return None
        
    def _evaluate_hybrid_deepfm_model(self, recommender, test_ratings):
        return None
        
    def _evaluate_deepfm_model(self, recommender, test_ratings):
        return None
        
    def _evaluate_ncf_model(self, recommender, test_ratings):
        return None
        
    def _evaluate_two_tower_model(self, recommender, test_ratings):
        """Evaluate Two Tower Model on test data."""
        all_predictions = []
        all_actual_ratings = []
        
        print(f"Evaluating Two Tower Model on {len(test_ratings)} test ratings...")
        
        # Set model to evaluation mode
        if recommender.model is not None:
            recommender.model.eval()
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if recommender.model is not None:
            recommender.model.to(device)
        
        for _, rating_row in test_ratings.iterrows():
            user_id = rating_row['UserID']
            wine_id = rating_row['WineID']
            actual_rating = rating_row['Rating']
            
            try:
                # Get prediction using the Two Tower Model
                pred_rating = self._predict_two_tower_rating(recommender, user_id, wine_id, device)
                
                # Only include valid predictions
                if not np.isnan(pred_rating) and pred_rating > 0:
                    all_predictions.append(pred_rating)
                    all_actual_ratings.append(actual_rating)
                    
            except Exception as e:
                continue
        
        # Calculate overall metrics
        if len(all_predictions) > 0:
            overall_rmse = np.sqrt(mean_squared_error(all_actual_ratings, all_predictions))
            overall_mae = mean_absolute_error(all_actual_ratings, all_predictions)
            
            return {
                'rmse': overall_rmse,
                'mae': overall_mae,
                'predictions_made': len(all_predictions),
                'users_evaluated': len(test_ratings['UserID'].unique())
            }
        else:
            return {
                'rmse': np.nan,
                'mae': np.nan,
                'predictions_made': 0,
                'users_evaluated': 0
            }
    
    def _predict_two_tower_rating(self, recommender, user_id, wine_id, device):
        """Predict rating for a user-wine pair using the Two Tower Model."""
        if recommender.model is None:
            return np.nan
        
        # Get user features
        if user_id in recommender.user_features:
            user_feat = recommender.user_features[user_id]
        else:
            # Use default features for unseen users
            user_feat = np.zeros(53, dtype=np.float32)
        
        # Get wine features
        if wine_id in recommender.item_features:
            wine_feat = recommender.item_features[wine_id]
        else:
            # Use default features for unseen wines
            wine_feat = np.zeros(15, dtype=np.float32)
        
        # Convert to tensors
        user_tensor = torch.FloatTensor(user_feat).unsqueeze(0).to(device)
        wine_tensor = torch.FloatTensor(wine_feat).unsqueeze(0).to(device)
        
        # Get prediction
        with torch.no_grad():
            prediction = recommender.model(user_tensor, wine_tensor)
            return prediction.cpu().item()
    
    def _evaluate_baseline_model(self, recommender, test_ratings):
        """Evaluate Baseline Model on test data."""
        all_predictions = []
        all_actual_ratings = []
        
        print(f"Evaluating Baseline Model on {len(test_ratings)} test ratings...")
        
        for _, rating_row in test_ratings.iterrows():
            user_id = rating_row['UserID']
            wine_id = rating_row['WineID']
            actual_rating = rating_row['Rating']
            
            try:
                # Get prediction using the Baseline Model
                pred_rating = recommender.predict(user_id, wine_id)
                
                # Only include valid predictions
                if not np.isnan(pred_rating) and pred_rating > 0:
                    all_predictions.append(pred_rating)
                    all_actual_ratings.append(actual_rating)
                    
            except Exception as e:
                continue
        
        # Calculate overall metrics
        if len(all_predictions) > 0:
            overall_rmse = np.sqrt(mean_squared_error(all_actual_ratings, all_predictions))
            overall_mae = mean_absolute_error(all_actual_ratings, all_predictions)
            
            return {
                'rmse': overall_rmse,
                'mae': overall_mae,
                'predictions_made': len(all_predictions),
                'users_evaluated': len(test_ratings['UserID'].unique())
            }
        else:
            return {
                'rmse': np.nan,
                'mae': np.nan,
                'predictions_made': 0,
                'users_evaluated': 0
            }
    
    def _evaluate_nmf_model(self, recommender, test_ratings):
        """Evaluate NMF Model on test data."""
        all_predictions = []
        all_actual_ratings = []
        
        print(f"Evaluating NMF Model on {len(test_ratings)} test ratings...")
        
        for _, rating_row in test_ratings.iterrows():
            user_id = rating_row['UserID']
            wine_id = rating_row['WineID']
            actual_rating = rating_row['Rating']
            
            try:
                # Get prediction using the NMF Model
                pred_rating = recommender.predict(user_id, wine_id)
                
                # Only include valid predictions
                if not np.isnan(pred_rating) and pred_rating > 0:
                    all_predictions.append(pred_rating)
                    all_actual_ratings.append(actual_rating)
                    
            except Exception as e:
                continue
        
        # Calculate overall metrics
        if len(all_predictions) > 0:
            overall_rmse = np.sqrt(mean_squared_error(all_actual_ratings, all_predictions))
            overall_mae = mean_absolute_error(all_actual_ratings, all_predictions)
            
            return {
                'rmse': overall_rmse,
                'mae': overall_mae,
                'predictions_made': len(all_predictions),
                'users_evaluated': len(test_ratings['UserID'].unique())
            }
        else:
            return {
                'rmse': np.nan,
                'mae': np.nan,
                'predictions_made': 0,
                'users_evaluated': 0
            }
    
    def run_cross_validation(self):
        """Run cross-validation for all models."""
        print("=" * 80)
        print("MODEL COMPARISON CROSS-VALIDATION")
        print("=" * 80)
        print(f"Folds: {self.n_folds}")
        print(f"Min ratings per user: {self.min_ratings_per_user}")
        print("Splitting by RATINGS (not users) to avoid cold start problem")
        
        # Define models to compare
        models = ['Two Tower', 'Baseline', 'NMF']
        
        try:
            # Step 1: Load and prepare data
            self.load_and_prepare_data()
            
            # Step 2: Create rating folds
            self.create_rating_folds()
            
            # Step 3: Run cross-validation
            print("\n=== RUNNING CROSS-VALIDATION ===")
            
            for fold_num, (train_idx, test_idx) in enumerate(self.rating_folds):
                print(f"\n--- FOLD {fold_num + 1} ---")
                
                # Split data for this fold
                train_ratings = self.ratings.iloc[train_idx]
                test_ratings = self.ratings.iloc[test_idx]
                
                # Train and evaluate each model
                for model_name in models:
                    fold_results = self.train_and_evaluate_model(
                        model_name, train_ratings, test_ratings, fold_num
                    )
                    self.fold_results.append(fold_results)
                    
                    # Print fold results
                    if not np.isnan(fold_results['rmse']):
                        print(f"{model_name}: RMSE={fold_results['rmse']:.4f}, MAE={fold_results['mae']:.4f}")
                    else:
                        print(f"{model_name}: FAILED")
            
            # Step 4: Calculate overall results
            self._calculate_overall_results()
            
            # Step 5: Save results
            self._save_results()
            
            print("\n=== CROSS-VALIDATION COMPLETE ===")
            self._print_summary()
            
        except Exception as e:
            print(f"❌ Cross-validation failed: {e}")
            import traceback
            traceback.print_exc()
    
    def _calculate_overall_results(self):
        """Calculate overall results across all models and folds."""
        print("\n=== CALCULATING OVERALL RESULTS ===")
        
        # Group results by model
        model_results = {}
        for result in self.fold_results:
            model_name = result['model']
            if model_name not in model_results:
                model_results[model_name] = []
            model_results[model_name].append(result)
        
        # Calculate averages for each model
        for model_name, results in model_results.items():
            # Filter out failed folds
            valid_folds = [fold for fold in results if not np.isnan(fold['rmse'])]
            
            if len(valid_folds) == 0:
                print(f"No valid folds found for {model_name}!")
                continue
            
            # Calculate averages
            rmse_scores = [fold['rmse'] for fold in valid_folds]
            mae_scores = [fold['mae'] for fold in valid_folds]
            predictions_counts = [fold['predictions_made'] for fold in valid_folds]
            users_counts = [fold['users_evaluated'] for fold in valid_folds]
            
            # Check for training metrics
            training_rmse_scores = [fold.get('training_rmse', np.nan) for fold in valid_folds if 'training_rmse' in fold]
            
            self.overall_results[model_name] = {
                'n_folds': len(valid_folds),
                'mean_rmse': np.mean(rmse_scores),
                'std_rmse': np.std(rmse_scores),
                'mean_mae': np.mean(mae_scores),
                'std_mae': np.std(mae_scores),
                'total_predictions': sum(predictions_counts),
                'total_users': sum(users_counts),
                'rmse_scores': rmse_scores,
                'mae_scores': mae_scores,
                'mean_training_rmse': np.mean(training_rmse_scores) if training_rmse_scores else np.nan,
                'std_training_rmse': np.std(training_rmse_scores) if training_rmse_scores else np.nan
            }
    
    def _print_summary(self):
        """Print summary of cross-validation results."""
        if not self.overall_results:
            print("No results to summarize!")
            return
        
        print("\n" + "=" * 80)
        print("MODEL COMPARISON SUMMARY")
        print("=" * 80)
        
        # Create comparison table
        print(f"{'Model':<15} {'RMSE':<15} {'MAE':<15} {'Predictions':<12} {'Users':<8}")
        print("-" * 80)
        
        for model_name, results in self.overall_results.items():
            print(f"{model_name.upper():<15} "
                  f"{results['mean_rmse']:.4f}±{results['std_rmse']:.4f} "
                  f"{results['mean_mae']:.4f}±{results['std_mae']:.4f} "
                  f"{results['total_predictions']:<12} "
                  f"{results['total_users']:<8}")
        
        # Rank models by RMSE
        print(f"\n{'RANKING BY RMSE':<20}")
        print("-" * 40)
        sorted_models = sorted(self.overall_results.items(), key=lambda x: x[1]['mean_rmse'])
        for i, (model_name, results) in enumerate(sorted_models, 1):
            print(f"{i}. {model_name.upper():<12} {results['mean_rmse']:.4f}")
        
        # Show training vs test performance for Two Tower
        if 'Two Tower' in self.overall_results:
            tt_results = self.overall_results['Two Tower']
            if not np.isnan(tt_results['mean_training_rmse']):
                print(f"\nTwo Tower Model Training vs Test Performance:")
                print(f"  Training RMSE: {tt_results['mean_training_rmse']:.4f} ± {tt_results['std_training_rmse']:.4f}")
                print(f"  Test RMSE:     {tt_results['mean_rmse']:.4f} ± {tt_results['std_rmse']:.4f}")
                print(f"  Overfitting:   {tt_results['mean_rmse'] - tt_results['mean_training_rmse']:.4f}")
    
    def _save_results(self):
        """Save cross-validation results to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"results/model_comparison_cv_{timestamp}.txt"
        
        # Create results directory if it doesn't exist
        os.makedirs("results", exist_ok=True)
        
        with open(filename, 'w') as f:
            f.write("MODEL COMPARISON CROSS-VALIDATION RESULTS\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Folds: {self.n_folds}\n")
            f.write(f"Min Ratings per User: {self.min_ratings_per_user}\n")
            f.write(f"Dataset: {self.ratings_path}\n")
            f.write(f"Split Method: Rating-based (not user-based)\n\n")
            
            # Overall comparison
            f.write("OVERALL COMPARISON:\n")
            f.write("-" * 20 + "\n")
            for model_name, results in self.overall_results.items():
                f.write(f"\n{model_name.upper()} MODEL:\n")
                f.write(f"  Mean RMSE: {results['mean_rmse']:.4f} ± {results['std_rmse']:.4f}\n")
                f.write(f"  Mean MAE: {results['mean_mae']:.4f} ± {results['std_mae']:.4f}\n")
                f.write(f"  Total Predictions: {results['total_predictions']}\n")
                f.write(f"  Total Users: {results['total_users']}\n")
                f.write(f"  Valid Folds: {results['n_folds']}\n")
                
                if not np.isnan(results['mean_training_rmse']):
                    f.write(f"  Mean Training RMSE: {results['mean_training_rmse']:.4f} ± {results['std_training_rmse']:.4f}\n")
            
            # Per-fold results
            f.write("\n\nPER-FOLD RESULTS:\n")
            f.write("-" * 20 + "\n")
            for result in self.fold_results:
                f.write(f"{result['model']} - Fold {result['fold']}: RMSE={result['rmse']:.4f}, MAE={result['mae']:.4f}\n")
        
        print(f"Results saved to {filename}")


def main():
    """Main function to run model comparison cross-validation."""
    # Use slim dataset for faster training
    ratings_path = 'data/XWines_Slim_150K_ratings.csv'
    wines_path = 'data/XWines_Slim_1K_wines.csv'
    
    # Create and run comparison
    comparison = CVModelComparison(
        ratings_path=ratings_path,
        wines_path=wines_path,
        n_folds=5,
        min_ratings_per_user=20
    )
    
    comparison.run_cross_validation()


if __name__ == "__main__":
    main()
