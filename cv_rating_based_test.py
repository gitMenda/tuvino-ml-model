"""
Cross-Validation Test Script with Rating-Based Splits

This script implements proper cross-validation by splitting RATINGS (not users)
to avoid the cold start problem. This allows us to test on the same users
but with different ratings, which is more realistic for recommender systems.

The issue with user-based splits was that test users were completely unseen,
causing all models to return default values (3.0), leading to identical results.
"""

import pandas as pd
import numpy as np
import pickle
import os
import psutil
import gc
from datetime import datetime
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
from lightfm_hybrid_recommender import LightFMHybridWineRecommender
from cv_tree_deepfm_test import CVTreeDeepFMRecommender
from cv_real_deepfm_test import CVRealDeepFMRecommender
from cv_fixed_deepfm_test import CVFixedDeepFMRecommender
from cv_two_tower_test import CVTwoTowerTester
import warnings
warnings.filterwarnings('ignore')


class CVRatingBasedTester:
    """
    Cross-validation tester with rating-based splits to avoid cold start problem.
    """
    
    def __init__(self, ratings_path, wines_path, n_folds=3, min_ratings_per_user=20):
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
    
    def train_and_evaluate_fold(self, fold_num, train_ratings_idx, test_ratings_idx, model_name, model_class):
        """Train and evaluate a specific model on a specific fold."""
        print(f"\n=== {model_name.upper()} - FOLD {fold_num + 1} ===")
        
        # Split data
        train_ratings = self.ratings.iloc[train_ratings_idx]
        test_ratings = self.ratings.iloc[test_ratings_idx]
        
        print(f"Train ratings: {len(train_ratings)}")
        print(f"Test ratings: {len(test_ratings)}")
        
        if len(train_ratings) == 0 or len(test_ratings) == 0:
            print(f"Warning: Fold {fold_num + 1} has empty train or test set!")
            return {
                'model': model_name,
                'fold': fold_num + 1,
                'train_ratings': len(train_ratings),
                'test_ratings': len(test_ratings),
                'rmse': np.nan,
                'mae': np.nan,
                'predictions_made': 0,
                'users_evaluated': 0
            }
        
        try:
            # Train model on this fold
            print(f"Training {model_name} on fold {fold_num + 1}...")
            
            if model_name == 'Hybrid':
                # Create temporary file
                train_file = f'temp_train_fold_{fold_num + 1}_{model_name}.csv'
                train_ratings.to_csv(train_file, index=False)
                
                recommender = model_class(
                    ratings_path=train_file,
                    wines_path=self.wines_path,
                    sample_size=len(train_ratings)
                )
                
                # Train models
                collab_rmse, collab_mae = recommender.train_collaborative_model()
                content_rmse, content_mae = recommender.train_content_model()
                
                # Clean up
                if os.path.exists(train_file):
                    os.remove(train_file)
                    
            else:
                # For other models
                recommender = model_class(train_ratings, self.wines)
                recommender.prepare_data()
                
                if hasattr(recommender, 'create_model'):
                    recommender.create_model()
                
                if hasattr(recommender, 'train_model'):
                    recommender.train_model()
                elif hasattr(recommender, 'train_models'):
                    recommender.train_models()
            
            # Evaluate on test set
            print(f"Evaluating {model_name} on fold {fold_num + 1} test set...")
            fold_results = self._evaluate_fold(recommender, test_ratings, model_name)
            
            # Add fold metadata
            fold_results.update({
                'model': model_name,
                'fold': fold_num + 1,
                'train_ratings': len(train_ratings),
                'test_ratings': len(test_ratings)
            })
            
            return fold_results
            
        except Exception as e:
            print(f"Error in {model_name} fold {fold_num + 1}: {e}")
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
    
    def _evaluate_fold(self, recommender, test_ratings, model_name):
        """Evaluate a model on test data."""
        all_predictions = []
        all_actual_ratings = []
        user_results = []
        
        print(f"Evaluating {model_name} on {len(test_ratings)} test ratings...")
        
        for _, rating_row in test_ratings.iterrows():
            user_id = rating_row['UserID']
            wine_id = rating_row['WineID']
            actual_rating = rating_row['Rating']
            
            try:
                # Get prediction based on model type
                if model_name == 'Hybrid':
                    pred_rating = recommender.predict_rating(user_id, wine_id)
                elif model_name == 'Tree DeepFM':
                    pred_rating = recommender.predict_rating(user_id, wine_id, 'hybrid')
                else:  # Real DeepFM, Fixed DeepFM
                    pred_rating = recommender.predict_rating(user_id, wine_id)
                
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
                'users_evaluated': len(test_ratings['UserID'].unique()),
                'user_results': []
            }
        else:
            return {
                'rmse': np.nan,
                'mae': np.nan,
                'predictions_made': 0,
                'users_evaluated': 0,
                'user_results': []
            }
    
    def run_cross_validation(self):
        """Run cross-validation for all models."""
        print("=" * 80)
        print("RATING-BASED CROSS-VALIDATION")
        print("=" * 80)
        print(f"Folds: {self.n_folds}")
        print(f"Min ratings per user: {self.min_ratings_per_user}")
        print("Splitting by RATINGS (not users) to avoid cold start problem")
        
        try:
            # Step 1: Load and prepare data
            self.load_and_prepare_data()
            
            # Step 2: Create rating folds
            self.create_rating_folds()
            
            # Step 3: Define models
            models = {
                'Hybrid': LightFMHybridWineRecommender,
                'Tree DeepFM': CVTreeDeepFMRecommender,
                'Real DeepFM': CVRealDeepFMRecommender,
                'Fixed DeepFM': CVFixedDeepFMRecommender,
                'Two Tower': CVTwoTowerTester
            }
            
            # Step 4: Run cross-validation for all models
            print("\n=== RUNNING CROSS-VALIDATION ===")
            
            for fold_num, (train_idx, test_idx) in enumerate(self.rating_folds):
                print(f"\n--- FOLD {fold_num + 1} ---")
                
                for model_name, model_class in models.items():
                    if model_name == 'Two Tower':
                        # Handle Two Tower model separately
                        two_tower_tester = CVTwoTowerTester(
                            ratings_path=self.ratings_path,
                            wines_path=self.wines_path,
                            n_folds=1,  # Single fold for this specific test
                            min_ratings_per_user=self.min_ratings_per_user
                        )
                        two_tower_tester.ratings = self.ratings
                        two_tower_tester.wines = self.wines
                        two_tower_tester.valid_users = self.valid_users
                        two_tower_tester.rating_folds = [(train_idx, test_idx)]
                        
                        fold_results = two_tower_tester.train_and_evaluate_fold(
                            fold_num, train_idx, test_idx
                        )
                    else:
                        fold_results = self.train_and_evaluate_fold(
                            fold_num, train_idx, test_idx, model_name, model_class
                        )
                    
                    self.fold_results.append(fold_results)
                    
                    # Print fold results
                    if not np.isnan(fold_results['rmse']):
                        print(f"{model_name}: RMSE={fold_results['rmse']:.4f}, MAE={fold_results['mae']:.4f}")
                    else:
                        print(f"{model_name}: FAILED")
            
            # Step 5: Calculate overall results
            self._calculate_overall_results()
            
            # Step 6: Save results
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
            
            self.overall_results[model_name] = {
                'n_folds': len(valid_folds),
                'mean_rmse': np.mean(rmse_scores),
                'std_rmse': np.std(rmse_scores),
                'mean_mae': np.mean(mae_scores),
                'std_mae': np.std(mae_scores),
                'total_predictions': sum(predictions_counts),
                'total_users': sum(users_counts),
                'rmse_scores': rmse_scores,
                'mae_scores': mae_scores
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
        print(f"{'Model':<20} {'RMSE':<15} {'MAE':<15} {'Predictions':<12} {'Users':<8}")
        print("-" * 80)
        
        for model_name, results in self.overall_results.items():
            print(f"{model_name.upper():<20} "
                  f"{results['mean_rmse']:.4f}±{results['std_rmse']:.4f} "
                  f"{results['mean_mae']:.4f}±{results['std_mae']:.4f} "
                  f"{results['total_predictions']:<12} "
                  f"{results['total_users']:<8}")
        
        # Rank models by RMSE
        print(f"\n{'RANKING BY RMSE':<20}")
        print("-" * 40)
        sorted_models = sorted(self.overall_results.items(), key=lambda x: x[1]['mean_rmse'])
        for i, (model_name, results) in enumerate(sorted_models, 1):
            print(f"{i}. {model_name.upper():<15} {results['mean_rmse']:.4f}")
    
    def _save_results(self):
        """Save cross-validation results to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"cv_rating_based_results_{timestamp}.txt"
        
        with open(filename, 'w') as f:
            f.write("RATING-BASED CROSS-VALIDATION RESULTS\n")
            f.write("=" * 40 + "\n\n")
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
            
            # Per-fold results
            f.write("\n\nPER-FOLD RESULTS:\n")
            f.write("-" * 20 + "\n")
            for result in self.fold_results:
                f.write(f"{result['model']} - Fold {result['fold']}: RMSE={result['rmse']:.4f}, MAE={result['mae']:.4f}\n")
        
        print(f"Results saved to {filename}")


def main():
    """Main function to run cross-validation."""
    # Use slim dataset for faster training
    ratings_path = '/home/menda/Documents/FIUBA/Modelo - Trabajo Profesional /data/XWines_Slim_150K_ratings.csv'
    wines_path = '/home/menda/Documents/FIUBA/Modelo - Trabajo Profesional /data/XWines_Slim_1K_wines.csv'
    
    # Create and run CV tester
    tester = CVRatingBasedTester(
        ratings_path=ratings_path,
        wines_path=wines_path,
        n_folds=3,
        min_ratings_per_user=20
    )
    
    tester.run_cross_validation()


if __name__ == "__main__":
    main()

