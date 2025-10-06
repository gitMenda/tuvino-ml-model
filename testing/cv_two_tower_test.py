"""
Cross-Validation Test Script for Two Tower Model

This script implements 5-fold cross-validation for the Two Tower Model using the same
testing approach as other models, with rating-based splits to avoid cold start problems.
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
import warnings
warnings.filterwarnings('ignore')


class CVTwoTowerTester:
    """
    Cross-validation tester for the Two Tower Model with rating-based splits.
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
    
    def train_and_evaluate_fold(self, fold_num, train_ratings_idx, test_ratings_idx):
        """Train and evaluate the Two Tower Model on a specific fold."""
        print(f"\n=== TWO TOWER MODEL - FOLD {fold_num + 1} ===")
        
        # Split data
        train_ratings = self.ratings.iloc[train_ratings_idx]
        test_ratings = self.ratings.iloc[test_ratings_idx]
        
        print(f"Train ratings: {len(train_ratings)}")
        print(f"Test ratings: {len(test_ratings)}")
        
        if len(train_ratings) == 0 or len(test_ratings) == 0:
            print(f"Warning: Fold {fold_num + 1} has empty train or test set!")
            return {
                'model': 'Two Tower',
                'fold': fold_num + 1,
                'train_ratings': len(train_ratings),
                'test_ratings': len(test_ratings),
                'rmse': np.nan,
                'mae': np.nan,
                'predictions_made': 0,
                'users_evaluated': 0
            }
        
        try:
            # Initialize Two Tower Recommender
            print(f"Training Two Tower Model on fold {fold_num + 1}...")
            
            # Create temporary files for this fold
            train_file = f'temp_train_fold_{fold_num + 1}_two_tower.csv'
            test_file = f'temp_test_fold_{fold_num + 1}_two_tower.csv'
            
            train_ratings.to_csv(train_file, index=False)
            test_ratings.to_csv(test_file, index=False)
            
            # Initialize recommender with fold data
            recommender = TwoTowerRecommender(
                data_path=".",  # We'll provide specific file paths
                model_save_path="models"
            )
            
            # Load data for this fold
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
                epochs=30,  # Reduced for faster training
                batch_size=512,  # Increased batch size for efficiency
                learning_rate=0.001
            )
            
            # Store features for prediction
            recommender.user_features = user_features
            recommender.item_features = item_features
            
            # Evaluate on test set
            print(f"Evaluating Two Tower Model on fold {fold_num + 1} test set...")
            fold_results = self._evaluate_fold(recommender, test_ratings)
            
            # Add fold metadata
            fold_results.update({
                'model': 'Two Tower',
                'fold': fold_num + 1,
                'train_ratings': len(train_ratings),
                'test_ratings': len(test_ratings),
                'training_rmse': training_results['final_rmse'],
                'training_mae': training_results['final_mae']
            })
            
            # Clean up temporary files
            if os.path.exists(train_file):
                os.remove(train_file)
            if os.path.exists(test_file):
                os.remove(test_file)
            
            return fold_results
            
        except Exception as e:
            print(f"Error in Two Tower fold {fold_num + 1}: {e}")
            import traceback
            traceback.print_exc()
            
            # Clean up temporary files
            if 'train_file' in locals() and os.path.exists(train_file):
                os.remove(train_file)
            if 'test_file' in locals() and os.path.exists(test_file):
                os.remove(test_file)
            
            return {
                'model': 'Two Tower',
                'fold': fold_num + 1,
                'train_ratings': len(train_ratings),
                'test_ratings': len(test_ratings),
                'rmse': np.nan,
                'mae': np.nan,
                'predictions_made': 0,
                'users_evaluated': 0,
                'error': str(e)
            }
    
    def _evaluate_fold(self, recommender, test_ratings):
        """Evaluate the Two Tower Model on test data."""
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
                pred_rating = self._predict_rating(recommender, user_id, wine_id, device)
                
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
    
    def _predict_rating(self, recommender, user_id, wine_id, device):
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
    
    def run_cross_validation(self):
        """Run cross-validation for the Two Tower Model."""
        print("=" * 80)
        print("TWO TOWER MODEL CROSS-VALIDATION")
        print("=" * 80)
        print(f"Folds: {self.n_folds}")
        print(f"Min ratings per user: {self.min_ratings_per_user}")
        print("Splitting by RATINGS (not users) to avoid cold start problem")
        
        try:
            # Step 1: Load and prepare data
            self.load_and_prepare_data()
            
            # Step 2: Create rating folds
            self.create_rating_folds()
            
            # Step 3: Run cross-validation
            print("\n=== RUNNING CROSS-VALIDATION ===")
            
            for fold_num, (train_idx, test_idx) in enumerate(self.rating_folds):
                print(f"\n--- FOLD {fold_num + 1} ---")
                
                fold_results = self.train_and_evaluate_fold(
                    fold_num, train_idx, test_idx
                )
                self.fold_results.append(fold_results)
                
                # Print fold results
                if not np.isnan(fold_results['rmse']):
                    print(f"Two Tower: RMSE={fold_results['rmse']:.4f}, MAE={fold_results['mae']:.4f}")
                    print(f"  Training RMSE={fold_results.get('training_rmse', 'N/A'):.4f}")
                    print(f"  Predictions made: {fold_results['predictions_made']}")
                else:
                    print(f"Two Tower: FAILED")
            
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
        """Calculate overall results across all folds."""
        print("\n=== CALCULATING OVERALL RESULTS ===")
        
        # Filter out failed folds
        valid_folds = [fold for fold in self.fold_results if not np.isnan(fold['rmse'])]
        
        if len(valid_folds) == 0:
            print("No valid folds found!")
            return
        
        # Calculate averages
        rmse_scores = [fold['rmse'] for fold in valid_folds]
        mae_scores = [fold['mae'] for fold in valid_folds]
        predictions_counts = [fold['predictions_made'] for fold in valid_folds]
        users_counts = [fold['users_evaluated'] for fold in valid_folds]
        training_rmse_scores = [fold.get('training_rmse', np.nan) for fold in valid_folds if 'training_rmse' in fold]
        
        self.overall_results = {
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
        print("TWO TOWER MODEL CROSS-VALIDATION SUMMARY")
        print("=" * 80)
        
        results = self.overall_results
        
        print(f"Valid Folds: {results['n_folds']}")
        print(f"Mean RMSE: {results['mean_rmse']:.4f} ± {results['std_rmse']:.4f}")
        print(f"Mean MAE: {results['mean_mae']:.4f} ± {results['std_mae']:.4f}")
        print(f"Total Predictions: {results['total_predictions']}")
        print(f"Total Users Evaluated: {results['total_users']}")
        
        if not np.isnan(results['mean_training_rmse']):
            print(f"Mean Training RMSE: {results['mean_training_rmse']:.4f} ± {results['std_training_rmse']:.4f}")
        
        print(f"\nPer-fold RMSE scores: {[f'{score:.4f}' for score in results['rmse_scores']]}")
        print(f"Per-fold MAE scores: {[f'{score:.4f}' for score in results['mae_scores']]}")
    
    def _save_results(self):
        """Save cross-validation results to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"results/two_tower_cv_results_{timestamp}.txt"
        
        # Create results directory if it doesn't exist
        os.makedirs("results", exist_ok=True)
        
        with open(filename, 'w') as f:
            f.write("TWO TOWER MODEL CROSS-VALIDATION RESULTS\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Folds: {self.n_folds}\n")
            f.write(f"Min Ratings per User: {self.min_ratings_per_user}\n")
            f.write(f"Dataset: {self.ratings_path}\n")
            f.write(f"Split Method: Rating-based (not user-based)\n\n")
            
            # Overall results
            if self.overall_results:
                results = self.overall_results
                f.write("OVERALL RESULTS:\n")
                f.write("-" * 20 + "\n")
                f.write(f"Valid Folds: {results['n_folds']}\n")
                f.write(f"Mean RMSE: {results['mean_rmse']:.4f} ± {results['std_rmse']:.4f}\n")
                f.write(f"Mean MAE: {results['mean_mae']:.4f} ± {results['std_mae']:.4f}\n")
                f.write(f"Total Predictions: {results['total_predictions']}\n")
                f.write(f"Total Users: {results['total_users']}\n")
                
                if not np.isnan(results['mean_training_rmse']):
                    f.write(f"Mean Training RMSE: {results['mean_training_rmse']:.4f} ± {results['std_training_rmse']:.4f}\n")
            
            # Per-fold results
            f.write("\n\nPER-FOLD RESULTS:\n")
            f.write("-" * 20 + "\n")
            for result in self.fold_results:
                f.write(f"Fold {result['fold']}: RMSE={result['rmse']:.4f}, MAE={result['mae']:.4f}, "
                       f"Predictions={result['predictions_made']}, Users={result['users_evaluated']}\n")
        
        print(f"Results saved to {filename}")


def main():
    """Main function to run Two Tower Model cross-validation."""
    # Use slim dataset for faster training
    ratings_path = 'data/XWines_Slim_150K_ratings.csv'
    wines_path = 'data/XWines_Slim_1K_wines.csv'
    
    # Create and run CV tester
    tester = CVTwoTowerTester(
        ratings_path=ratings_path,
        wines_path=wines_path,
        n_folds=5,
        min_ratings_per_user=20
    )
    
    tester.run_cross_validation()


if __name__ == "__main__":
    main()
