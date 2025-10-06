"""
Comprehensive NCF Model Cross-Validation Test

This script tests the NCF model with different user activity levels:
- Overall: All users regardless of rating count
- <10 ratings: Users with less than 10 ratings
- >=10 ratings: Users with 10 or more ratings
- >=20 ratings: Users with 20 or more ratings
- >=30 ratings: Users with 30 or more ratings

Uses 5-fold cross-validation with rating-based splits.
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
from src.ncf_recommender import NCFRecommender
import warnings
import os
from datetime import datetime
warnings.filterwarnings('ignore')

# Set TensorFlow to use CPU to avoid GPU memory issues
tf.config.set_visible_devices([], 'GPU')

class CVNCFComprehensiveTester:
    """
    Comprehensive cross-validation tester for NCF model across different user activity levels.
    """
    
    def __init__(self, ratings_path, wines_path, n_folds=5):
        self.ratings_path = ratings_path
        self.wines_path = wines_path
        self.n_folds = n_folds
        self.kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        # Results storage
        self.fold_results = []
        self.overall_results = {}
        
        # User activity categories
        self.user_categories = {
            'overall': 'All users',
            'low_activity': 'Users with <10 ratings',
            'medium_activity': 'Users with >=10 ratings',
            'high_activity': 'Users with >=20 ratings',
            'very_high_activity': 'Users with >=30 ratings'
        }
    
    def load_and_prepare_data(self):
        """Load and prepare data for cross-validation."""
        print("=== LOADING AND PREPARING DATA ===")
        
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
        
        # Analyze user activity levels
        self._analyze_user_activity()
        
        # Create user activity categories
        self._create_user_categories()
    
    def _analyze_user_activity(self):
        """Analyze user activity levels in the dataset."""
        print("\n=== USER ACTIVITY ANALYSIS ===")
        
        user_rating_counts = self.ratings['UserID'].value_counts()
        total_users = len(user_rating_counts)
        
        print(f"Total unique users: {total_users}")
        print(f"Rating range per user: {user_rating_counts.min()} to {user_rating_counts.max()}")
        print(f"Average ratings per user: {user_rating_counts.mean():.1f}")
        print(f"Median ratings per user: {user_rating_counts.median():.1f}")
        
        # Activity level breakdown
        activity_breakdown = {
            '<10 ratings': (user_rating_counts < 10).sum(),
            '10-19 ratings': ((user_rating_counts >= 10) & (user_rating_counts < 20)).sum(),
            '20-29 ratings': ((user_rating_counts >= 20) & (user_rating_counts < 30)).sum(),
            '30-49 ratings': ((user_rating_counts >= 30) & (user_rating_counts < 50)).sum(),
            '50+ ratings': (user_rating_counts >= 50).sum()
        }
        
        print("\nUser activity breakdown:")
        for category, count in activity_breakdown.items():
            percentage = (count / total_users) * 100
            print(f"  {category}: {count} users ({percentage:.1f}%)")
        
        self.user_rating_counts = user_rating_counts
    
    def _create_user_categories(self):
        """Create user categories based on activity levels."""
        print("\n=== CREATING USER CATEGORIES ===")
        
        self.user_categories_data = {}
        
        # Overall (all users)
        self.user_categories_data['overall'] = self.ratings.copy()
        print(f"Overall: {len(self.user_categories_data['overall'])} ratings from {self.user_categories_data['overall']['UserID'].nunique()} users")
        
        # Low activity (<10 ratings)
        low_activity_users = self.user_rating_counts[self.user_rating_counts < 10].index
        self.user_categories_data['low_activity'] = self.ratings[self.ratings['UserID'].isin(low_activity_users)].copy()
        print(f"Low activity (<10): {len(self.user_categories_data['low_activity'])} ratings from {self.user_categories_data['low_activity']['UserID'].nunique()} users")
        
        # Medium activity (>=10 ratings)
        medium_activity_users = self.user_rating_counts[self.user_rating_counts >= 10].index
        self.user_categories_data['medium_activity'] = self.ratings[self.ratings['UserID'].isin(medium_activity_users)].copy()
        print(f"Medium activity (>=10): {len(self.user_categories_data['medium_activity'])} ratings from {self.user_categories_data['medium_activity']['UserID'].nunique()} users")
        
        # High activity (>=20 ratings)
        high_activity_users = self.user_rating_counts[self.user_rating_counts >= 20].index
        self.user_categories_data['high_activity'] = self.ratings[self.ratings['UserID'].isin(high_activity_users)].copy()
        print(f"High activity (>=20): {len(self.user_categories_data['high_activity'])} ratings from {self.user_categories_data['high_activity']['UserID'].nunique()} users")
        
        # Very high activity (>=30 ratings)
        very_high_activity_users = self.user_rating_counts[self.user_rating_counts >= 30].index
        self.user_categories_data['very_high_activity'] = self.ratings[self.ratings['UserID'].isin(very_high_activity_users)].copy()
        print(f"Very high activity (>=30): {len(self.user_categories_data['very_high_activity'])} ratings from {self.user_categories_data['very_high_activity']['UserID'].nunique()} users")
    
    def create_rating_folds(self, data):
        """Create rating-based folds for cross-validation."""
        # Get all ratings
        all_ratings = data.index.tolist()
        
        # Create folds
        rating_folds = list(self.kfold.split(all_ratings))
        
        return rating_folds
    
    def train_and_evaluate_ncf_fold(self, data, fold_num, train_idx, test_idx, category):
        """Train and evaluate NCF model on a specific fold and category."""
        print(f"\n=== NCF {category.upper()} - FOLD {fold_num + 1} ===")
        
        # Split data
        train_ratings = data.iloc[train_idx]
        test_ratings = data.iloc[test_idx]
        
        print(f"Train ratings: {len(train_ratings)}")
        print(f"Test ratings: {len(test_ratings)}")
        
        if len(train_ratings) == 0 or len(test_ratings) == 0:
            print(f"Warning: Fold {fold_num + 1} has empty train or test set!")
            return {
                'category': category,
                'fold': fold_num + 1,
                'train_ratings': len(train_ratings),
                'test_ratings': len(test_ratings),
                'rmse': np.nan,
                'mae': np.nan,
                'predictions_made': 0,
                'users_evaluated': 0
            }
        
        try:
            # Initialize NCF Recommender
            recommender = NCFRecommender()
            
            # Prepare data for NCF
            user_ids, item_ids, ratings = recommender.prepare_data_for_ncf(train_ratings)
            
            # Create model
            model = recommender.create_ncf_model(
                embedding_size=64,
                hidden_units=[128, 64, 32],
                dropout_rate=0.2
            )
            
            # Compile model
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=0.001),
                loss='mse',
                metrics=['mae']
            )
            
            # Prepare training data
            train_data = {
                'user_id': user_ids,
                'item_id': item_ids
            }
            
            # Train model
            print(f"Training NCF model for {category}...")
            history = model.fit(
                train_data,
                ratings,
                epochs=15,  # Reduced for faster training
                batch_size=512,
                verbose=0,
                callbacks=[
                    keras.callbacks.EarlyStopping(
                        monitor='loss',
                        patience=3,
                        restore_best_weights=True
                    )
                ]
            )
            
            # Evaluate on test set
            print(f"Evaluating NCF model on test set...")
            fold_results = self._evaluate_ncf_model(model, test_ratings, recommender)
            
            # Add fold metadata
            fold_results.update({
                'category': category,
                'fold': fold_num + 1,
                'train_ratings': len(train_ratings),
                'test_ratings': len(test_ratings),
                'training_epochs': len(history.history['loss'])
            })
            
            # Clear TensorFlow session to free memory
            tf.keras.backend.clear_session()
            
            return fold_results
            
        except Exception as e:
            print(f"Error in NCF {category} fold {fold_num + 1}: {e}")
            import traceback
            traceback.print_exc()
            
            # Clear TensorFlow session
            tf.keras.backend.clear_session()
            
            return {
                'category': category,
                'fold': fold_num + 1,
                'train_ratings': len(train_ratings),
                'test_ratings': len(test_ratings),
                'rmse': np.nan,
                'mae': np.nan,
                'predictions_made': 0,
                'users_evaluated': 0,
                'error': str(e)
            }
    
    def _evaluate_ncf_model(self, model, test_ratings, recommender):
        """Evaluate NCF model on test data."""
        all_predictions = []
        all_actual_ratings = []
        
        print(f"Evaluating NCF model on {len(test_ratings)} test ratings...")
        
        # Prepare test data
        test_user_ids = test_ratings['UserID'].map(recommender.user_mapping).values
        test_item_ids = test_ratings['WineID'].map(recommender.item_mapping).values
        test_ratings_values = test_ratings['Rating'].values
        
        # Filter out any unmapped users/items
        valid_mask = (~pd.isna(test_user_ids)) & (~pd.isna(test_item_ids))
        test_user_ids = test_user_ids[valid_mask]
        test_item_ids = test_item_ids[valid_mask]
        test_ratings_values = test_ratings_values[valid_mask]
        
        if len(test_user_ids) == 0:
            return {
                'rmse': np.nan,
                'mae': np.nan,
                'predictions_made': 0,
                'users_evaluated': 0
            }
        
        # Make predictions
        test_data = {
            'user_id': test_user_ids,
            'item_id': test_item_ids
        }
        
        try:
            predictions = model.predict(test_data, verbose=0).flatten()
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(test_ratings_values, predictions))
            mae = mean_absolute_error(test_ratings_values, predictions)
            
            return {
                'rmse': rmse,
                'mae': mae,
                'predictions_made': len(predictions),
                'users_evaluated': len(test_ratings['UserID'].unique())
            }
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            return {
                'rmse': np.nan,
                'mae': np.nan,
                'predictions_made': 0,
                'users_evaluated': 0
            }
    
    def run_comprehensive_cross_validation(self):
        """Run comprehensive cross-validation for all user categories."""
        print("=" * 80)
        print("COMPREHENSIVE NCF MODEL CROSS-VALIDATION")
        print("=" * 80)
        print(f"Folds: {self.n_folds}")
        print("Testing across different user activity levels")
        print("Splitting by RATINGS (not users) to avoid cold start problem")
        
        try:
            # Step 1: Load and prepare data
            self.load_and_prepare_data()
            
            # Step 2: Run cross-validation for each category
            print("\n=== RUNNING CROSS-VALIDATION ===")
            
            for category, category_name in self.user_categories.items():
                print(f"\n{'='*60}")
                print(f"TESTING {category_name.upper()}")
                print(f"{'='*60}")
                
                data = self.user_categories_data[category]
                
                if len(data) == 0:
                    print(f"No data available for {category_name}")
                    continue
                
                # Create rating folds for this category
                rating_folds = self.create_rating_folds(data)
                
                # Run cross-validation for this category
                for fold_num, (train_idx, test_idx) in enumerate(rating_folds):
                    fold_results = self.train_and_evaluate_ncf_fold(
                        data, fold_num, train_idx, test_idx, category
                    )
                    self.fold_results.append(fold_results)
                    
                    # Print fold results
                    if not np.isnan(fold_results['rmse']):
                        print(f"Fold {fold_num + 1}: RMSE={fold_results['rmse']:.4f}, MAE={fold_results['mae']:.4f}")
                    else:
                        print(f"Fold {fold_num + 1}: FAILED")
            
            # Step 3: Calculate overall results
            self._calculate_overall_results()
            
            # Step 4: Save results
            self._save_results()
            
            print("\n=== CROSS-VALIDATION COMPLETE ===")
            self._print_summary()
            
        except Exception as e:
            print(f"❌ Cross-validation failed: {e}")
            import traceback
            traceback.print_exc()
    
    def _calculate_overall_results(self):
        """Calculate overall results across all categories and folds."""
        print("\n=== CALCULATING OVERALL RESULTS ===")
        
        # Group results by category
        category_results = {}
        for result in self.fold_results:
            category = result['category']
            if category not in category_results:
                category_results[category] = []
            category_results[category].append(result)
        
        # Calculate averages for each category
        for category, results in category_results.items():
            # Filter out failed folds
            valid_folds = [fold for fold in results if not np.isnan(fold['rmse'])]
            
            if len(valid_folds) == 0:
                print(f"No valid folds found for {category}!")
                continue
            
            # Calculate averages
            rmse_scores = [fold['rmse'] for fold in valid_folds]
            mae_scores = [fold['mae'] for fold in valid_folds]
            predictions_counts = [fold['predictions_made'] for fold in valid_folds]
            users_counts = [fold['users_evaluated'] for fold in valid_folds]
            
            # Check for training metrics
            training_epochs = [fold.get('training_epochs', np.nan) for fold in valid_folds if 'training_epochs' in fold]
            
            self.overall_results[category] = {
                'n_folds': len(valid_folds),
                'mean_rmse': np.mean(rmse_scores),
                'std_rmse': np.std(rmse_scores),
                'mean_mae': np.mean(mae_scores),
                'std_mae': np.std(mae_scores),
                'total_predictions': sum(predictions_counts),
                'total_users': sum(users_counts),
                'rmse_scores': rmse_scores,
                'mae_scores': mae_scores,
                'mean_training_epochs': np.mean(training_epochs) if training_epochs else np.nan,
                'std_training_epochs': np.std(training_epochs) if training_epochs else np.nan
            }
    
    def _print_summary(self):
        """Print summary of cross-validation results."""
        if not self.overall_results:
            print("No results to summarize!")
            return
        
        print("\n" + "=" * 80)
        print("COMPREHENSIVE NCF MODEL RESULTS SUMMARY")
        print("=" * 80)
        
        # Create comparison table
        print(f"{'Category':<25} {'RMSE':<15} {'MAE':<15} {'Predictions':<12} {'Users':<8}")
        print("-" * 80)
        
        for category, results in self.overall_results.items():
            category_name = self.user_categories[category]
            print(f"{category_name:<25} "
                  f"{results['mean_rmse']:.4f}±{results['std_rmse']:.4f} "
                  f"{results['mean_mae']:.4f}±{results['std_mae']:.4f} "
                  f"{results['total_predictions']:<12} "
                  f"{results['total_users']:<8}")
        
        # Rank categories by RMSE
        print(f"\n{'RANKING BY RMSE':<25}")
        print("-" * 50)
        sorted_categories = sorted(self.overall_results.items(), key=lambda x: x[1]['mean_rmse'])
        for i, (category, results) in enumerate(sorted_categories, 1):
            category_name = self.user_categories[category]
            print(f"{i}. {category_name:<20} {results['mean_rmse']:.4f}")
        
        # Show training efficiency
        print(f"\n{'TRAINING EFFICIENCY':<25}")
        print("-" * 50)
        for category, results in self.overall_results.items():
            if not np.isnan(results['mean_training_epochs']):
                category_name = self.user_categories[category]
                print(f"{category_name:<25} {results['mean_training_epochs']:.1f}±{results['std_training_epochs']:.1f} epochs")
    
    def _save_results(self):
        """Save cross-validation results to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"results/ncf_comprehensive_cv_{timestamp}.txt"
        
        # Create results directory if it doesn't exist
        os.makedirs("results", exist_ok=True)
        
        with open(filename, 'w') as f:
            f.write("COMPREHENSIVE NCF MODEL CROSS-VALIDATION RESULTS\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Folds: {self.n_folds}\n")
            f.write(f"Dataset: {self.ratings_path}\n")
            f.write(f"Split Method: Rating-based (not user-based)\n\n")
            
            # Overall comparison
            f.write("RESULTS BY USER ACTIVITY LEVEL:\n")
            f.write("-" * 40 + "\n")
            for category, results in self.overall_results.items():
                category_name = self.user_categories[category]
                f.write(f"\n{category_name.upper()}:\n")
                f.write(f"  Mean RMSE: {results['mean_rmse']:.4f} ± {results['std_rmse']:.4f}\n")
                f.write(f"  Mean MAE: {results['mean_mae']:.4f} ± {results['std_mae']:.4f}\n")
                f.write(f"  Total Predictions: {results['total_predictions']}\n")
                f.write(f"  Total Users: {results['total_users']}\n")
                f.write(f"  Valid Folds: {results['n_folds']}\n")
                
                if not np.isnan(results['mean_training_epochs']):
                    f.write(f"  Mean Training Epochs: {results['mean_training_epochs']:.1f} ± {results['std_training_epochs']:.1f}\n")
            
            # Per-fold results
            f.write("\n\nPER-FOLD RESULTS:\n")
            f.write("-" * 20 + "\n")
            for result in self.fold_results:
                category_name = self.user_categories[result['category']]
                f.write(f"{category_name} - Fold {result['fold']}: RMSE={result['rmse']:.4f}, MAE={result['mae']:.4f}\n")
        
        print(f"Results saved to {filename}")


def main():
    """Main function to run comprehensive NCF cross-validation."""
    # Use slim dataset
    ratings_path = 'data/XWines_Slim_150K_ratings.csv'
    wines_path = 'data/XWines_Slim_1K_wines.csv'
    
    # Create and run comprehensive tester
    tester = CVNCFComprehensiveTester(
        ratings_path=ratings_path,
        wines_path=wines_path,
        n_folds=5
    )
    
    tester.run_comprehensive_cross_validation()


if __name__ == "__main__":
    main()
