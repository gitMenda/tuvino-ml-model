"""
Comprehensive NCF Model Cross-Validation Test with Full Datasets

This script tests the NCF model using the full datasets with the following methodology:
1. Create a subset: Full wines dataset + 1M ratings
2. Add user rating count column
3. Apply 5-fold cross-validation across all users
4. For each fold, train on 80% and validate on 20%
5. Calculate RMSE/MAE per user category within each fold
6. Calculate UserRMSE and UserMAE (per-user metrics)

This ensures users with more ratings are not overrepresented in the results.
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

class CVNCFFullDatasetTester:
    """
    Comprehensive cross-validation tester for NCF model using full datasets.
    """
    
    def __init__(self, full_ratings_path, full_wines_path, subset_ratings_path, subset_wines_path, n_folds=5):
        self.full_ratings_path = full_ratings_path
        self.full_wines_path = full_wines_path
        self.subset_ratings_path = subset_ratings_path
        self.subset_wines_path = subset_wines_path
        self.n_folds = n_folds
        self.kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        # Results storage
        self.fold_results = []
        self.category_results = {}
        self.user_results = {}
        
        # User activity categories
        self.user_categories = {
            'low_activity': 'Users with <10 ratings',
            'medium_activity': 'Users with 10-19 ratings',
            'high_activity': 'Users with 20-29 ratings',
            'very_high_activity': 'Users with 30-49 ratings',
            'extreme_activity': 'Users with 50+ ratings'
        }
    
    def create_subset_dataset(self, n_ratings=1000000):
        """Create a subset of the full dataset for testing."""
        print("=== CREATING SUBSET DATASET ===")
        
        # Load full datasets
        print("Loading full datasets...")
        full_ratings = pd.read_csv(self.full_ratings_path)
        full_wines = pd.read_csv(self.full_wines_path)
        
        print(f"Full ratings: {len(full_ratings)} ratings")
        print(f"Full wines: {len(full_wines)} wines")
        
        # Filter ratings to only include wines that exist
        full_ratings = full_ratings[full_ratings['WineID'].isin(full_wines['WineID'])]
        print(f"After filtering for existing wines: {len(full_ratings)} ratings")
        
        # Remove duplicate ratings
        full_ratings = full_ratings.drop_duplicates(subset=['UserID', 'WineID', 'Vintage'])
        print(f"After removing duplicates: {len(full_ratings)} ratings")
        
        # Sample n_ratings ratings
        if len(full_ratings) > n_ratings:
            subset_ratings = full_ratings.sample(n=n_ratings, random_state=42)
            print(f"Sampled {n_ratings} ratings from {len(full_ratings)} total ratings")
        else:
            subset_ratings = full_ratings
            print(f"Using all {len(full_ratings)} ratings (less than requested {n_ratings})")
        
        # Save subset datasets
        subset_ratings.to_csv(self.subset_ratings_path, index=False)
        full_wines.to_csv(self.subset_wines_path, index=False)
        
        print(f"Subset datasets saved:")
        print(f"  Ratings: {self.subset_ratings_path}")
        print(f"  Wines: {self.subset_wines_path}")
        
        return subset_ratings, full_wines
    
    def load_and_prepare_data(self):
        """Load and prepare the subset dataset for cross-validation."""
        print("=== LOADING AND PREPARING DATA ===")
        
        # Load subset data
        print("Loading subset datasets...")
        self.ratings = pd.read_csv(self.subset_ratings_path)
        self.wines = pd.read_csv(self.subset_wines_path)
        
        print(f"Loaded {len(self.ratings)} ratings and {len(self.wines)} wines")
        
        # Add user rating count column
        print("Adding user rating count column...")
        user_rating_counts = self.ratings['UserID'].value_counts()
        self.ratings['UserRatingCount'] = self.ratings['UserID'].map(user_rating_counts)
        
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
        
        # Low activity (<10 ratings)
        low_activity_users = self.user_rating_counts[self.user_rating_counts < 10].index
        self.user_categories_data['low_activity'] = self.ratings[self.ratings['UserID'].isin(low_activity_users)].copy()
        print(f"Low activity (<10): {len(self.user_categories_data['low_activity'])} ratings from {self.user_categories_data['low_activity']['UserID'].nunique()} users")
        
        # Medium activity (10-19 ratings)
        medium_activity_users = self.user_rating_counts[(self.user_rating_counts >= 10) & (self.user_rating_counts < 20)].index
        self.user_categories_data['medium_activity'] = self.ratings[self.ratings['UserID'].isin(medium_activity_users)].copy()
        print(f"Medium activity (10-19): {len(self.user_categories_data['medium_activity'])} ratings from {self.user_categories_data['medium_activity']['UserID'].nunique()} users")
        
        # High activity (20-29 ratings)
        high_activity_users = self.user_rating_counts[(self.user_rating_counts >= 20) & (self.user_rating_counts < 30)].index
        self.user_categories_data['high_activity'] = self.ratings[self.ratings['UserID'].isin(high_activity_users)].copy()
        print(f"High activity (20-29): {len(self.user_categories_data['high_activity'])} ratings from {self.user_categories_data['high_activity']['UserID'].nunique()} users")
        
        # Very high activity (30-49 ratings)
        very_high_activity_users = self.user_rating_counts[(self.user_rating_counts >= 30) & (self.user_rating_counts < 50)].index
        self.user_categories_data['very_high_activity'] = self.ratings[self.ratings['UserID'].isin(very_high_activity_users)].copy()
        print(f"Very high activity (30-49): {len(self.user_categories_data['very_high_activity'])} ratings from {self.user_categories_data['very_high_activity']['UserID'].nunique()} users")
        
        # Extreme activity (50+ ratings)
        extreme_activity_users = self.user_rating_counts[self.user_rating_counts >= 50].index
        self.user_categories_data['extreme_activity'] = self.ratings[self.ratings['UserID'].isin(extreme_activity_users)].copy()
        print(f"Extreme activity (50+): {len(self.user_categories_data['extreme_activity'])} ratings from {self.user_categories_data['extreme_activity']['UserID'].nunique()} users")
    
    def create_user_folds(self):
        """Create user-based folds for cross-validation."""
        print("=== CREATING USER FOLDS ===")
        
        # Get all unique users
        all_users = self.ratings['UserID'].unique()
        print(f"Creating {self.n_folds} folds from {len(all_users)} users")
        
        # Create folds using user indices
        user_indices = np.arange(len(all_users))
        self.user_folds = list(self.kfold.split(user_indices))
        
        for i, (train_idx, test_idx) in enumerate(self.user_folds):
            train_users = all_users[train_idx]
            test_users = all_users[test_idx]
            train_user_count = len(train_users)
            test_user_count = len(test_users)
            print(f"Fold {i+1}: {train_user_count} train users, {test_user_count} test users")
    
    def train_and_evaluate_fold(self, fold_num, train_idx, test_idx):
        """Train and evaluate NCF model on a specific fold."""
        print(f"\n=== FOLD {fold_num + 1} ===")
        
        # Get all unique users
        all_users = self.ratings['UserID'].unique()
        train_users = all_users[train_idx]
        test_users = all_users[test_idx]
        
        # Split data by users
        train_ratings = self.ratings[self.ratings['UserID'].isin(train_users)]
        test_ratings = self.ratings[self.ratings['UserID'].isin(test_users)]
        
        print(f"Train ratings: {len(train_ratings)} from {len(train_users)} users")
        print(f"Test ratings: {len(test_ratings)} from {len(test_users)} users")
        
        if len(train_ratings) == 0 or len(test_ratings) == 0:
            print(f"Warning: Fold {fold_num + 1} has empty train or test set!")
            return self._create_empty_fold_result(fold_num, train_ratings, test_ratings)
        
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
            print(f"Training NCF model for fold {fold_num + 1}...")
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
            fold_results = self._evaluate_fold(model, test_ratings, recommender, fold_num)
            
            # Clear TensorFlow session to free memory
            tf.keras.backend.clear_session()
            
            return fold_results
            
        except Exception as e:
            print(f"Error in fold {fold_num + 1}: {e}")
            import traceback
            traceback.print_exc()
            
            # Clear TensorFlow session
            tf.keras.backend.clear_session()
            
            return self._create_empty_fold_result(fold_num, train_ratings, test_ratings, str(e))
    
    def _evaluate_fold(self, model, test_ratings, recommender, fold_num):
        """Evaluate NCF model on test data and calculate per-category metrics."""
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
        test_ratings_filtered = test_ratings[valid_mask].copy()
        
        if len(test_user_ids) == 0:
            return self._create_empty_fold_result(fold_num, test_ratings, test_ratings)
        
        # Make predictions
        test_data = {
            'user_id': test_user_ids,
            'item_id': test_item_ids
        }
        
        try:
            predictions = model.predict(test_data, verbose=0).flatten()
            
            # Add predictions to test_ratings_filtered
            test_ratings_filtered = test_ratings_filtered.copy()
            test_ratings_filtered['Prediction'] = predictions
            
            # Calculate overall metrics
            overall_rmse = np.sqrt(mean_squared_error(test_ratings_values, predictions))
            overall_mae = mean_absolute_error(test_ratings_values, predictions)
            
            # Calculate per-category metrics
            category_metrics = self._calculate_category_metrics(test_ratings_filtered)
            
            # Calculate per-user metrics
            user_metrics = self._calculate_user_metrics(test_ratings_filtered)
            
            return {
                'fold': fold_num + 1,
                'train_ratings': len(test_ratings),
                'test_ratings': len(test_ratings_filtered),
                'overall_rmse': overall_rmse,
                'overall_mae': overall_mae,
                'category_metrics': category_metrics,
                'user_metrics': user_metrics,
                'predictions_made': len(predictions),
                'users_evaluated': len(test_ratings_filtered['UserID'].unique())
            }
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            return self._create_empty_fold_result(fold_num, test_ratings, test_ratings, str(e))
    
    def _calculate_category_metrics(self, test_ratings_with_predictions):
        """Calculate RMSE and MAE for each user category."""
        category_metrics = {}
        
        for category, category_name in self.user_categories.items():
            if category in self.user_categories_data:
                # Get users in this category
                category_users = self.user_categories_data[category]['UserID'].unique()
                
                # Filter test ratings for this category
                category_test = test_ratings_with_predictions[
                    test_ratings_with_predictions['UserID'].isin(category_users)
                ]
                
                if len(category_test) > 0:
                    actual = category_test['Rating'].values
                    predicted = category_test['Prediction'].values
                    
                    rmse = np.sqrt(mean_squared_error(actual, predicted))
                    mae = mean_absolute_error(actual, predicted)
                    
                    category_metrics[category] = {
                        'rmse': rmse,
                        'mae': mae,
                        'predictions': len(category_test),
                        'users': len(category_test['UserID'].unique())
                    }
                else:
                    category_metrics[category] = {
                        'rmse': np.nan,
                        'mae': np.nan,
                        'predictions': 0,
                        'users': 0
                    }
        
        return category_metrics
    
    def _calculate_user_metrics(self, test_ratings_with_predictions):
        """Calculate per-user RMSE and MAE."""
        user_rmse_list = []
        user_mae_list = []
        
        for user_id in test_ratings_with_predictions['UserID'].unique():
            user_ratings = test_ratings_with_predictions[
                test_ratings_with_predictions['UserID'] == user_id
            ]
            
            if len(user_ratings) > 0:
                actual = user_ratings['Rating'].values
                predicted = user_ratings['Prediction'].values
                
                user_rmse = np.sqrt(mean_squared_error(actual, predicted))
                user_mae = mean_absolute_error(actual, predicted)
                
                user_rmse_list.append(user_rmse)
                user_mae_list.append(user_mae)
        
        return {
            'user_rmse_mean': np.mean(user_rmse_list) if user_rmse_list else np.nan,
            'user_rmse_std': np.std(user_rmse_list) if user_rmse_list else np.nan,
            'user_mae_mean': np.mean(user_mae_list) if user_mae_list else np.nan,
            'user_mae_std': np.std(user_mae_list) if user_mae_list else np.nan,
            'users_evaluated': len(user_rmse_list)
        }
    
    def _create_empty_fold_result(self, fold_num, train_ratings, test_ratings, error=None):
        """Create empty result for failed folds."""
        result = {
            'fold': fold_num + 1,
            'train_ratings': len(train_ratings),
            'test_ratings': len(test_ratings),
            'overall_rmse': np.nan,
            'overall_mae': np.nan,
            'category_metrics': {},
            'user_metrics': {
                'user_rmse_mean': np.nan,
                'user_rmse_std': np.nan,
                'user_mae_mean': np.nan,
                'user_mae_std': np.nan,
                'users_evaluated': 0
            },
            'predictions_made': 0,
            'users_evaluated': 0
        }
        
        if error:
            result['error'] = error
        
        return result
    
    def run_comprehensive_cross_validation(self):
        """Run comprehensive cross-validation for all user categories."""
        print("=" * 80)
        print("COMPREHENSIVE NCF MODEL CROSS-VALIDATION - FULL DATASET")
        print("=" * 80)
        print(f"Folds: {self.n_folds}")
        print("Testing across different user activity levels")
        print("Using per-user metrics to avoid overrepresentation")
        
        try:
            # Step 1: Create subset dataset if it doesn't exist
            if not os.path.exists(self.subset_ratings_path) or not os.path.exists(self.subset_wines_path):
                self.create_subset_dataset()
            
            # Step 2: Load and prepare data
            self.load_and_prepare_data()
            
            # Step 3: Create user folds
            self.create_user_folds()
            
            # Step 4: Run cross-validation
            print("\n=== RUNNING CROSS-VALIDATION ===")
            
            for fold_num, (train_idx, test_idx) in enumerate(self.user_folds):
                fold_results = self.train_and_evaluate_fold(fold_num, train_idx, test_idx)
                self.fold_results.append(fold_results)
                
                # Print fold results
                if not np.isnan(fold_results['overall_rmse']):
                    print(f"Fold {fold_num + 1}: Overall RMSE={fold_results['overall_rmse']:.4f}, MAE={fold_results['overall_mae']:.4f}")
                    print(f"  User RMSE={fold_results['user_metrics']['user_rmse_mean']:.4f}, User MAE={fold_results['user_metrics']['user_mae_mean']:.4f}")
                else:
                    print(f"Fold {fold_num + 1}: FAILED")
            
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
        """Calculate overall results across all folds and categories."""
        print("\n=== CALCULATING OVERALL RESULTS ===")
        
        # Calculate overall metrics
        valid_folds = [fold for fold in self.fold_results if not np.isnan(fold['overall_rmse'])]
        
        if len(valid_folds) == 0:
            print("No valid folds found!")
            return
        
        # Overall metrics
        overall_rmse_scores = [fold['overall_rmse'] for fold in valid_folds]
        overall_mae_scores = [fold['overall_mae'] for fold in valid_folds]
        
        self.overall_results = {
            'n_folds': len(valid_folds),
            'mean_rmse': np.mean(overall_rmse_scores),
            'std_rmse': np.std(overall_rmse_scores),
            'mean_mae': np.mean(overall_mae_scores),
            'std_mae': np.std(overall_mae_scores),
            'rmse_scores': overall_rmse_scores,
            'mae_scores': overall_mae_scores
        }
        
        # Calculate per-category results
        self.category_results = {}
        for category in self.user_categories.keys():
            category_rmse_scores = []
            category_mae_scores = []
            
            for fold in valid_folds:
                if category in fold['category_metrics']:
                    metrics = fold['category_metrics'][category]
                    if not np.isnan(metrics['rmse']):
                        category_rmse_scores.append(metrics['rmse'])
                        category_mae_scores.append(metrics['mae'])
            
            if category_rmse_scores:
                self.category_results[category] = {
                    'mean_rmse': np.mean(category_rmse_scores),
                    'std_rmse': np.std(category_rmse_scores),
                    'mean_mae': np.mean(category_mae_scores),
                    'std_mae': np.std(category_mae_scores),
                    'n_folds': len(category_rmse_scores),
                    'rmse_scores': category_rmse_scores,
                    'mae_scores': category_mae_scores
                }
        
        # Calculate per-user results
        user_rmse_scores = [fold['user_metrics']['user_rmse_mean'] for fold in valid_folds if not np.isnan(fold['user_metrics']['user_rmse_mean'])]
        user_mae_scores = [fold['user_metrics']['user_mae_mean'] for fold in valid_folds if not np.isnan(fold['user_metrics']['user_mae_mean'])]
        
        self.user_results = {
            'mean_user_rmse': np.mean(user_rmse_scores),
            'std_user_rmse': np.std(user_rmse_scores),
            'mean_user_mae': np.mean(user_mae_scores),
            'std_user_mae': np.std(user_mae_scores),
            'n_folds': len(user_rmse_scores),
            'user_rmse_scores': user_rmse_scores,
            'user_mae_scores': user_mae_scores
        }
    
    def _print_summary(self):
        """Print summary of cross-validation results."""
        if not self.overall_results:
            print("No results to summarize!")
            return
        
        print("\n" + "=" * 80)
        print("COMPREHENSIVE NCF MODEL RESULTS SUMMARY - FULL DATASET")
        print("=" * 80)
        
        # Overall results
        print(f"\nOVERALL RESULTS:")
        print(f"  RMSE: {self.overall_results['mean_rmse']:.4f} ± {self.overall_results['std_rmse']:.4f}")
        print(f"  MAE:  {self.overall_results['mean_mae']:.4f} ± {self.overall_results['std_mae']:.4f}")
        
        # Per-user results
        print(f"\nPER-USER RESULTS (UserRMSE/UserMAE):")
        print(f"  User RMSE: {self.user_results['mean_user_rmse']:.4f} ± {self.user_results['std_user_rmse']:.4f}")
        print(f"  User MAE:  {self.user_results['mean_user_mae']:.4f} ± {self.user_results['std_user_mae']:.4f}")
        
        # Per-category results
        print(f"\nPER-CATEGORY RESULTS:")
        print(f"{'Category':<25} {'RMSE':<15} {'MAE':<15} {'Folds':<8}")
        print("-" * 70)
        
        for category, results in self.category_results.items():
            category_name = self.user_categories[category]
            print(f"{category_name:<25} "
                  f"{results['mean_rmse']:.4f}±{results['std_rmse']:.4f} "
                  f"{results['mean_mae']:.4f}±{results['std_mae']:.4f} "
                  f"{results['n_folds']:<8}")
        
        # Rank categories by RMSE
        print(f"\n{'RANKING BY RMSE':<25}")
        print("-" * 50)
        sorted_categories = sorted(self.category_results.items(), key=lambda x: x[1]['mean_rmse'])
        for i, (category, results) in enumerate(sorted_categories, 1):
            category_name = self.user_categories[category]
            print(f"{i}. {category_name:<20} {results['mean_rmse']:.4f}")
    
    def _save_results(self):
        """Save cross-validation results to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"results/ncf_full_dataset_cv_{timestamp}.txt"
        
        # Create results directory if it doesn't exist
        os.makedirs("results", exist_ok=True)
        
        with open(filename, 'w') as f:
            f.write("COMPREHENSIVE NCF MODEL CROSS-VALIDATION RESULTS - FULL DATASET\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Folds: {self.n_folds}\n")
            f.write(f"Dataset: {self.subset_ratings_path}\n")
            f.write(f"Split Method: User-based cross-validation\n")
            f.write(f"Training: 80% of users, Testing: 20% of users\n\n")
            
            # Check if we have results
            if hasattr(self, 'overall_results') and self.overall_results:
                # Overall results
                f.write("OVERALL RESULTS:\n")
                f.write("-" * 20 + "\n")
                f.write(f"Mean RMSE: {self.overall_results['mean_rmse']:.4f} ± {self.overall_results['std_rmse']:.4f}\n")
                f.write(f"Mean MAE: {self.overall_results['mean_mae']:.4f} ± {self.overall_results['std_mae']:.4f}\n")
                f.write(f"Valid Folds: {self.overall_results['n_folds']}\n\n")
                
                # Per-user results
                if hasattr(self, 'user_results') and self.user_results:
                    f.write("PER-USER RESULTS (UserRMSE/UserMAE):\n")
                    f.write("-" * 40 + "\n")
                    f.write(f"Mean User RMSE: {self.user_results['mean_user_rmse']:.4f} ± {self.user_results['std_user_rmse']:.4f}\n")
                    f.write(f"Mean User MAE: {self.user_results['mean_user_mae']:.4f} ± {self.user_results['std_user_mae']:.4f}\n")
                    f.write(f"Valid Folds: {self.user_results['n_folds']}\n\n")
                
                # Per-category results
                if hasattr(self, 'category_results') and self.category_results:
                    f.write("PER-CATEGORY RESULTS:\n")
                    f.write("-" * 25 + "\n")
                    for category, results in self.category_results.items():
                        category_name = self.user_categories[category]
                        f.write(f"\n{category_name.upper()}:\n")
                        f.write(f"  Mean RMSE: {results['mean_rmse']:.4f} ± {results['std_rmse']:.4f}\n")
                        f.write(f"  Mean MAE: {results['mean_mae']:.4f} ± {results['std_mae']:.4f}\n")
                        f.write(f"  Valid Folds: {results['n_folds']}\n")
            else:
                f.write("No valid results found - all folds failed.\n")
            
            # Per-fold results
            f.write("\n\nPER-FOLD RESULTS:\n")
            f.write("-" * 20 + "\n")
            for result in self.fold_results:
                f.write(f"Fold {result['fold']}: Overall RMSE={result['overall_rmse']:.4f}, MAE={result['overall_mae']:.4f}\n")
                if 'user_metrics' in result:
                    f.write(f"  User RMSE={result['user_metrics']['user_rmse_mean']:.4f}, User MAE={result['user_metrics']['user_mae_mean']:.4f}\n")
        
        print(f"Results saved to {filename}")


def main():
    """Main function to run comprehensive NCF cross-validation with full dataset."""
    # Full dataset paths
    full_ratings_path = 'data/XWines_Full_21M_ratings.csv'
    full_wines_path = 'data/XWines_Full_100K_wines.csv'
    
    # Subset dataset paths
    subset_ratings_path = 'data/XWines_Subset_1M_ratings.csv'
    subset_wines_path = 'data/XWines_Subset_100K_wines.csv'
    
    # Create and run comprehensive tester
    tester = CVNCFFullDatasetTester(
        full_ratings_path=full_ratings_path,
        full_wines_path=full_wines_path,
        subset_ratings_path=subset_ratings_path,
        subset_wines_path=subset_wines_path,
        n_folds=5
    )
    
    tester.run_comprehensive_cross_validation()


if __name__ == "__main__":
    main()
