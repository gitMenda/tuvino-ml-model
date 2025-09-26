"""
Comprehensive Model Evaluation for Hybrid Wine Recommender

This script evaluates the model performance by:
1. Testing on users with 50+ ratings
2. Comparing predictions to actual ratings
3. Analyzing prediction accuracy and errors
4. Creating visualizations of the results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from hybrid_recommender import HybridWineRecommender
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class ModelEvaluator:
    """
    Comprehensive evaluation of the hybrid recommender system.
    """
    
    def __init__(self, recommender):
        self.recommender = recommender
        self.evaluation_results = {}
        
    def find_active_users(self, min_ratings=50):
        """
        Find users with at least min_ratings ratings.
        """
        user_rating_counts = self.recommender.ratings.groupby('UserID').size()
        active_users = user_rating_counts[user_rating_counts >= min_ratings].index.tolist()
        return active_users[:10]  # Return top 10 most active users
    
    def evaluate_user_predictions(self, user_id, test_size=0.3):
        """
        Evaluate predictions for a specific user by comparing to actual ratings.
        """
        # Get user's ratings
        user_ratings = self.recommender.ratings[self.recommender.ratings['UserID'] == user_id].copy()
        
        if len(user_ratings) < 10:
            return None
            
        # Split into train/test
        test_ratings = user_ratings.sample(n=int(len(user_ratings) * test_size), random_state=42)
        train_ratings = user_ratings.drop(test_ratings.index)
        
        # Temporarily remove test ratings from the model's training data
        original_ratings = self.recommender.ratings.copy()
        self.recommender.ratings = self.recommender.ratings[~self.recommender.ratings.index.isin(test_ratings.index)]
        
        # Retrain models with reduced data
        try:
            # Retrain collaborative model
            from surprise import Dataset, Reader
            reader = Reader(rating_scale=(1, 5))
            data = Dataset.load_from_df(
                self.recommender.ratings[['UserID', 'WineID', 'Rating']], 
                reader
            )
            trainset = data.build_full_trainset()
            self.recommender.collaborative_model = self.recommender.collaborative_model.__class__(
                n_factors=50, random_state=42
            )
            self.recommender.collaborative_model.fit(trainset)
            
            # Get predictions for test wines
            predictions = []
            actual_ratings = []
            
            for _, row in test_ratings.iterrows():
                wine_id = row['WineID']
                actual_rating = row['Rating']
                
                try:
                    # Collaborative filtering prediction
                    collab_pred = self.recommender.collaborative_model.predict(user_id, wine_id)
                    collab_score = max(1.0, min(5.0, collab_pred.est))
                    
                    # Content-based prediction
                    if wine_id in self.recommender.wine_id_to_idx:
                        wine_idx = self.recommender.wine_id_to_idx[wine_id]
                        wine_features = self.recommender.wine_features[wine_idx].reshape(1, -1)
                        content_score = self.recommender.content_model.predict(wine_features)[0]
                        content_score = max(1.0, min(5.0, content_score))
                    else:
                        content_score = 3.0  # Default neutral rating
                    
                    # Hybrid prediction
                    hybrid_score = 0.6 * collab_score + 0.4 * content_score
                    hybrid_score = max(1.0, min(5.0, hybrid_score))
                    
                    predictions.append({
                        'wine_id': wine_id,
                        'actual_rating': actual_rating,
                        'collab_prediction': collab_score,
                        'content_prediction': content_score,
                        'hybrid_prediction': hybrid_score
                    })
                    actual_ratings.append(actual_rating)
                    
                except Exception as e:
                    continue
            
            # Restore original ratings
            self.recommender.ratings = original_ratings
            
            return predictions
            
        except Exception as e:
            # Restore original ratings
            self.recommender.ratings = original_ratings
            return None
    
    def evaluate_all_active_users(self, min_ratings=50):
        """
        Evaluate predictions for all active users.
        """
        print("=== COMPREHENSIVE MODEL EVALUATION ===\n")
        
        # Find active users
        active_users = self.find_active_users(min_ratings)
        print(f"Found {len(active_users)} users with {min_ratings}+ ratings")
        
        all_predictions = []
        user_results = {}
        
        for i, user_id in enumerate(active_users, 1):
            print(f"Evaluating user {i}/{len(active_users)} (User ID: {user_id})...")
            
            predictions = self.evaluate_user_predictions(user_id)
            
            if predictions:
                all_predictions.extend(predictions)
                
                # Calculate metrics for this user
                actual = [p['actual_rating'] for p in predictions]
                collab_pred = [p['collab_prediction'] for p in predictions]
                content_pred = [p['content_prediction'] for p in predictions]
                hybrid_pred = [p['hybrid_prediction'] for p in predictions]
                
                user_results[user_id] = {
                    'n_predictions': len(predictions),
                    'collab_rmse': np.sqrt(mean_squared_error(actual, collab_pred)),
                    'collab_mae': mean_absolute_error(actual, collab_pred),
                    'collab_r2': r2_score(actual, collab_pred),
                    'content_rmse': np.sqrt(mean_squared_error(actual, content_pred)),
                    'content_mae': mean_absolute_error(actual, content_pred),
                    'content_r2': r2_score(actual, content_pred),
                    'hybrid_rmse': np.sqrt(mean_squared_error(actual, hybrid_pred)),
                    'hybrid_mae': mean_absolute_error(actual, hybrid_pred),
                    'hybrid_r2': r2_score(actual, hybrid_pred)
                }
        
        self.evaluation_results = {
            'all_predictions': all_predictions,
            'user_results': user_results
        }
        
        return all_predictions, user_results
    
    def analyze_results(self):
        """
        Analyze the evaluation results and provide insights.
        """
        if not self.evaluation_results:
            print("No evaluation results available. Run evaluate_all_active_users first.")
            return
        
        all_predictions = self.evaluation_results['all_predictions']
        user_results = self.evaluation_results['user_results']
        
        print("\n=== EVALUATION RESULTS ANALYSIS ===\n")
        
        # Overall statistics
        print(f"Total predictions evaluated: {len(all_predictions)}")
        print(f"Number of users evaluated: {len(user_results)}")
        
        # Extract all predictions
        actual = [p['actual_rating'] for p in all_predictions]
        collab_pred = [p['collab_prediction'] for p in all_predictions]
        content_pred = [p['content_prediction'] for p in all_predictions]
        hybrid_pred = [p['hybrid_prediction'] for p in all_predictions]
        
        # Calculate overall metrics
        print("\n--- OVERALL PERFORMANCE METRICS ---")
        print(f"Collaborative Filtering:")
        print(f"  RMSE: {np.sqrt(mean_squared_error(actual, collab_pred)):.4f}")
        print(f"  MAE:  {mean_absolute_error(actual, collab_pred):.4f}")
        print(f"  R²:   {r2_score(actual, collab_pred):.4f}")
        
        print(f"\nContent-Based Filtering:")
        print(f"  RMSE: {np.sqrt(mean_squared_error(actual, content_pred)):.4f}")
        print(f"  MAE:  {mean_absolute_error(actual, content_pred):.4f}")
        print(f"  R²:   {r2_score(actual, content_pred):.4f}")
        
        print(f"\nHybrid (60% Collab + 40% Content):")
        print(f"  RMSE: {np.sqrt(mean_squared_error(actual, hybrid_pred)):.4f}")
        print(f"  MAE:  {mean_absolute_error(actual, hybrid_pred):.4f}")
        print(f"  R²:   {r2_score(actual, hybrid_pred):.4f}")
        
        # Per-user analysis
        print(f"\n--- PER-USER ANALYSIS ---")
        print(f"{'User ID':<10} {'Predictions':<12} {'Collab RMSE':<12} {'Content RMSE':<12} {'Hybrid RMSE':<12}")
        print("-" * 70)
        
        for user_id, results in user_results.items():
            print(f"{user_id:<10} {results['n_predictions']:<12} "
                  f"{results['collab_rmse']:<12.4f} {results['content_rmse']:<12.4f} "
                  f"{results['hybrid_rmse']:<12.4f}")
        
        # Best performing method per user
        print(f"\n--- BEST METHOD PER USER ---")
        method_wins = {'collab': 0, 'content': 0, 'hybrid': 0}
        
        for user_id, results in user_results.items():
            best_method = min(['collab', 'content', 'hybrid'], 
                            key=lambda x: results[f'{x}_rmse'])
            method_wins[best_method] += 1
            print(f"User {user_id}: {best_method.capitalize()} (RMSE: {results[f'{best_method}_rmse']:.4f})")
        
        print(f"\nMethod Performance Summary:")
        for method, wins in method_wins.items():
            print(f"  {method.capitalize()}: {wins}/{len(user_results)} users ({wins/len(user_results)*100:.1f}%)")
        
        return all_predictions, user_results
    
    def create_visualizations(self):
        """
        Create comprehensive visualizations of the evaluation results.
        """
        if not self.evaluation_results:
            print("No evaluation results available. Run evaluate_all_active_users first.")
            return
        
        all_predictions = self.evaluation_results['all_predictions']
        user_results = self.evaluation_results['user_results']
        
        # Extract data for plotting
        actual = [p['actual_rating'] for p in all_predictions]
        collab_pred = [p['collab_prediction'] for p in all_predictions]
        content_pred = [p['content_prediction'] for p in all_predictions]
        hybrid_pred = [p['hybrid_prediction'] for p in all_predictions]
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Hybrid Wine Recommender System - Evaluation Results', fontsize=16, fontweight='bold')
        
        # 1. Prediction vs Actual scatter plots
        methods = [
            ('Collaborative Filtering', collab_pred, axes[0, 0]),
            ('Content-Based Filtering', content_pred, axes[0, 1]),
            ('Hybrid (60% Collab + 40% Content)', hybrid_pred, axes[0, 2])
        ]
        
        for method_name, predictions, ax in methods:
            ax.scatter(actual, predictions, alpha=0.6, s=30)
            ax.plot([1, 5], [1, 5], 'r--', alpha=0.8, linewidth=2)
            ax.set_xlabel('Actual Rating')
            ax.set_ylabel('Predicted Rating')
            ax.set_title(f'{method_name}\nR² = {r2_score(actual, predictions):.3f}')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0.5, 5.5)
            ax.set_ylim(0.5, 5.5)
        
        # 2. Error distribution histograms
        collab_errors = np.array(actual) - np.array(collab_pred)
        content_errors = np.array(actual) - np.array(content_pred)
        hybrid_errors = np.array(actual) - np.array(hybrid_pred)
        
        axes[1, 0].hist(collab_errors, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[1, 0].set_title('Collaborative Filtering Error Distribution')
        axes[1, 0].set_xlabel('Prediction Error (Actual - Predicted)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].axvline(0, color='red', linestyle='--', alpha=0.8)
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].hist(content_errors, bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
        axes[1, 1].set_title('Content-Based Filtering Error Distribution')
        axes[1, 1].set_xlabel('Prediction Error (Actual - Predicted)')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].axvline(0, color='red', linestyle='--', alpha=0.8)
        axes[1, 1].grid(True, alpha=0.3)
        
        axes[1, 2].hist(hybrid_errors, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[1, 2].set_title('Hybrid Filtering Error Distribution')
        axes[1, 2].set_xlabel('Prediction Error (Actual - Predicted)')
        axes[1, 2].set_ylabel('Frequency')
        axes[1, 2].axvline(0, color='red', linestyle='--', alpha=0.8)
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('/home/menda/Documents/FIUBA/Trabajo Profesional/model_evaluation_results.png', 
                   dpi=300, bbox_inches='tight')
        print("Visualization saved as 'model_evaluation_results.png'")
        plt.show()
        
        # Create additional detailed analysis plot
        self._create_detailed_analysis_plot()
    
    def _create_detailed_analysis_plot(self):
        """
        Create additional detailed analysis plots.
        """
        user_results = self.evaluation_results['user_results']
        
        # Prepare data for plotting
        user_ids = list(user_results.keys())
        collab_rmse = [user_results[uid]['collab_rmse'] for uid in user_ids]
        content_rmse = [user_results[uid]['content_rmse'] for uid in user_ids]
        hybrid_rmse = [user_results[uid]['hybrid_rmse'] for uid in user_ids]
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # RMSE comparison by user
        x = np.arange(len(user_ids))
        width = 0.25
        
        ax1.bar(x - width, collab_rmse, width, label='Collaborative', alpha=0.8)
        ax1.bar(x, content_rmse, width, label='Content-Based', alpha=0.8)
        ax1.bar(x + width, hybrid_rmse, width, label='Hybrid', alpha=0.8)
        
        ax1.set_xlabel('User ID')
        ax1.set_ylabel('RMSE')
        ax1.set_title('RMSE Comparison by User')
        ax1.set_xticks(x)
        ax1.set_xticklabels([str(uid) for uid in user_ids], rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Box plot of RMSE distributions
        rmse_data = [collab_rmse, content_rmse, hybrid_rmse]
        ax2.boxplot(rmse_data, labels=['Collaborative', 'Content-Based', 'Hybrid'])
        ax2.set_ylabel('RMSE')
        ax2.set_title('RMSE Distribution Comparison')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('/home/menda/Documents/FIUBA/Trabajo Profesional/detailed_analysis.png', 
                   dpi=300, bbox_inches='tight')
        print("Detailed analysis saved as 'detailed_analysis.png'")
        plt.show()
    
    def show_sample_predictions(self, n_samples=10):
        """
        Show sample predictions with actual ratings for analysis.
        """
        if not self.evaluation_results:
            print("No evaluation results available.")
            return
        
        all_predictions = self.evaluation_results['all_predictions']
        
        print(f"\n=== SAMPLE PREDICTIONS vs ACTUAL RATINGS ===\n")
        print(f"{'Wine ID':<8} {'Actual':<6} {'Collab':<6} {'Content':<8} {'Hybrid':<6} {'Wine Name':<40}")
        print("-" * 80)
        
        # Show random sample
        sample_predictions = np.random.choice(all_predictions, min(n_samples, len(all_predictions)), replace=False)
        
        for pred in sample_predictions:
            wine_info = self.recommender.get_wine_info(pred['wine_id'])
            print(f"{pred['wine_id']:<8} {pred['actual_rating']:<6.1f} "
                  f"{pred['collab_prediction']:<6.2f} {pred['content_prediction']:<8.2f} "
                  f"{pred['hybrid_prediction']:<6.2f} {wine_info['WineName'][:39]:<40}")


def main():
    """
    Main evaluation function.
    """
    print("=== COMPREHENSIVE MODEL EVALUATION ===\n")
    
    # Initialize recommender with larger sample for better evaluation
    print("Initializing recommender system...")
    recommender = HybridWineRecommender(
        ratings_path='/home/menda/Documents/FIUBA/Trabajo Profesional/data/XWines_Full_21M_ratings.csv',
        wines_path='/home/menda/Documents/FIUBA/Trabajo Profesional/data/XWines_Full_100K_wines.csv',
        sample_size=100000  # Use 100K ratings for better evaluation
    )
    
    # Train models
    print("Training models...")
    collab_rmse, collab_mae = recommender.train_collaborative_model()
    content_rmse, content_mae = recommender.train_content_model()
    
    # Initialize evaluator
    evaluator = ModelEvaluator(recommender)
    
    # Run comprehensive evaluation
    all_predictions, user_results = evaluator.evaluate_all_active_users(min_ratings=50)
    
    # Analyze results
    evaluator.analyze_results()
    
    # Show sample predictions
    evaluator.show_sample_predictions(15)
    
    # Create visualizations
    evaluator.create_visualizations()
    
    print("\n=== EVALUATION COMPLETE ===")
    print("✓ Model tested on users with 50+ ratings")
    print("✓ Predictions compared to actual ratings")
    print("✓ Comprehensive analysis and visualizations created")
    print("✓ Results saved as PNG files")


if __name__ == "__main__":
    main()
