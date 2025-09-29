#!/usr/bin/env python3
"""
Baseline Content-Based Recommender using Cosine Similarity
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
from datetime import datetime
import os
import pickle

warnings.filterwarnings('ignore')

class BaselineRecommender:
    """
    Baseline content-based recommender using cosine similarity.
    """
    
    def __init__(self, data_path="data", model_save_path="models"):
        self.data_path = data_path
        self.model_save_path = model_save_path
        self.wine_features_df = None
        self.feature_columns = None
        os.makedirs(self.model_save_path, exist_ok=True)
    
    def load_data(self):
        """
        Load the XWines_Slim dataset.
        
        Returns:
            tuple: (ratings_df, wines_df)
        """
        print("Loading XWines_Slim dataset...")
        
        # Load ratings data
        ratings_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_150K_ratings.csv"))
        
        # Load wines data
        wines_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_1K_wines.csv"))
        
        print(f"Loaded {len(ratings_df)} ratings and {len(wines_df)} wines")
        print(f"Rating range: {ratings_df['Rating'].min()} - {ratings_df['Rating'].max()}")
        print(f"Unique users: {ratings_df['UserID'].nunique()}")
        print(f"Unique wines: {ratings_df['WineID'].nunique()}")
        
        return ratings_df, wines_df
    
    def prepare_wine_features(self, wines_df):
        """
        Prepare wine features for content-based filtering.
        
        Args:
            wines_df: DataFrame with wine information
            
        Returns:
            DataFrame: Processed wine features
        """
        print("Preparing wine features for content-based filtering...")
        
        # Select relevant wine features for content-based filtering
        wine_features = wines_df[['WineID', 'Type', 'Grapes', 'ABV', 'Body', 'Acidity', 'Country']].copy()
        
        # Handle missing values
        wine_features = wine_features.fillna('Unknown')
        
        # Convert categorical features to string for proper handling
        categorical_features = ['Type', 'Grapes', 'Body', 'Acidity', 'Country']
        for feature in categorical_features:
            wine_features[feature] = wine_features[feature].astype(str)
        
        # 1. WINE TYPE FEATURES (All 6 types - keep original)
        print("Creating wine type features...")
        wine_features['WineType'] = wine_features['Type']  # Keep original: Red, White, Sparkling, Rosé, Dessert, Dessert/Port
        
        # 2. GRAPE FEATURES (Keep original grape names)
        print("Creating grape features...")
        import ast
        
        # Primary grape (first grape in the blend - keep original name)
        wine_features['PrimaryGrape'] = wine_features['Grapes'].apply(
            lambda x: self._extract_primary_grape_original(x)
        )
        
        # 3. ABV FEATURES (Keep original numerical values)
        print("Creating ABV features...")
        wine_features['ABV'] = wine_features['ABV'].astype(float)  # Keep original numerical values
        
        # 4. BODY FEATURES (Convert to ordinal numerical)
        print("Creating body features...")
        wine_features['WineBody'] = wine_features['Body'].apply(
            lambda x: self._get_body_ordinal(x)
        )
        
        # 5. ACIDITY FEATURES (Convert to ordinal numerical)
        print("Creating acidity features...")
        wine_features['WineAcidity'] = wine_features['Acidity'].apply(
            lambda x: self._get_acidity_ordinal(x)
        )
        
        # 6. COUNTRY FEATURES (All 31 countries - keep original)
        print("Creating country features...")
        wine_features['WineCountry'] = wine_features['Country']  # Keep original: France, Italy, United States, etc.
        
        # 7. ADDITIONAL ENGINEERED FEATURES (Keep minimal, useful ones)
        print("Creating additional engineered features...")
        
        # Wine complexity (based on grape variety count)
        wine_features['GrapeComplexity'] = wine_features['Grapes'].apply(
            lambda x: self._get_grape_complexity(x)
        )
        
        print(f"Wine features prepared: {len(wine_features)} wines")
        print(f"Total features: {len(wine_features.columns)}")
        print(f"Features: {list(wine_features.columns)}")
        
        return wine_features
    
    def _extract_primary_grape_original(self, grapes_str):
        """Extract the primary grape variety from the grapes list (keep original name)."""
        try:
            grapes_list = ast.literal_eval(grapes_str)
            # Return the first grape (most important in the blend)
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
        return body_mapping.get(str(body_str), 3)  # Default to medium-bodied if unknown
    
    def _get_acidity_ordinal(self, acidity_str):
        """Convert wine acidity to ordinal numerical values."""
        acidity_mapping = {
            'Low': 1,
            'Medium': 2,
            'High': 3
        }
        return acidity_mapping.get(str(acidity_str), 2)  # Default to medium acidity if unknown
    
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
    
    def prepare_features_for_similarity(self, wine_features_df):
        """
        Prepare features for cosine similarity calculation.
        
        Args:
            wine_features_df: DataFrame with wine features
            
        Returns:
            DataFrame: Features ready for similarity calculation
        """
        print("Preparing features for similarity calculation...")
        
        # Define feature columns for similarity (exclude WineID and original columns)
        feature_columns = [
            'WineType', 'PrimaryGrape', 'WineCountry', 'GrapeComplexity',
            'ABV', 'WineBody', 'WineAcidity'
        ]
        
        # Create a copy with only the features we need
        features_for_similarity = wine_features_df[['WineID'] + feature_columns].copy()
        
        # One-hot encode categorical features
        categorical_features = ['WineType', 'PrimaryGrape', 'WineCountry', 'GrapeComplexity']
        for feature in categorical_features:
            dummies = pd.get_dummies(features_for_similarity[feature], prefix=feature)
            features_for_similarity = pd.concat([features_for_similarity, dummies], axis=1)
            features_for_similarity = features_for_similarity.drop(feature, axis=1)
        
        # Store feature columns for later use
        self.feature_columns = [col for col in features_for_similarity.columns if col != 'WineID']
        
        print(f"Features prepared for similarity: {len(self.feature_columns)} features")
        print(f"Feature columns: {self.feature_columns[:10]}...")  # Show first 10
        
        return features_for_similarity
    
    def create_user_profile(self, user_ratings, wine_features_df):
        """
        Create a user profile based on their rated wines.
        
        Args:
            user_ratings: DataFrame with user's ratings
            wine_features_df: DataFrame with wine features
            
        Returns:
            pd.Series: User profile vector
        """
        # Merge user ratings with wine features
        user_wine_features = user_ratings.merge(wine_features_df, on='WineID', how='left')
        
        # Calculate weighted average of features based on ratings
        # Higher ratings get more weight in the profile
        user_profile = {}
        
        for feature in self.feature_columns:
            if feature in user_wine_features.columns:
                # Calculate weighted average (rating as weight)
                weighted_sum = (user_wine_features[feature] * user_wine_features['Rating']).sum()
                total_weight = user_wine_features['Rating'].sum()
                user_profile[feature] = weighted_sum / total_weight if total_weight > 0 else 0
        
        return pd.Series(user_profile)
    
    def recommend_wines(self, user_profile, wine_features_df, num_recommendations=10):
        """
        Recommends wines to a user based on their profile using cosine similarity.

        Args:
            user_profile (pd.Series): A pandas Series representing the user's preference vector,
                                     aligned with the wine feature columns.
            wine_features_df (pd.DataFrame): The DataFrame containing the prepared and encoded
                                             wine features, including WineID and the features used for similarity calculation.
            num_recommendations (int): The number of top wines to recommend.

        Returns:
            pd.DataFrame: A DataFrame containing the recommended wines (WineID) and their similarity scores.
        """
        # Separate features for similarity calculation from WineID
        feature_columns_for_similarity = user_profile.index
        wine_features_for_similarity = wine_features_df[feature_columns_for_similarity]

        # Calculate cosine similarity between the user profile and each wine embedding
        # Reshape user_profile as it's a single sample
        user_profile_reshaped = user_profile.values.reshape(1, -1)

        similarity_scores = cosine_similarity(user_profile_reshaped, wine_features_for_similarity)

        # Get the similarity scores for the user (the first and only row)
        user_similarity_scores = similarity_scores[0]

        # Create a Series of similarity scores with WineID as index for easy sorting and retrieval
        wine_similarity_series = pd.Series(user_similarity_scores, index=wine_features_df['WineID'])

        # Sort wines by similarity score in descending order
        sorted_wines = wine_similarity_series.sort_values(ascending=False)

        # Get the top N wine IDs
        top_n_wine_ids = sorted_wines.head(num_recommendations).index.tolist()

        # Create result DataFrame
        result_df = pd.DataFrame({
            'WineID': top_n_wine_ids,
            'Similarity_Score': [sorted_wines[wine_id] for wine_id in top_n_wine_ids]
        })

        return result_df
    
    def predict_rating(self, user_id, wine_id, user_profile, wine_features_df):
        """
        Predict rating for a specific user-wine pair.
        
        Args:
            user_id: User ID
            wine_id: Wine ID
            user_profile: User profile vector
            wine_features_df: Wine features DataFrame
            
        Returns:
            float: Predicted rating
        """
        # Get wine features
        wine_features = wine_features_df[wine_features_df['WineID'] == wine_id]
        if wine_features.empty:
            return 3.0  # Default rating if wine not found
        
        # Get wine feature vector
        wine_vector = wine_features[self.feature_columns].iloc[0]
        
        # Calculate cosine similarity
        user_vector = user_profile.values.reshape(1, -1)
        wine_vector_reshaped = wine_vector.values.reshape(1, -1)
        
        similarity = cosine_similarity(user_vector, wine_vector_reshaped)[0][0]
        
        # Convert similarity to rating (scale from [-1, 1] to [1, 5])
        predicted_rating = 3.0 + 2.0 * similarity  # Center at 3, scale by 2
        predicted_rating = max(1.0, min(5.0, predicted_rating))  # Clamp to [1, 5]
        
        return predicted_rating
    
    def train_model(self, ratings_df, wine_features_df, fold=0, test_size=0.2):
        """
        Train the baseline model (prepare features).
        
        Args:
            ratings_df: Ratings DataFrame
            wine_features_df: Wine features DataFrame
            fold: Fold number
            test_size: Test set size
            
        Returns:
            tuple: (model, train_data, test_data)
        """
        print(f"Training Baseline model (Fold {fold + 1})...")
        
        # Split data
        fold_seed = 42 + fold
        train_df, test_df = train_test_split(
            ratings_df,
            test_size=test_size,
            random_state=fold_seed,
            stratify=None
        )
        
        print(f"Fold {fold + 1} - Training samples: {len(train_df)}, Test samples: {len(test_df)}")
        
        # Prepare features for similarity
        self.wine_features_df = self.prepare_features_for_similarity(wine_features_df)
        
        return self, train_df, test_df
    
    def evaluate_model(self, model, test_df):
        """
        Evaluate the baseline model.
        
        Args:
            model: Trained model
            test_df: Test DataFrame
            
        Returns:
            dict: Evaluation metrics
        """
        print("Evaluating model...")
        
        predictions = []
        actual_ratings = []
        
        # Group by user to create user profiles
        for user_id, user_ratings in test_df.groupby('UserID'):
            if len(user_ratings) < 2:  # Skip users with too few ratings
                continue
                
            # Create user profile from training data
            user_profile = self.create_user_profile(user_ratings, self.wine_features_df)
            
            # Predict ratings for this user's test wines
            for _, row in user_ratings.iterrows():
                wine_id = row['WineID']
                actual_rating = row['Rating']
                
                predicted_rating = self.predict_rating(
                    user_id, wine_id, user_profile, self.wine_features_df
                )
                
                predictions.append(predicted_rating)
                actual_ratings.append(actual_rating)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(actual_ratings, predictions))
        mae = mean_absolute_error(actual_ratings, predictions)
        
        print(f"Evaluation completed - RMSE: {rmse:.4f}, MAE: {mae:.4f}")
        
        return {
            'rmse': rmse,
            'mae': mae,
            'predictions': predictions,
            'actual_ratings': actual_ratings
        }
    
    def cross_validate(self, n_folds=5):
        """
        Perform cross-validation.
        
        Args:
            n_folds: Number of folds
            
        Returns:
            dict: Cross-validation results
        """
        print("Starting cross-validation...")
        
        # Load data
        ratings_df, wines_df = self.load_data()
        
        # Prepare wine features
        wine_features = self.prepare_wine_features(wines_df)
        
        cv_results = {
            'fold_results': [],
            'rmse_scores': [],
            'mae_scores': []
        }
        
        for fold in range(n_folds):
            print(f"\n{'='*50}")
            print(f"FOLD {fold + 1}/{n_folds}")
            print(f"{'='*50}")
            
            # Train model
            model, train_df, test_df = self.train_model(ratings_df, wine_features, fold)
            
            # Evaluate model
            metrics = self.evaluate_model(model, test_df)
            
            # Store results
            fold_result = {
                'fold': fold + 1,
                'rmse': metrics['rmse'],
                'mae': metrics['mae']
            }
            cv_results['fold_results'].append(fold_result)
            cv_results['rmse_scores'].append(metrics['rmse'])
            cv_results['mae_scores'].append(metrics['mae'])
            
            print(f"Fold {fold + 1} Results:")
            print(f"  RMSE: {metrics['rmse']:.4f}")
            print(f"  MAE: {metrics['mae']:.4f}")
            
            # Save model
            model_path = os.path.join(self.model_save_path, f"baseline_fold_{fold + 1}.pkl")
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            print(f"Model saved as baseline_fold_{fold + 1}")
        
        # Calculate summary statistics
        cv_results['mean_rmse'] = np.mean(cv_results['rmse_scores'])
        cv_results['std_rmse'] = np.std(cv_results['rmse_scores'])
        cv_results['mean_mae'] = np.mean(cv_results['mae_scores'])
        cv_results['std_mae'] = np.std(cv_results['mae_scores'])
        
        print(f"\n{'='*50}")
        print("CROSS-VALIDATION SUMMARY")
        print(f"{'='*50}")
        print(f"Mean RMSE: {cv_results['mean_rmse']:.4f} ± {cv_results['std_rmse']:.4f}")
        print(f"Mean MAE: {cv_results['mean_mae']:.4f} ± {cv_results['std_mae']:.4f}")
        
        return cv_results
    
    def save_results(self, cv_results, filename=None):
        """
        Save cross-validation results to file.
        
        Args:
            cv_results: Cross-validation results
            filename: Output filename
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"baseline_cv_results_{timestamp}.txt"
        
        os.makedirs("results", exist_ok=True)
        filepath = os.path.join("results", filename)
        
        with open(filepath, 'w') as f:
            f.write("Baseline Content-Based Recommender - Cross-Validation Results\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("Model: Cosine Similarity Baseline\n")
            f.write("Dataset: XWines_Slim\n")
            f.write(f"Cross-validation: {len(cv_results['fold_results'])} folds\n\n")
            
            f.write("Fold Results:\n")
            f.write("-" * 30 + "\n")
            for result in cv_results['fold_results']:
                f.write(f"Fold {result['fold']}: RMSE={result['rmse']:.4f}, MAE={result['mae']:.4f}\n")
            
            f.write(f"\nSummary Statistics:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Mean RMSE: {cv_results['mean_rmse']:.4f} ± {cv_results['std_rmse']:.4f}\n")
            f.write(f"Mean MAE: {cv_results['mean_mae']:.4f} ± {cv_results['std_mae']:.4f}\n")
        
        print(f"Results saved to {filepath}")
    
    def run_full_pipeline(self, n_folds=5):
        """
        Run the complete pipeline.
        
        Args:
            n_folds: Number of folds for cross-validation
            
        Returns:
            dict: Cross-validation results
        """
        print("Baseline Content-Based Recommender System")
        print("=" * 40)
        print("Using cosine similarity for content-based filtering")
        print("Dataset: XWines_Slim")
        print(f"Cross-validation: {n_folds} folds\n")
        
        # Run cross-validation
        results = self.cross_validate(n_folds)
        
        # Save results
        self.save_results(results)
        
        print("\nBaseline training completed successfully!")
        return results

def main():
    """Main function to run the baseline recommender."""
    recommender = BaselineRecommender()
    results = recommender.run_full_pipeline(n_folds=5)
    return results

if __name__ == "__main__":
    main()
