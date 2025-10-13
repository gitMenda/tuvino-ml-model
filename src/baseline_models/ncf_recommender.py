#!/usr/bin/env python3
"""
Neural Collaborative Filtering (NCF) Recommender System
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
from datetime import datetime
import os
import pickle

warnings.filterwarnings('ignore')

class NCFRecommender:
    """
    Neural Collaborative Filtering recommender using only user-item interactions.
    """
    
    def __init__(self, data_path="data", model_save_path="models"):
        self.data_path = data_path
        self.model_save_path = model_save_path
        self.model = None
        self.user_mapping = None
        self.item_mapping = None
        self.id_to_user = None
        self.id_to_item = None
        self.n_users = 0
        self.n_items = 0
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
        
        # Load wines data (for reference, but won't use features)
        wines_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_1K_wines.csv"))
        
        print(f"Loaded {len(ratings_df)} ratings and {len(wines_df)} wines")
        print(f"Rating range: {ratings_df['Rating'].min()} - {ratings_df['Rating'].max()}")
        print(f"Unique users: {ratings_df['UserID'].nunique()}")
        print(f"Unique wines: {ratings_df['WineID'].nunique()}")
        
        return ratings_df, wines_df
    
    def prepare_data_for_ncf(self, ratings_df):
        """
        Prepare data for Neural Collaborative Filtering.
        
        Args:
            ratings_df: DataFrame with ratings
            
        Returns:
            tuple: (user_ids, item_ids, ratings, user_mapping, item_mapping)
        """
        print("Preparing data for Neural Collaborative Filtering...")
        
        # Create user and item mappings
        unique_users = sorted(ratings_df['UserID'].unique())
        unique_items = sorted(ratings_df['WineID'].unique())
        
        self.user_mapping = {user_id: idx for idx, user_id in enumerate(unique_users)}
        self.item_mapping = {item_id: idx for idx, item_id in enumerate(unique_items)}
        
        self.id_to_user = {idx: user_id for user_id, idx in self.user_mapping.items()}
        self.id_to_item = {idx: item_id for item_id, idx in self.item_mapping.items()}
        
        self.n_users = len(unique_users)
        self.n_items = len(unique_items)
        
        # Map user and item IDs to indices
        user_ids = ratings_df['UserID'].map(self.user_mapping).values
        item_ids = ratings_df['WineID'].map(self.item_mapping).values
        ratings = ratings_df['Rating'].values
        
        print(f"Prepared data: {len(user_ids)} interactions")
        print(f"Users: {self.n_users}, Items: {self.n_items}")
        
        return user_ids, item_ids, ratings
    
    def create_ncf_model(self, embedding_size=64, hidden_units=[128, 64, 32], dropout_rate=0.2):
        """
        Create Neural Collaborative Filtering model.
        
        Args:
            embedding_size: Size of embedding vectors
            hidden_units: List of hidden layer sizes
            dropout_rate: Dropout rate for regularization
            
        Returns:
            keras.Model: NCF model
        """
        # Input layers
        user_input = layers.Input(shape=(), name='user_id', dtype=tf.int32)
        item_input = layers.Input(shape=(), name='item_id', dtype=tf.int32)
        
        # Embedding layers
        user_embedding = layers.Embedding(
            input_dim=self.n_users,
            output_dim=embedding_size,
            name='user_embedding'
        )(user_input)
        
        item_embedding = layers.Embedding(
            input_dim=self.n_items,
            output_dim=embedding_size,
            name='item_embedding'
        )(item_input)
        
        # Flatten embeddings
        user_vector = layers.Flatten()(user_embedding)
        item_vector = layers.Flatten()(item_embedding)
        
        # Concatenate user and item vectors
        concat_vector = layers.Concatenate()([user_vector, item_vector])
        
        # Deep neural network
        x = concat_vector
        for units in hidden_units:
            x = layers.Dense(units, activation='relu')(x)
            x = layers.Dropout(dropout_rate)(x)
            x = layers.BatchNormalization()(x)
        
        # Output layer
        output = layers.Dense(1, activation='linear', name='rating')(x)
        
        # Create model
        model = keras.Model(inputs=[user_input, item_input], outputs=output)
        
        return model
    
    def train_model(self, user_ids, item_ids, ratings, fold=0, test_size=0.2, epochs=20, batch_size=256):
        """
        Train the NCF model.
        
        Args:
            user_ids: Array of user indices
            item_ids: Array of item indices
            ratings: Array of ratings
            fold: Fold number
            test_size: Test set size
            epochs: Number of training epochs
            batch_size: Batch size
            
        Returns:
            tuple: (model, train_data, test_data)
        """
        print(f"Training NCF model (Fold {fold + 1})...")
        
        # Split data
        fold_seed = 42 + fold
        train_user_ids, test_user_ids, train_item_ids, test_item_ids, train_ratings, test_ratings = train_test_split(
            user_ids, item_ids, ratings,
            test_size=test_size,
            random_state=fold_seed
        )
        
        print(f"Fold {fold + 1} - Training samples: {len(train_user_ids)}, Test samples: {len(test_user_ids)}")
        
        # Clear any existing TensorFlow session
        tf.keras.backend.clear_session()
        
        # Create model
        model = self.create_ncf_model()
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        # Print model summary
        print(f"Model created with {model.count_params():,} parameters")
        
        # Prepare training data
        train_data = {
            'user_id': train_user_ids,
            'item_id': train_item_ids
        }
        
        test_data = {
            'user_id': test_user_ids,
            'item_id': test_item_ids
        }
        
        # Train model
        print(f"Training start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        history = model.fit(
            train_data,
            train_ratings,
            validation_data=(test_data, test_ratings),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=5,
                    restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=3,
                    min_lr=1e-6
                )
            ]
        )
        
        print(f"Training completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        return model, train_data, test_data
    
    def evaluate_model(self, model, test_data, test_ratings):
        """
        Evaluate the NCF model.
        
        Args:
            model: Trained model
            test_data: Test data dictionary
            test_ratings: True ratings
            
        Returns:
            dict: Evaluation metrics
        """
        print("Evaluating model...")
        
        # Make predictions
        predictions = model.predict(test_data, verbose=0).flatten()
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(test_ratings, predictions))
        mae = mean_absolute_error(test_ratings, predictions)
        
        print(f"Evaluation completed - RMSE: {rmse:.4f}, MAE: {mae:.4f}")
        
        return {
            'rmse': rmse,
            'mae': mae,
            'predictions': predictions,
            'actual_ratings': test_ratings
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
        
        # Prepare data for NCF
        user_ids, item_ids, ratings = self.prepare_data_for_ncf(ratings_df)
        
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
            model, train_data, test_data = self.train_model(user_ids, item_ids, ratings, fold)
            
            # Get test ratings for this fold
            fold_seed = 42 + fold
            _, _, _, _, _, test_ratings = train_test_split(
                user_ids, item_ids, ratings,
                test_size=0.2,
                random_state=fold_seed
            )
            
            # Evaluate model
            metrics = self.evaluate_model(model, test_data, test_ratings)
            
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
            model_path = os.path.join(self.model_save_path, f"ncf_fold_{fold + 1}.h5")
            model.save(model_path)
            print(f"Model saved as ncf_fold_{fold + 1}")
        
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
            filename = f"ncf_cv_results_{timestamp}.txt"
        
        os.makedirs("results", exist_ok=True)
        filepath = os.path.join("results", filename)
        
        with open(filepath, 'w') as f:
            f.write("Neural Collaborative Filtering (NCF) - Cross-Validation Results\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("Model: Neural Collaborative Filtering\n")
            f.write("Dataset: XWines_Slim\n")
            f.write(f"Cross-validation: {len(cv_results['fold_results'])} folds\n")
            f.write("Features: User-Item interactions only (no content features)\n\n")
            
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
        print("Neural Collaborative Filtering (NCF) Recommender System")
        print("=" * 55)
        print("Using only user-item interactions (no content features)")
        print("Dataset: XWines_Slim")
        print(f"Cross-validation: {n_folds} folds\n")
        
        # Run cross-validation
        results = self.cross_validate(n_folds)
        
        # Save results
        self.save_results(results)
        
        print("\nNCF training completed successfully!")
        return results

def main():
    """Main function to run the NCF recommender."""
    recommender = NCFRecommender()
    results = recommender.run_full_pipeline(n_folds=5)
    return results

if __name__ == "__main__":
    main()
