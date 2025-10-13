#!/usr/bin/env python3
"""
Train final NCF model with best hyperparameters on full XWines_Slim dataset.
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
import json
import logging
from typing import Dict, Tuple

warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('final_ncf_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class FinalNCFTrainer:
    """
    Train final NCF model with best hyperparameters on full dataset.
    """
    
    def __init__(self, data_path="data", results_path="results"):
        self.data_path = data_path
        self.results_path = results_path
        self.user_mapping = None
        self.item_mapping = None
        self.id_to_user = None
        self.id_to_item = None
        self.n_users = 0
        self.n_items = 0
        self.ratings_df = None
        self.user_ids = None
        self.item_ids = None
        self.ratings = None
        
        # Best hyperparameters from tuning
        self.best_params = {
            'embedding_size': 64,
            'hidden_units_1': 192,
            'hidden_units_2': 64,
            'hidden_units_3': 64,
            'dropout_rate': 0.2,
            'learning_rate': 0.0013353819088790589,
            'batch_norm': False
        }
        
        os.makedirs(self.results_path, exist_ok=True)
        
    def load_data(self):
        """
        Load the full XWines_Slim dataset.
        """
        logger.info("Loading full XWines_Slim dataset...")
        
        # Load ratings data
        self.ratings_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_150K_ratings.csv"))
        
        logger.info(f"Loaded {len(self.ratings_df)} ratings")
        logger.info(f"Unique users: {self.ratings_df['UserID'].nunique()}")
        logger.info(f"Unique wines: {self.ratings_df['WineID'].nunique()}")
        logger.info(f"Rating range: {self.ratings_df['Rating'].min()} - {self.ratings_df['Rating'].max()}")
    
    def prepare_data_for_ncf(self):
        """
        Prepare data for Neural Collaborative Filtering.
        """
        logger.info("Preparing data for Neural Collaborative Filtering...")
        
        # Create user and item mappings
        unique_users = sorted(self.ratings_df['UserID'].unique())
        unique_items = sorted(self.ratings_df['WineID'].unique())
        
        self.user_mapping = {user_id: idx for idx, user_id in enumerate(unique_users)}
        self.item_mapping = {item_id: idx for idx, item_id in enumerate(unique_items)}
        
        self.id_to_user = {idx: user_id for user_id, idx in self.user_mapping.items()}
        self.id_to_item = {idx: item_id for item_id, idx in self.item_mapping.items()}
        
        self.n_users = len(unique_users)
        self.n_items = len(unique_items)
        
        # Map user and item IDs to indices
        self.user_ids = self.ratings_df['UserID'].map(self.user_mapping).values
        self.item_ids = self.ratings_df['WineID'].map(self.item_mapping).values
        self.ratings = self.ratings_df['Rating'].values
        
        logger.info(f"Prepared data: {len(self.user_ids)} interactions")
        logger.info(f"Users: {self.n_users}, Items: {self.n_items}")
    
    def create_ncf_model(self) -> keras.Model:
        """
        Create Neural Collaborative Filtering model with best hyperparameters.
        
        Returns:
            keras.Model: NCF model
        """
        # Use best hyperparameters from tuning
        embedding_size = self.best_params['embedding_size']
        hidden_units_1 = self.best_params['hidden_units_1']
        hidden_units_2 = self.best_params['hidden_units_2']
        hidden_units_3 = self.best_params['hidden_units_3']
        dropout_rate = self.best_params['dropout_rate']
        learning_rate = self.best_params['learning_rate']
        batch_norm = self.best_params['batch_norm']
        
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
        hidden_units = [hidden_units_1, hidden_units_2, hidden_units_3]
        
        for units in hidden_units:
            x = layers.Dense(units, activation='relu')(x)
            if batch_norm:
                x = layers.BatchNormalization()(x)
            x = layers.Dropout(dropout_rate)(x)
        
        # Output layer
        output = layers.Dense(1, activation='linear', name='rating')(x)
        
        # Create model
        model = keras.Model(inputs=[user_input, item_input], outputs=output)
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='mse',
            metrics=['mae']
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
    
    def train_final_model(self, test_size: float = 0.2, epochs: int = 50) -> keras.Model:
        """
        Train final model with best hyperparameters on full dataset.
        
        Args:
            test_size: Fraction of data to use for testing
            epochs: Number of training epochs
            
        Returns:
            keras.Model: Trained model
        """
        logger.info("Training final NCF model with best hyperparameters...")
        logger.info(f"Best hyperparameters: {self.best_params}")
        
        # Create train/test split
        train_user_ids, test_user_ids, train_item_ids, test_item_ids, train_ratings, test_ratings = train_test_split(
            self.user_ids, self.item_ids, self.ratings, 
            test_size=test_size, random_state=42
        )
        
        logger.info(f"Train set: {len(train_user_ids)} samples")
        logger.info(f"Test set: {len(test_user_ids)} samples")
        
        # Create model
        model = self.create_ncf_model()
        
        # Prepare training and test data
        train_data = {
            'user_id': train_user_ids,
            'item_id': train_item_ids
        }
        
        test_data = {
            'user_id': test_user_ids,
            'item_id': test_item_ids
        }
        
        # Train model
        logger.info(f"Starting training for {epochs} epochs...")
        history = model.fit(
            train_data,
            train_ratings,
            validation_data=(test_data, test_ratings),
            epochs=epochs,
            batch_size=256,
            verbose=1,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-6
                )
            ]
        )
        
        # Evaluate on test set
        logger.info("Evaluating model on test set...")
        test_predictions = model.predict(test_data, verbose=0).flatten()
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(test_ratings, test_predictions))
        mae = mean_absolute_error(test_ratings, test_predictions)
        user_rmse, user_mae = self.calculate_user_metrics(test_predictions, test_ratings, test_user_ids)
        
        # Log results
        logger.info("Final Model Performance:")
        logger.info(f"  RMSE: {rmse:.4f}")
        logger.info(f"  MAE: {mae:.4f}")
        logger.info(f"  UserRMSE: {user_rmse:.4f}")
        logger.info(f"  UserMAE: {user_mae:.4f}")
        logger.info(f"  Epochs trained: {len(history.history['loss'])}")
        
        # Save results
        results = {
            'hyperparameters': self.best_params,
            'test_metrics': {
                'rmse': float(rmse),
                'mae': float(mae),
                'user_rmse': float(user_rmse),
                'user_mae': float(user_mae)
            },
            'training_history': {
                'epochs_trained': len(history.history['loss']),
                'final_train_loss': float(history.history['loss'][-1]),
                'final_val_loss': float(history.history['val_loss'][-1]),
                'final_train_mae': float(history.history['mae'][-1]),
                'final_val_mae': float(history.history['val_mae'][-1])
            },
            'data_info': {
                'total_samples': len(self.ratings_df),
                'train_samples': len(train_user_ids),
                'test_samples': len(test_user_ids),
                'n_users': self.n_users,
                'n_items': self.n_items
            }
        }
        
        # Save results to file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = os.path.join(self.results_path, f"final_ncf_model_results_{timestamp}.json")
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to {results_file}")
        
        # Save model
        model_file = os.path.join(self.results_path, f"final_ncf_model_{timestamp}.h5")
        model.save(model_file)
        logger.info(f"Model saved to {model_file}")
        
        return model, results
    
    def run_final_training(self, test_size: float = 0.2, epochs: int = 50):
        """
        Run the complete final training pipeline.
        
        Args:
            test_size: Fraction of data to use for testing
            epochs: Number of training epochs
            
        Returns:
            tuple: (model, results)
        """
        logger.info("Starting Final NCF Model Training Pipeline")
        logger.info("=" * 60)
        
        # Load and prepare data
        self.load_data()
        self.prepare_data_for_ncf()
        
        # Train final model
        model, results = self.train_final_model(test_size, epochs)
        
        logger.info("Final model training completed successfully!")
        return model, results

def main():
    """Main function to run final model training."""
    trainer = FinalNCFTrainer()
    model, results = trainer.run_final_training(test_size=0.2, epochs=50)
    return model, results

if __name__ == "__main__":
    main()
