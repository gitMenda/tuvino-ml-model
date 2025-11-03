#!/usr/bin/env python3
"""
Train final Two Tower model with best hyperparameters on full XWines_Slim dataset.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
from datetime import datetime
import os
import json
import logging
from typing import Dict, Tuple
import sys

# Add the src directory to the path to import the Two Tower model
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from baseline_models.two_tower_recommender import TwoTowerModel, WineInteractionDataset, TwoTowerRecommender

warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('final_two_tower_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class FinalTwoTowerTrainer:
    """
    Train final Two Tower model with best hyperparameters on full dataset.
    """
    
    def __init__(self, data_path="data", results_path="results"):
        self.data_path = data_path
        self.results_path = results_path
        self.ratings_df = None
        self.wines_df = None
        self.user_features = None
        self.item_features = None
        
        # Best hyperparameters from tuning (Trial 21 - best RMSE: 0.4626)
        self.best_params = {
            'embedding_dim': 117,
            'user_hidden_1': 144,
            'user_hidden_2': 99,
            'item_hidden_1': 149,
            'item_hidden_2': 106,
            'dropout_rate': 0.10074324492048581,
            'learning_rate': 0.0005614710833353601,
            'batch_size': 175
        }
        
        os.makedirs(self.results_path, exist_ok=True)
        
    def load_data(self):
        """
        Load the full XWines_Slim dataset.
        """
        logger.info("Loading full XWines_Slim dataset...")
        
        # Load ratings data
        self.ratings_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_150K_ratings.csv"))
        
        # Load wines data
        self.wines_df = pd.read_csv(os.path.join(self.data_path, "XWines_Slim_1K_wines.csv"))
        
        logger.info(f"Loaded {len(self.ratings_df)} ratings and {len(self.wines_df)} wines")
        logger.info(f"Unique users: {self.ratings_df['UserID'].nunique()}")
        logger.info(f"Unique wines: {self.ratings_df['WineID'].nunique()}")
        logger.info(f"Rating range: {self.ratings_df['Rating'].min()} - {self.ratings_df['Rating'].max()}")
    
    def prepare_features(self):
        """
        Prepare user and item features using the existing TwoTowerRecommender methods.
        """
        logger.info("Preparing user and item features using existing methods...")
        
        # Create a TwoTowerRecommender instance to use its feature preparation methods
        recommender = TwoTowerRecommender()
        
        # Use the existing comprehensive feature preparation methods
        self.user_features = recommender.prepare_user_features(self.ratings_df, self.wines_df)
        self.item_features = recommender.prepare_item_features(self.wines_df)
        
        logger.info(f"Prepared features for {len(self.user_features)} users and {len(self.item_features)} wines")
    
    def create_data_loaders(self, test_size: float = 0.2, batch_size: int = None):
        """
        Create train/test data loaders with 80/20 split.
        
        Args:
            test_size: Fraction of data to use for testing
            batch_size: Batch size for data loaders (uses best_params if None)
            
        Returns:
            tuple: (train_loader, test_loader, train_dataset, test_dataset)
        """
        logger.info("Creating train/test data loaders...")
        
        if batch_size is None:
            batch_size = self.best_params['batch_size']
        
        # Create dataset
        dataset = WineInteractionDataset(self.ratings_df, self.user_features, self.item_features)
        
        # Split data (80/20)
        train_size = int((1 - test_size) * len(dataset))
        test_size_actual = len(dataset) - train_size
        
        train_dataset, test_dataset = torch.utils.data.random_split(
            dataset, [train_size, test_size_actual], 
            generator=torch.Generator().manual_seed(42)
        )
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        logger.info(f"Created data loaders: {len(train_dataset)} train, {len(test_dataset)} test samples")
        logger.info(f"Batch size: {batch_size}")
        
        return train_loader, test_loader, train_dataset, test_dataset
    
    def create_two_tower_model(self) -> TwoTowerModel:
        """
        Create Two Tower Model with best hyperparameters.
        
        Returns:
            TwoTowerModel: Configured model
        """
        # Get feature dimensions from a sample
        sample_user_id = list(self.user_features.keys())[0]
        sample_item_id = list(self.item_features.keys())[0]
        
        user_input_dim = len(self.user_features[sample_user_id])
        item_input_dim = len(self.item_features[sample_item_id])
        
        # Use best hyperparameters from tuning
        embedding_dim = self.best_params['embedding_dim']
        user_hidden_dims = [self.best_params['user_hidden_1'], self.best_params['user_hidden_2']]
        item_hidden_dims = [self.best_params['item_hidden_1'], self.best_params['item_hidden_2']]
        
        # Create model
        model = TwoTowerModel(
            user_input_dim=user_input_dim,
            item_input_dim=item_input_dim,
            embedding_dim=embedding_dim,
            user_hidden_dims=user_hidden_dims,
            item_hidden_dims=item_hidden_dims
        )
        
        # Update dropout rates in the model
        self._update_dropout_rates(model, self.best_params['dropout_rate'])
        
        return model
    
    def _update_dropout_rates(self, model: TwoTowerModel, dropout_rate: float):
        """
        Update dropout rates in the model.
        
        Args:
            model: Two Tower Model
            dropout_rate: New dropout rate
        """
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.p = dropout_rate
    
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
    
    def train_final_model(self, test_size: float = 0.2, epochs: int = 50) -> Tuple[TwoTowerModel, Dict]:
        """
        Train final model with best hyperparameters on full dataset.
        
        Args:
            test_size: Fraction of data to use for testing
            epochs: Number of training epochs
            
        Returns:
            tuple: (trained_model, results_dict)
        """
        logger.info("Training final Two Tower model with best hyperparameters...")
        logger.info(f"Best hyperparameters: {self.best_params}")
        
        # Create data loaders
        train_loader, test_loader, train_dataset, test_dataset = self.create_data_loaders(test_size)
        
        # Create model
        model = self.create_two_tower_model()
        
        # Set up training
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        optimizer = optim.Adam(model.parameters(), lr=self.best_params['learning_rate'])
        criterion = nn.MSELoss()
        
        # Training with early stopping
        best_val_loss = float('inf')
        patience = 10
        patience_counter = 0
        epochs_trained = 0
        
        train_losses = []
        val_losses = []
        train_maes = []
        val_maes = []
        
        logger.info(f"Starting training for {epochs} epochs on {device}...")
        
        for epoch in range(epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            train_mae = 0.0
            
            for batch in train_loader:
                user_features = batch['user_features'].to(device)
                item_features = batch['item_features'].to(device)
                ratings = batch['rating'].to(device)
                
                optimizer.zero_grad()
                predictions = model(user_features, item_features)
                loss = criterion(predictions, ratings)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                train_mae += torch.mean(torch.abs(predictions - ratings)).item()
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_mae = 0.0
            
            with torch.no_grad():
                for batch in test_loader:
                    user_features = batch['user_features'].to(device)
                    item_features = batch['item_features'].to(device)
                    ratings = batch['rating'].to(device)
                    
                    predictions = model(user_features, item_features)
                    loss = criterion(predictions, ratings)
                    
                    val_loss += loss.item()
                    val_mae += torch.mean(torch.abs(predictions - ratings)).item()
            
            # Calculate average losses
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(test_loader)
            avg_train_mae = train_mae / len(train_loader)
            avg_val_mae = val_mae / len(test_loader)
            
            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)
            train_maes.append(avg_train_mae)
            val_maes.append(avg_val_mae)
            
            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                # Save best model weights
                best_model_state = model.state_dict().copy()
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break
            
            epochs_trained = epoch + 1
            
            # Log progress
            if epoch % 5 == 0 or epoch == epochs - 1:
                logger.info(f"Epoch {epoch + 1}/{epochs}: "
                           f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, "
                           f"Train MAE: {avg_train_mae:.4f}, Val MAE: {avg_val_mae:.4f}")
        
        # Load best model weights
        model.load_state_dict(best_model_state)
        
        # Evaluate on test set
        logger.info("Evaluating model on test set...")
        model.eval()
        test_predictions = []
        test_actual = []
        test_user_ids = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                user_features = batch['user_features'].to(device)
                item_features = batch['item_features'].to(device)
                ratings = batch['rating'].to(device)

                predictions = model(user_features, item_features)

                test_predictions.extend(predictions.cpu().numpy().flatten())
                test_actual.extend(ratings.cpu().numpy().flatten())

                # Get actual user IDs from the test_dataset
                # Need to map back from batch indices to actual user IDs
                batch_size = len(predictions)
                start_idx = batch_idx * test_loader.batch_size
                for i in range(batch_size):
                    global_idx = start_idx + i
                    if global_idx < len(test_dataset):
                        sample_idx = test_dataset.indices[global_idx]
                        user_id = self.ratings_df.iloc[sample_idx]['UserID']
                        test_user_ids.append(user_id)
                    else:
                        test_user_ids.append(0)  # Fallback (shouldn't happen)
        
        test_predictions = np.array(test_predictions)
        test_actual = np.array(test_actual)
        test_user_ids = np.array(test_user_ids)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(test_actual, test_predictions))
        mae = mean_absolute_error(test_actual, test_predictions)
        user_rmse, user_mae = self.calculate_user_metrics(test_predictions, test_actual, test_user_ids)
        
        # Log results
        logger.info("Final Model Performance:")
        logger.info(f"  RMSE: {rmse:.4f}")
        logger.info(f"  MAE: {mae:.4f}")
        logger.info(f"  UserRMSE: {user_rmse:.4f}")
        logger.info(f"  UserMAE: {user_mae:.4f}")
        logger.info(f"  Epochs trained: {epochs_trained}")
        
        # Prepare results
        results = {
            'hyperparameters': self.best_params,
            'test_metrics': {
                'rmse': float(rmse),
                'mae': float(mae),
                'user_rmse': float(user_rmse),
                'user_mae': float(user_mae)
            },
            'training_history': {
                'epochs_trained': epochs_trained,
                'final_train_loss': float(train_losses[-1]),
                'final_val_loss': float(val_losses[-1]),
                'final_train_mae': float(train_maes[-1]),
                'final_val_mae': float(val_maes[-1]),
                'train_losses': train_losses,
                'val_losses': val_losses,
                'train_maes': train_maes,
                'val_maes': val_maes
            },
            'data_info': {
                'total_samples': len(self.ratings_df),
                'train_samples': len(train_dataset),
                'test_samples': len(test_dataset),
                'n_users': len(self.user_features),
                'n_items': len(self.item_features)
            }
        }
        
        # Save results to file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = os.path.join(self.results_path, f"final_two_tower_model_results_{timestamp}.json")
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to {results_file}")
        
        # Save model
        model_file = os.path.join(self.results_path, f"final_two_tower_model_{timestamp}.pth")
        torch.save({
            'model_state_dict': model.state_dict(),
            'hyperparameters': self.best_params,
            'user_features': self.user_features,
            'item_features': self.item_features
        }, model_file)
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
        logger.info("Starting Final Two Tower Model Training Pipeline")
        logger.info("=" * 60)
        
        # Load and prepare data
        self.load_data()
        self.prepare_features()
        
        # Train final model
        model, results = self.train_final_model(test_size, epochs)
        
        logger.info("Final model training completed successfully!")
        return model, results

def main():
    """Main function to run final model training."""
    trainer = FinalTwoTowerTrainer()
    model, results = trainer.run_final_training(test_size=0.2, epochs=50)
    return model, results

if __name__ == "__main__":
    main()
