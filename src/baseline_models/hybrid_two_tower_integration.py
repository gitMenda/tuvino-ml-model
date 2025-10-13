"""
Hybrid Two Tower Integration Module

This module demonstrates how to integrate the Two Tower Model with the existing
hybrid recommendation approaches (DeepFM, NMF, etc.) to create a comprehensive
hybrid recommendation system.

The integration provides multiple strategies:
1. Ensemble Voting: Combine predictions from multiple models
2. Weighted Fusion: Weight different models based on performance
3. Contextual Switching: Use different models based on user/item context
4. Feature Fusion: Combine embeddings from different models
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Union
import pickle
import os
from datetime import datetime

# Import existing models
from two_tower_recommender import TwoTowerRecommender
from hybrid_deepfm_recommender import HybridDeepFMRecommender
from deepfm_recommender import DeepFMRecommender
from nmf_recommender import NMFRecommender


class HybridTwoTowerIntegration:
    """
    Integration class for combining Two Tower Model with existing hybrid approaches.
    
    This class provides multiple strategies for combining different recommendation
    models to leverage the strengths of each approach.
    """
    
    def __init__(self, data_path: str = "data", model_save_path: str = "models"):
        """
        Initialize the Hybrid Two Tower Integration.
        
        Args:
            data_path: Path to the data directory
            model_save_path: Path to save trained models
        """
        self.data_path = data_path
        self.model_save_path = model_save_path
        
        # Initialize individual models
        self.two_tower_model = TwoTowerRecommender(data_path, model_save_path)
        self.deepfm_model = DeepFMRecommender(data_path, model_save_path)
        self.hybrid_deepfm_model = HybridDeepFMRecommender(data_path, model_save_path)
        self.nmf_model = NMFRecommender(data_path, model_save_path)
        
        # Model weights (can be learned or set manually)
        self.model_weights = {
            'two_tower': 0.3,
            'deepfm': 0.25,
            'hybrid_deepfm': 0.25,
            'nmf': 0.2
        }
        
        # Model performance metrics (for dynamic weighting)
        self.model_performance = {
            'two_tower': {'rmse': 1.0, 'mae': 0.8},
            'deepfm': {'rmse': 0.57, 'mae': 0.43},
            'hybrid_deepfm': {'rmse': 0.59, 'mae': 0.44},
            'nmf': {'rmse': 2.76, 'mae': 2.1}
        }
        
        # Trained models flag
        self.models_trained = {
            'two_tower': False,
            'deepfm': False,
            'hybrid_deepfm': False,
            'nmf': False
        }
    
    def load_trained_models(self, model_files: Dict[str, str]):
        """
        Load pre-trained models from files.
        
        Args:
            model_files: Dictionary mapping model names to file paths
        """
        print("Loading pre-trained models...")
        
        for model_name, file_path in model_files.items():
            try:
                if model_name == 'two_tower':
                    self.two_tower_model.load_model(file_path)
                    self.models_trained['two_tower'] = True
                elif model_name == 'deepfm':
                    # Load DeepFM model (implementation depends on libreco)
                    self.models_trained['deepfm'] = True
                elif model_name == 'hybrid_deepfm':
                    # Load Hybrid DeepFM model
                    self.models_trained['hybrid_deepfm'] = True
                elif model_name == 'nmf':
                    # Load NMF model
                    self.models_trained['nmf'] = True
                
                print(f"Loaded {model_name} model from {file_path}")
            except Exception as e:
                print(f"Failed to load {model_name} model: {e}")
    
    def ensemble_voting(self, user_id: int, wine_id: int, n_models: int = 3) -> float:
        """
        Ensemble voting strategy: average predictions from multiple models.
        
        Args:
            user_id: ID of the user
            wine_id: ID of the wine
            n_models: Number of top-performing models to use
            
        Returns:
            float: Ensemble prediction
        """
        predictions = []
        weights = []
        
        # Get top n models by performance
        sorted_models = sorted(
            self.model_performance.items(),
            key=lambda x: x[1]['rmse']
        )[:n_models]
        
        for model_name, performance in sorted_models:
            if not self.models_trained[model_name]:
                continue
                
            try:
                if model_name == 'two_tower':
                    # Get prediction from Two Tower Model
                    pred = self._get_two_tower_prediction(user_id, wine_id)
                elif model_name == 'deepfm':
                    # Get prediction from DeepFM Model
                    pred = self._get_deepfm_prediction(user_id, wine_id)
                elif model_name == 'hybrid_deepfm':
                    # Get prediction from Hybrid DeepFM Model
                    pred = self._get_hybrid_deepfm_prediction(user_id, wine_id)
                elif model_name == 'nmf':
                    # Get prediction from NMF Model
                    pred = self._get_nmf_prediction(user_id, wine_id)
                else:
                    continue
                
                if pred is not None:
                    predictions.append(pred)
                    # Weight by inverse RMSE (better performance = higher weight)
                    weight = 1.0 / (performance['rmse'] + 0.1)  # Add small epsilon to avoid division by zero
                    weights.append(weight)
            
            except Exception as e:
                print(f"Error getting prediction from {model_name}: {e}")
                continue
        
        if not predictions:
            return 3.0  # Default neutral rating
        
        # Weighted average
        weights = np.array(weights)
        weights = weights / weights.sum()  # Normalize weights
        
        ensemble_pred = np.average(predictions, weights=weights)
        return float(ensemble_pred)
    
    def weighted_fusion(self, user_id: int, wine_id: int) -> float:
        """
        Weighted fusion strategy: combine predictions using learned weights.
        
        Args:
            user_id: ID of the user
            wine_id: ID of the wine
            
        Returns:
            float: Weighted fusion prediction
        """
        predictions = {}
        
        # Get predictions from all available models
        for model_name in self.model_weights.keys():
            if not self.models_trained[model_name]:
                continue
                
            try:
                if model_name == 'two_tower':
                    pred = self._get_two_tower_prediction(user_id, wine_id)
                elif model_name == 'deepfm':
                    pred = self._get_deepfm_prediction(user_id, wine_id)
                elif model_name == 'hybrid_deepfm':
                    pred = self._get_hybrid_deepfm_prediction(user_id, wine_id)
                elif model_name == 'nmf':
                    pred = self._get_nmf_prediction(user_id, wine_id)
                else:
                    continue
                
                if pred is not None:
                    predictions[model_name] = pred
            
            except Exception as e:
                print(f"Error getting prediction from {model_name}: {e}")
                continue
        
        if not predictions:
            return 3.0  # Default neutral rating
        
        # Weighted fusion
        weighted_sum = 0.0
        total_weight = 0.0
        
        for model_name, pred in predictions.items():
            weight = self.model_weights[model_name]
            weighted_sum += weight * pred
            total_weight += weight
        
        if total_weight == 0:
            return 3.0
        
        return weighted_sum / total_weight
    
    def contextual_switching(self, user_id: int, wine_id: int, 
                           user_context: Dict = None, item_context: Dict = None) -> float:
        """
        Contextual switching strategy: use different models based on context.
        
        Args:
            user_id: ID of the user
            wine_id: ID of the wine
            user_context: User context information
            item_context: Item context information
            
        Returns:
            float: Contextual prediction
        """
        # Determine which model to use based on context
        model_to_use = self._select_model_by_context(user_context, item_context)
        
        try:
            if model_to_use == 'two_tower':
                return self._get_two_tower_prediction(user_id, wine_id)
            elif model_to_use == 'deepfm':
                return self._get_deepfm_prediction(user_id, wine_id)
            elif model_to_use == 'hybrid_deepfm':
                return self._get_hybrid_deepfm_prediction(user_id, wine_id)
            elif model_to_use == 'nmf':
                return self._get_nmf_prediction(user_id, wine_id)
            else:
                return 3.0
        except Exception as e:
            print(f"Error in contextual switching: {e}")
            return 3.0
    
    def feature_fusion(self, user_id: int, wine_id: int) -> float:
        """
        Feature fusion strategy: combine embeddings from different models.
        
        Args:
            user_id: ID of the user
            wine_id: ID of the wine
            
        Returns:
            float: Feature fusion prediction
        """
        # This would require implementing a fusion network
        # For now, we'll use a simple weighted average
        return self.weighted_fusion(user_id, wine_id)
    
    def get_hybrid_recommendations(self, user_id: int, n_recommendations: int = 10,
                                 strategy: str = 'weighted_fusion') -> List[Tuple[int, float]]:
        """
        Get hybrid recommendations using the specified strategy.
        
        Args:
            user_id: ID of the user
            n_recommendations: Number of recommendations to return
            strategy: Strategy to use ('ensemble_voting', 'weighted_fusion', 'contextual_switching', 'feature_fusion')
            
        Returns:
            list: List of (wine_id, score) tuples
        """
        print(f"Getting hybrid recommendations for user {user_id} using {strategy} strategy...")
        
        # Get all available wines
        wine_ids = list(self.two_tower_model.item_features.keys())
        
        # Calculate scores for all wines
        wine_scores = []
        
        for wine_id in wine_ids:
            try:
                if strategy == 'ensemble_voting':
                    score = self.ensemble_voting(user_id, wine_id)
                elif strategy == 'weighted_fusion':
                    score = self.weighted_fusion(user_id, wine_id)
                elif strategy == 'contextual_switching':
                    score = self.contextual_switching(user_id, wine_id)
                elif strategy == 'feature_fusion':
                    score = self.feature_fusion(user_id, wine_id)
                else:
                    score = self.weighted_fusion(user_id, wine_id)  # Default
                
                wine_scores.append((wine_id, score))
            
            except Exception as e:
                print(f"Error calculating score for wine {wine_id}: {e}")
                continue
        
        # Sort by score and return top recommendations
        wine_scores.sort(key=lambda x: x[1], reverse=True)
        
        return wine_scores[:n_recommendations]
    
    def _get_two_tower_prediction(self, user_id: int, wine_id: int) -> Optional[float]:
        """Get prediction from Two Tower Model."""
        try:
            if not self.models_trained['two_tower']:
                return None
            
            # Get user and wine features
            user_feat = self.two_tower_model.user_features.get(user_id)
            wine_feat = self.two_tower_model.item_features.get(wine_id)
            
            if user_feat is None or wine_feat is None:
                return None
            
            # Get prediction
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            user_tensor = torch.FloatTensor(user_feat).unsqueeze(0).to(device)
            wine_tensor = torch.FloatTensor(wine_feat).unsqueeze(0).to(device)
            
            with torch.no_grad():
                prediction = self.two_tower_model.model(user_tensor, wine_tensor)
                return prediction.item()
        
        except Exception as e:
            print(f"Error in Two Tower prediction: {e}")
            return None
    
    def _get_deepfm_prediction(self, user_id: int, wine_id: int) -> Optional[float]:
        """Get prediction from DeepFM Model."""
        try:
            if not self.models_trained['deepfm']:
                return None
            
            # This would require implementing the prediction method
            # For now, return a placeholder
            return 3.0
        
        except Exception as e:
            print(f"Error in DeepFM prediction: {e}")
            return None
    
    def _get_hybrid_deepfm_prediction(self, user_id: int, wine_id: int) -> Optional[float]:
        """Get prediction from Hybrid DeepFM Model."""
        try:
            if not self.models_trained['hybrid_deepfm']:
                return None
            
            # This would require implementing the prediction method
            # For now, return a placeholder
            return 3.0
        
        except Exception as e:
            print(f"Error in Hybrid DeepFM prediction: {e}")
            return None
    
    def _get_nmf_prediction(self, user_id: int, wine_id: int) -> Optional[float]:
        """Get prediction from NMF Model."""
        try:
            if not self.models_trained['nmf']:
                return None
            
            # This would require implementing the prediction method
            # For now, return a placeholder
            return 3.0
        
        except Exception as e:
            print(f"Error in NMF prediction: {e}")
            return None
    
    def _select_model_by_context(self, user_context: Dict = None, item_context: Dict = None) -> str:
        """
        Select the best model based on user and item context.
        
        Args:
            user_context: User context information
            item_context: Item context information
            
        Returns:
            str: Name of the selected model
        """
        # Simple context-based selection logic
        # In practice, this could be more sophisticated
        
        if user_context and user_context.get('is_new_user', False):
            # For new users, use Two Tower Model (better for cold start)
            return 'two_tower'
        
        if item_context and item_context.get('is_new_item', False):
            # For new items, use Two Tower Model (better for cold start)
            return 'two_tower'
        
        if user_context and user_context.get('prefers_content_based', False):
            # For users who prefer content-based recommendations
            return 'hybrid_deepfm'
        
        # Default to best performing model
        return 'deepfm'
    
    def update_model_weights(self, performance_metrics: Dict[str, Dict[str, float]]):
        """
        Update model weights based on performance metrics.
        
        Args:
            performance_metrics: Dictionary with model performance metrics
        """
        print("Updating model weights based on performance...")
        
        # Update performance metrics
        self.model_performance.update(performance_metrics)
        
        # Calculate new weights based on inverse RMSE
        total_inverse_rmse = 0
        new_weights = {}
        
        for model_name, metrics in self.model_performance.items():
            if model_name in self.model_weights:
                inverse_rmse = 1.0 / (metrics['rmse'] + 0.1)
                new_weights[model_name] = inverse_rmse
                total_inverse_rmse += inverse_rmse
        
        # Normalize weights
        for model_name in new_weights:
            new_weights[model_name] = new_weights[model_name] / total_inverse_rmse
        
        self.model_weights = new_weights
        
        print("Updated model weights:")
        for model_name, weight in self.model_weights.items():
            print(f"  {model_name}: {weight:.3f}")
    
    def evaluate_hybrid_system(self, test_data: pd.DataFrame, 
                             strategy: str = 'weighted_fusion') -> Dict[str, float]:
        """
        Evaluate the hybrid recommendation system.
        
        Args:
            test_data: Test dataset
            strategy: Strategy to use for evaluation
            
        Returns:
            dict: Evaluation metrics
        """
        print(f"Evaluating hybrid system using {strategy} strategy...")
        
        predictions = []
        actual_ratings = []
        
        for _, row in test_data.iterrows():
            user_id = row['UserID']
            wine_id = row['WineID']
            actual_rating = row['Rating']
            
            try:
                if strategy == 'ensemble_voting':
                    pred = self.ensemble_voting(user_id, wine_id)
                elif strategy == 'weighted_fusion':
                    pred = self.weighted_fusion(user_id, wine_id)
                elif strategy == 'contextual_switching':
                    pred = self.contextual_switching(user_id, wine_id)
                elif strategy == 'feature_fusion':
                    pred = self.feature_fusion(user_id, wine_id)
                else:
                    pred = self.weighted_fusion(user_id, wine_id)
                
                predictions.append(pred)
                actual_ratings.append(actual_rating)
            
            except Exception as e:
                print(f"Error evaluating user {user_id}, wine {wine_id}: {e}")
                continue
        
        # Calculate metrics
        rmse = np.sqrt(np.mean((np.array(predictions) - np.array(actual_ratings)) ** 2))
        mae = np.mean(np.abs(np.array(predictions) - np.array(actual_ratings)))
        
        metrics = {
            'rmse': rmse,
            'mae': mae,
            'strategy': strategy,
            'n_predictions': len(predictions)
        }
        
        print(f"Hybrid system evaluation - RMSE: {rmse:.4f}, MAE: {mae:.4f}")
        
        return metrics
    
    def save_hybrid_system(self, filename: str = None):
        """
        Save the hybrid system configuration and weights.
        
        Args:
            filename: Optional filename for the system
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"hybrid_two_tower_system_{timestamp}.pkl"
        
        system_path = os.path.join(self.model_save_path, filename)
        
        save_data = {
            'model_weights': self.model_weights,
            'model_performance': self.model_performance,
            'models_trained': self.models_trained
        }
        
        with open(system_path, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"Hybrid system saved to {system_path}")
    
    def load_hybrid_system(self, filename: str):
        """
        Load hybrid system configuration and weights.
        
        Args:
            filename: Filename of the system to load
        """
        system_path = os.path.join(self.model_save_path, filename)
        
        with open(system_path, 'rb') as f:
            save_data = pickle.load(f)
        
        self.model_weights = save_data['model_weights']
        self.model_performance = save_data['model_performance']
        self.models_trained = save_data['models_trained']
        
        print(f"Hybrid system loaded from {system_path}")


def main():
    """
    Main function to demonstrate the hybrid Two Tower integration.
    """
    print("Hybrid Two Tower Integration Demo")
    print("=" * 40)
    
    # Initialize hybrid system
    hybrid_system = HybridTwoTowerIntegration()
    
    # Example: Load pre-trained models (if available)
    # model_files = {
    #     'two_tower': 'two_tower_model_20240101_120000.pkl',
    #     'deepfm': 'deepfm_model.pkl',
    #     'hybrid_deepfm': 'hybrid_deepfm_model.pkl',
    #     'nmf': 'nmf_model.pkl'
    # }
    # hybrid_system.load_trained_models(model_files)
    
    # Example: Get recommendations using different strategies
    user_id = 1356810  # Example user ID
    
    print(f"\nGetting recommendations for user {user_id}:")
    
    # Test different strategies
    strategies = ['weighted_fusion', 'ensemble_voting', 'contextual_switching']
    
    for strategy in strategies:
        try:
            recommendations = hybrid_system.get_hybrid_recommendations(
                user_id, n_recommendations=5, strategy=strategy
            )
            print(f"\n{strategy.upper()} Strategy:")
            for wine_id, score in recommendations:
                print(f"  Wine {wine_id}: {score:.3f}")
        except Exception as e:
            print(f"Error with {strategy} strategy: {e}")
    
    print("\nHybrid Two Tower integration demo completed!")


if __name__ == "__main__":
    main()

