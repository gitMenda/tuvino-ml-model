"""
Two Tower Model Recommender System

This module implements a Two Tower Model for wine recommendations that learns separate
embeddings for users and items (wines) and uses similarity scoring for recommendations.

The Two Tower Model consists of:
1. User Tower: Encodes user features and interaction history
2. Item Tower: Encodes wine features and content information
3. Similarity Scoring: Computes user-item similarity for recommendations

This approach is particularly effective for:
- Cold start problems (new users/items)
- Scalable recommendations
- Real-time inference
- Hybrid recommendation systems
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
from datetime import datetime
import os
import pickle
from typing import Dict, List, Tuple, Optional, Union
import json

warnings.filterwarnings('ignore')


class WineInteractionDataset(Dataset):
    """
    Dataset class for wine user-item interactions.
    
    This dataset handles the conversion of user-item interactions into
    training examples for the Two Tower Model.
    """
    
    def __init__(self, interactions_df: pd.DataFrame, user_features: Dict, item_features: Dict):
        """
        Initialize the dataset.
        
        Args:
            interactions_df: DataFrame with user-item interactions (ratings)
            user_features: Dictionary mapping user_id to user feature vector
            item_features: Dictionary mapping wine_id to wine feature vector
        """
        self.interactions_df = interactions_df
        self.user_features = user_features
        self.item_features = item_features
        self.user_ids = list(user_features.keys())
        self.item_ids = list(item_features.keys())
        
    def __len__(self):
        """Return the number of interactions."""
        return len(self.interactions_df)
    
    def __getitem__(self, idx):
        """
        Get a training example.
        
        Args:
            idx: Index of the interaction
            
        Returns:
            dict: Training example with user features, item features, and rating
        """
        row = self.interactions_df.iloc[idx]
        user_id = row['UserID']
        wine_id = row['WineID']
        rating = row['Rating']
        
        # Get user and item features
        user_feat = self.user_features.get(user_id, np.zeros(53))  # Updated default features
        item_feat = self.item_features.get(wine_id, np.zeros(15))  # Default features
        
        return {
            'user_features': torch.FloatTensor(user_feat),
            'item_features': torch.FloatTensor(item_feat),
            'rating': torch.FloatTensor([rating])
        }


class UserTower(nn.Module):
    """
    User Tower for encoding user features and interaction history.
    
    This tower learns user embeddings based on:
    - User interaction patterns
    - User preferences (derived from ratings)
    - User demographic features (if available)
    """
    
    def __init__(self, input_dim: int, embedding_dim: int = 64, hidden_dims: List[int] = [128, 64]):
        """
        Initialize the User Tower.
        
        Args:
            input_dim: Dimension of input user features
            embedding_dim: Dimension of output user embedding
            hidden_dims: List of hidden layer dimensions
        """
        super(UserTower, self).__init__()
        
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        
        # Build the network layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.BatchNorm1d(hidden_dim)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, embedding_dim))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, user_features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the User Tower.
        
        Args:
            user_features: Input user features tensor
            
        Returns:
            torch.Tensor: User embedding
        """
        return self.network(user_features)


class ItemTower(nn.Module):
    """
    Item Tower for encoding wine features and content information.
    
    This tower learns wine embeddings based on:
    - Wine characteristics (type, grapes, ABV, body, acidity)
    - Wine region and country information
    - Wine complexity and quality indicators
    """
    
    def __init__(self, input_dim: int, embedding_dim: int = 64, hidden_dims: List[int] = [128, 64]):
        """
        Initialize the Item Tower.
        
        Args:
            input_dim: Dimension of input wine features
            embedding_dim: Dimension of output wine embedding
            hidden_dims: List of hidden layer dimensions
        """
        super(ItemTower, self).__init__()
        
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        
        # Build the network layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.BatchNorm1d(hidden_dim)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, embedding_dim))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, item_features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the Item Tower.
        
        Args:
            item_features: Input wine features tensor
            
        Returns:
            torch.Tensor: Wine embedding
        """
        return self.network(item_features)


class TwoTowerModel(nn.Module):
    """
    Two Tower Model for wine recommendations.
    
    This model combines user and item towers to generate recommendations
    through similarity scoring between user and wine embeddings.
    """
    
    def __init__(self, user_input_dim: int, item_input_dim: int, 
                 embedding_dim: int = 64, user_hidden_dims: List[int] = [128, 64],
                 item_hidden_dims: List[int] = [128, 64]):
        """
        Initialize the Two Tower Model.
        
        Args:
            user_input_dim: Dimension of user input features
            item_input_dim: Dimension of item input features
            embedding_dim: Dimension of output embeddings
            user_hidden_dims: Hidden layer dimensions for user tower
            item_hidden_dims: Hidden layer dimensions for item tower
        """
        super(TwoTowerModel, self).__init__()
        
        self.embedding_dim = embedding_dim
        
        # Initialize towers
        self.user_tower = UserTower(user_input_dim, embedding_dim, user_hidden_dims)
        self.item_tower = ItemTower(item_input_dim, embedding_dim, item_hidden_dims)
        
        # Similarity scoring layer (optional - can use cosine similarity instead)
        self.similarity_layer = nn.Linear(embedding_dim * 2, 1)
        
    def forward(self, user_features: torch.Tensor, item_features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through both towers.
        
        Args:
            user_features: User features tensor
            item_features: Wine features tensor
            
        Returns:
            torch.Tensor: Predicted rating
        """
        # Get embeddings from both towers
        user_embedding = self.user_tower(user_features)
        item_embedding = self.item_tower(item_features)
        
        # Compute similarity (using dot product + learned transformation)
        # Normalize embeddings for better similarity computation
        user_embedding = nn.functional.normalize(user_embedding, p=2, dim=1)
        item_embedding = nn.functional.normalize(item_embedding, p=2, dim=1)
        
        # Concatenate embeddings and pass through similarity layer
        combined = torch.cat([user_embedding, item_embedding], dim=1)
        similarity = self.similarity_layer(combined)
        
        # Scale to rating range (1-5)
        rating = torch.sigmoid(similarity) * 4 + 1
        
        return rating
    
    def get_user_embedding(self, user_features: torch.Tensor) -> torch.Tensor:
        """
        Get user embedding for recommendation generation.
        
        Args:
            user_features: User features tensor
            
        Returns:
            torch.Tensor: User embedding
        """
        with torch.no_grad():
            user_embedding = self.user_tower(user_features)
            return nn.functional.normalize(user_embedding, p=2, dim=1)
    
    def get_item_embedding(self, item_features: torch.Tensor) -> torch.Tensor:
        """
        Get item embedding for recommendation generation.
        
        Args:
            item_features: Wine features tensor
            
        Returns:
            torch.Tensor: Wine embedding
        """
        with torch.no_grad():
            item_embedding = self.item_tower(item_features)
            return nn.functional.normalize(item_embedding, p=2, dim=1)


class TwoTowerRecommender:
    """
    Two Tower Recommender System for wine recommendations.
    
    This class provides a complete implementation of the Two Tower Model
    with training, evaluation, and recommendation generation capabilities.
    """
    
    def __init__(self, data_path: str = "data", model_save_path: str = "models"):
        """
        Initialize the Two Tower Recommender.
        
        Args:
            data_path: Path to the data directory
            model_save_path: Path to save trained models
        """
        self.data_path = data_path
        self.model_save_path = model_save_path
        self.model = None
        self.user_encoder = LabelEncoder()
        self.item_encoder = LabelEncoder()
        self.user_scaler = StandardScaler()
        self.item_scaler = StandardScaler()
        self.user_features = {}
        self.item_features = {}
        
        # Create models directory if it doesn't exist
        os.makedirs(model_save_path, exist_ok=True)
    
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load and preprocess the XWines_Slim dataset.
        
        Returns:
            tuple: (ratings_df, wines_df) containing the loaded data
        """
        print("Loading XWines_Slim dataset...")
        
        # Load ratings data
        ratings_path = os.path.join(self.data_path, "XWines_Slim_150K_ratings.csv")
        ratings_df = pd.read_csv(ratings_path)
        
        # Load wines data
        wines_path = os.path.join(self.data_path, "XWines_Slim_1K_wines.csv")
        wines_df = pd.read_csv(wines_path)
        
        print(f"Loaded {len(ratings_df)} ratings and {len(wines_df)} wines")
        print(f"Rating range: {ratings_df['Rating'].min()} - {ratings_df['Rating'].max()}")
        print(f"Unique users: {ratings_df['UserID'].nunique()}")
        print(f"Unique wines: {ratings_df['WineID'].nunique()}")
        
        return ratings_df, wines_df
    
    def prepare_user_features(self, ratings_df: pd.DataFrame, wines_df: pd.DataFrame = None) -> Dict[int, np.ndarray]:
        """
        Prepare comprehensive user features based on interaction history and preferences.
        
        Args:
            ratings_df: DataFrame with ratings data
            wines_df: DataFrame with wine information (optional, for wine type preferences)
            
        Returns:
            dict: Mapping of user_id to user feature vector
        """
        print("Preparing comprehensive user features...")
        
        user_features = {}
        
        # Group by user to compute user statistics
        user_stats = ratings_df.groupby('UserID').agg({
            'Rating': ['mean', 'std', 'count', 'min', 'max'],
            'WineID': 'nunique'
        }).round(3)
        
        # Flatten column names
        user_stats.columns = ['rating_mean', 'rating_std', 'rating_count', 'rating_min', 'rating_max', 'wines_tried']
        
        # Fill missing values
        user_stats = user_stats.fillna(0)
        
        # Create wine type mapping if wines_df is provided
        wine_type_mapping = {}
        if wines_df is not None:
            wine_type_mapping = dict(zip(wines_df['WineID'], wines_df['Type']))
        
        # Create user features
        for user_id in ratings_df['UserID'].unique():
            if user_id in user_stats.index:
                stats = user_stats.loc[user_id]
                user_ratings = ratings_df[ratings_df['UserID'] == user_id]
                
                # Basic user features
                features = [
                    stats['rating_mean'],      # Average rating given
                    stats['rating_std'],       # Rating consistency
                    stats['rating_count'],     # Number of ratings
                    stats['rating_min'],       # Minimum rating given
                    stats['rating_max'],       # Maximum rating given
                    stats['wines_tried'],      # Number of different wines tried
                    stats['rating_count'] / stats['wines_tried'] if stats['wines_tried'] > 0 else 0,  # Average ratings per wine
                    stats['rating_std'] / stats['rating_mean'] if stats['rating_mean'] > 0 else 0,  # Coefficient of variation
                ]
                
                # Enhanced user preference features based on actual ratings
                if len(user_ratings) > 0:
                    # Wine type preferences (if wine type mapping available)
                    if wine_type_mapping:
                        wine_type_prefs = self._calculate_wine_type_preferences(user_ratings, wine_type_mapping)
                        features.extend(wine_type_prefs)
                    else:
                        features.extend([0, 0, 0, 0, 0, 0])  # 6 wine type preference features
                    
                    # Wine attribute preferences (ABV, Body, Acidity, Country, etc.)
                    if wines_df is not None:
                        attribute_prefs = self._calculate_wine_attribute_preferences(user_ratings, wines_df)
                        features.extend(attribute_prefs)
                    else:
                        features.extend([0] * 25)  # 25 wine attribute preference features
                    
                    # Rating behavior patterns
                    rating_patterns = self._calculate_rating_patterns(user_ratings)
                    features.extend(rating_patterns)
                    
                    # Preference diversity metrics
                    diversity_metrics = self._calculate_preference_diversity(user_ratings)
                    features.extend(diversity_metrics)
                    
                    # Temporal rating patterns
                    temporal_patterns = self._calculate_temporal_patterns(user_ratings)
                    features.extend(temporal_patterns)
                    
                else:
                    # Default features for users without ratings
                    features.extend([0] * 45)  # 6 wine type + 25 wine attributes + 6 rating patterns + 4 diversity + 4 temporal
                
                user_features[user_id] = np.array(features, dtype=np.float32)
            else:
                # Default features for users without stats
                user_features[user_id] = np.zeros(53, dtype=np.float32)  # Updated feature count: 8 basic + 6 wine type + 25 wine attributes + 8 rating patterns + 4 diversity + 4 temporal
        
        print(f"Prepared features for {len(user_features)} users")
        return user_features
    
    def _calculate_wine_type_preferences(self, user_ratings: pd.DataFrame, wine_type_mapping: Dict) -> List[float]:
        """
        Calculate user's wine type preferences based on their ratings.
        
        Args:
            user_ratings: User's rating history
            wine_type_mapping: Mapping of wine_id to wine type
            
        Returns:
            list: Wine type preference features
        """
        # Get wine types for user's rated wines
        user_ratings_with_type = user_ratings.copy()
        user_ratings_with_type['WineType'] = user_ratings_with_type['WineID'].map(wine_type_mapping)
        user_ratings_with_type = user_ratings_with_type.dropna()
        
        if len(user_ratings_with_type) == 0:
            return [0, 0, 0, 0, 0, 0]  # 6 wine types
        
        # Calculate average rating by wine type
        type_ratings = user_ratings_with_type.groupby('WineType')['Rating'].agg(['mean', 'count']).reset_index()
        
        # Create preference vector for 6 main wine types
        wine_types = ['Red', 'White', 'Sparkling', 'Rosé', 'Dessert', 'Dessert/Port']
        preferences = []
        
        for wine_type in wine_types:
            type_data = type_ratings[type_ratings['WineType'] == wine_type]
            if len(type_data) > 0:
                # Weighted average rating (by count of ratings)
                weighted_rating = (type_data['mean'] * type_data['count']).sum() / type_data['count'].sum()
                preferences.append(weighted_rating)
            else:
                preferences.append(0)  # No ratings for this type
        
        return preferences
    
    def _calculate_wine_attribute_preferences(self, user_ratings: pd.DataFrame, wines_df: pd.DataFrame) -> List[float]:
        """
        Calculate user's preferences for various wine attributes based on their ratings.
        
        Args:
            user_ratings: User's rating history
            wines_df: DataFrame with wine information
            
        Returns:
            list: Wine attribute preference features
        """
        # Merge user ratings with wine attributes
        user_ratings_with_attrs = user_ratings.merge(wines_df[['WineID', 'WineName', 'ABV', 'Body', 'Acidity', 'Country', 'Grapes']], 
                                                    on='WineID', how='left')
        
        if len(user_ratings_with_attrs) == 0:
            return [0] * 25  # 25 wine attribute features
        
        features = []
        
        # 1. ABV Preferences (3 features)
        abv_features = self._calculate_abv_preferences(user_ratings_with_attrs)
        features.extend(abv_features)
        
        # 2. Body Type Preferences (5 features)
        body_features = self._calculate_body_preferences(user_ratings_with_attrs)
        features.extend(body_features)
        
        # 3. Acidity Preferences (3 features)
        acidity_features = self._calculate_acidity_preferences(user_ratings_with_attrs)
        features.extend(acidity_features)
        
        # 4. Country Preferences (5 features)
        country_features = self._calculate_country_preferences(user_ratings_with_attrs)
        features.extend(country_features)
        
        # 5. Grape Variety Preferences (5 features)
        grape_features = self._calculate_grape_preferences(user_ratings_with_attrs)
        features.extend(grape_features)
        
        # 6. Wine Complexity Preferences (2 features)
        complexity_features = self._calculate_complexity_preferences(user_ratings_with_attrs)
        features.extend(complexity_features)
        
        # 7. Wine Quality Indicators (2 features)
        quality_features = self._calculate_quality_preferences(user_ratings_with_attrs)
        features.extend(quality_features)
        
        return features
    
    def _calculate_abv_preferences(self, user_ratings_with_attrs: pd.DataFrame) -> List[float]:
        """Calculate user's ABV preferences."""
        # Filter out wines with missing ABV
        abv_data = user_ratings_with_attrs.dropna(subset=['ABV'])
        if len(abv_data) == 0:
            return [0, 0, 0]
        
        # Convert ABV to float
        abv_data['ABV'] = pd.to_numeric(abv_data['ABV'], errors='coerce')
        abv_data = abv_data.dropna(subset=['ABV'])
        
        if len(abv_data) == 0:
            return [0, 0, 0]
        
        # Calculate weighted average ABV (weighted by ratings)
        weighted_abv = (abv_data['ABV'] * abv_data['Rating']).sum() / abv_data['Rating'].sum()
        
        # Calculate average ABV tried
        avg_abv = abv_data['ABV'].mean()
        
        # Calculate ABV range preference (high vs low ABV)
        high_abv_ratings = abv_data[abv_data['ABV'] >= 13.5]['Rating'].mean()
        low_abv_ratings = abv_data[abv_data['ABV'] < 13.5]['Rating'].mean()
        abv_preference = high_abv_ratings - low_abv_ratings if not pd.isna(high_abv_ratings) and not pd.isna(low_abv_ratings) else 0
        
        return [weighted_abv, avg_abv, abv_preference]
    
    def _calculate_body_preferences(self, user_ratings_with_attrs: pd.DataFrame) -> List[float]:
        """Calculate user's body type preferences."""
        body_data = user_ratings_with_attrs.dropna(subset=['Body'])
        if len(body_data) == 0:
            return [0, 0, 0, 0, 0]
        
        # Body type mapping
        body_mapping = {
            'Very light-bodied': 1,
            'Light-bodied': 2,
            'Medium-bodied': 3,
            'Full-bodied': 4,
            'Very full-bodied': 5
        }
        
        body_data['Body_Num'] = body_data['Body'].map(body_mapping)
        body_data = body_data.dropna(subset=['Body_Num'])
        
        if len(body_data) == 0:
            return [0, 0, 0, 0, 0]
        
        # Calculate average rating by body type
        body_ratings = body_data.groupby('Body')['Rating'].agg(['mean', 'count']).reset_index()
        
        # Create preference vector for 5 body types
        body_types = ['Very light-bodied', 'Light-bodied', 'Medium-bodied', 'Full-bodied', 'Very full-bodied']
        preferences = []
        
        for body_type in body_types:
            type_data = body_ratings[body_ratings['Body'] == body_type]
            if len(type_data) > 0:
                # Weighted average rating
                weighted_rating = (type_data['mean'] * type_data['count']).sum() / type_data['count'].sum()
                preferences.append(weighted_rating)
            else:
                preferences.append(0)
        
        return preferences
    
    def _calculate_acidity_preferences(self, user_ratings_with_attrs: pd.DataFrame) -> List[float]:
        """Calculate user's acidity preferences."""
        acidity_data = user_ratings_with_attrs.dropna(subset=['Acidity'])
        if len(acidity_data) == 0:
            return [0, 0, 0]
        
        # Calculate average rating by acidity level
        acidity_ratings = acidity_data.groupby('Acidity')['Rating'].agg(['mean', 'count']).reset_index()
        
        # Create preference vector for 3 acidity levels
        acidity_levels = ['Low', 'Medium', 'High']
        preferences = []
        
        for acidity_level in acidity_levels:
            level_data = acidity_ratings[acidity_ratings['Acidity'] == acidity_level]
            if len(level_data) > 0:
                # Weighted average rating
                weighted_rating = (level_data['mean'] * level_data['count']).sum() / level_data['count'].sum()
                preferences.append(weighted_rating)
            else:
                preferences.append(0)
        
        return preferences
    
    def _calculate_country_preferences(self, user_ratings_with_attrs: pd.DataFrame) -> List[float]:
        """Calculate user's country preferences (top 5 countries)."""
        country_data = user_ratings_with_attrs.dropna(subset=['Country'])
        if len(country_data) == 0:
            return [0, 0, 0, 0, 0]
        
        # Get top 5 countries by rating count
        top_countries = country_data['Country'].value_counts().head(5).index.tolist()
        
        # Calculate average rating by country
        country_ratings = country_data.groupby('Country')['Rating'].agg(['mean', 'count']).reset_index()
        
        preferences = []
        for country in top_countries:
            country_data_filtered = country_ratings[country_ratings['Country'] == country]
            if len(country_data_filtered) > 0:
                # Weighted average rating
                weighted_rating = (country_data_filtered['mean'] * country_data_filtered['count']).sum() / country_data_filtered['count'].sum()
                preferences.append(weighted_rating)
            else:
                preferences.append(0)
        
        # Pad with zeros if less than 5 countries
        while len(preferences) < 5:
            preferences.append(0)
        
        return preferences
    
    def _calculate_grape_preferences(self, user_ratings_with_attrs: pd.DataFrame) -> List[float]:
        """Calculate user's grape variety preferences (top 5 grapes)."""
        grape_data = user_ratings_with_attrs.dropna(subset=['Grapes'])
        if len(grape_data) == 0:
            return [0, 0, 0, 0, 0]
        
        # Extract primary grape from each wine
        grape_data['PrimaryGrape'] = grape_data['Grapes'].apply(self._extract_primary_grape)
        
        # Get top 5 primary grapes by rating count
        top_grapes = grape_data['PrimaryGrape'].value_counts().head(5).index.tolist()
        
        # Calculate average rating by grape
        grape_ratings = grape_data.groupby('PrimaryGrape')['Rating'].agg(['mean', 'count']).reset_index()
        
        preferences = []
        for grape in top_grapes:
            grape_data_filtered = grape_ratings[grape_ratings['PrimaryGrape'] == grape]
            if len(grape_data_filtered) > 0:
                # Weighted average rating
                weighted_rating = (grape_data_filtered['mean'] * grape_data_filtered['count']).sum() / grape_data_filtered['count'].sum()
                preferences.append(weighted_rating)
            else:
                preferences.append(0)
        
        # Pad with zeros if less than 5 grapes
        while len(preferences) < 5:
            preferences.append(0)
        
        return preferences
    
    def _calculate_complexity_preferences(self, user_ratings_with_attrs: pd.DataFrame) -> List[float]:
        """Calculate user's wine complexity preferences."""
        grape_data = user_ratings_with_attrs.dropna(subset=['Grapes'])
        if len(grape_data) == 0:
            return [0, 0]
        
        # Calculate grape complexity for each wine
        grape_data['GrapeComplexity'] = grape_data['Grapes'].apply(self._get_grape_complexity)
        
        # Calculate average rating by complexity
        complexity_ratings = grape_data.groupby('GrapeComplexity')['Rating'].agg(['mean', 'count']).reset_index()
        
        # Simple vs Complex wine preferences
        simple_rating = complexity_ratings[complexity_ratings['GrapeComplexity'] == 'Single_Variety']['mean'].iloc[0] if len(complexity_ratings[complexity_ratings['GrapeComplexity'] == 'Single_Variety']) > 0 else 0
        complex_rating = complexity_ratings[complexity_ratings['GrapeComplexity'] == 'Blend_Complex']['mean'].iloc[0] if len(complexity_ratings[complexity_ratings['GrapeComplexity'] == 'Blend_Complex']) > 0 else 0
        
        complexity_preference = complex_rating - simple_rating if not pd.isna(complex_rating) and not pd.isna(simple_rating) else 0
        
        # Average complexity tried
        avg_complexity = grape_data['GrapeComplexity'].apply(lambda x: 1 if x == 'Single_Variety' else 2 if x == 'Blend_Simple' else 3).mean()
        
        return [complexity_preference, avg_complexity]
    
    def _calculate_quality_preferences(self, user_ratings_with_attrs: pd.DataFrame) -> List[float]:
        """Calculate user's wine quality indicator preferences."""
        # This is a simplified version - in practice, you might have more quality indicators
        wine_data = user_ratings_with_attrs.dropna(subset=['WineName'])
        if len(wine_data) == 0:
            return [0, 0]
        
        # Check for quality indicators in wine names
        wine_data['HasReserve'] = wine_data['WineName'].str.contains('Reserve', case=False, na=False).astype(int)
        wine_data['HasGrand'] = wine_data['WineName'].str.contains('Grand', case=False, na=False).astype(int)
        
        # Calculate average rating for wines with/without quality indicators
        reserve_rating = wine_data[wine_data['HasReserve'] == 1]['Rating'].mean() if wine_data['HasReserve'].sum() > 0 else 0
        non_reserve_rating = wine_data[wine_data['HasReserve'] == 0]['Rating'].mean() if (wine_data['HasReserve'] == 0).sum() > 0 else 0
        
        grand_rating = wine_data[wine_data['HasGrand'] == 1]['Rating'].mean() if wine_data['HasGrand'].sum() > 0 else 0
        non_grand_rating = wine_data[wine_data['HasGrand'] == 0]['Rating'].mean() if (wine_data['HasGrand'] == 0).sum() > 0 else 0
        
        reserve_preference = reserve_rating - non_reserve_rating if not pd.isna(reserve_rating) and not pd.isna(non_reserve_rating) else 0
        grand_preference = grand_rating - non_grand_rating if not pd.isna(grand_rating) and not pd.isna(non_grand_rating) else 0
        
        return [reserve_preference, grand_preference]
    
    def _extract_primary_grape(self, grapes_str):
        """Extract the primary grape variety from the grapes list."""
        try:
            import ast
            grapes_list = ast.literal_eval(grapes_str)
            return grapes_list[0] if grapes_list else 'Unknown'
        except:
            return str(grapes_str)
    
    def _get_grape_complexity(self, grapes_str):
        """Determine wine complexity based on number of grape varieties."""
        try:
            import ast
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
    
    def _calculate_rating_patterns(self, user_ratings: pd.DataFrame) -> List[float]:
        """
        Calculate user's rating behavior patterns.
        
        Args:
            user_ratings: User's rating history
            
        Returns:
            list: Rating pattern features
        """
        ratings = user_ratings['Rating'].values
        
        # Rating distribution features
        rating_counts = np.bincount(ratings.astype(int), minlength=6)[1:]  # Count for ratings 1-5
        
        # Normalize to get proportions
        total_ratings = len(ratings)
        if total_ratings > 0:
            rating_proportions = rating_counts / total_ratings
        else:
            rating_proportions = np.zeros(5)
        
        # Additional pattern features
        high_rating_prop = np.sum(rating_proportions[3:])  # Proportion of 4-5 star ratings
        low_rating_prop = np.sum(rating_proportions[:2])   # Proportion of 1-2 star ratings
        rating_entropy = -np.sum(rating_proportions * np.log(rating_proportions + 1e-8))  # Entropy of rating distribution
        
        return [high_rating_prop, low_rating_prop, rating_entropy] + rating_proportions.tolist()
    
    def _calculate_preference_diversity(self, user_ratings: pd.DataFrame) -> List[float]:
        """
        Calculate user's preference diversity metrics.
        
        Args:
            user_ratings: User's rating history
            
        Returns:
            list: Diversity metric features
        """
        ratings = user_ratings['Rating'].values
        
        # Rating range diversity
        rating_range = ratings.max() - ratings.min()
        
        # Rating variance
        rating_variance = np.var(ratings)
        
        # Number of unique ratings given
        unique_ratings = len(np.unique(ratings))
        
        # Rating distribution skewness (simplified)
        rating_mean = np.mean(ratings)
        rating_skew = np.mean((ratings - rating_mean) ** 3) / (np.std(ratings) ** 3 + 1e-8)
        
        return [rating_range, rating_variance, unique_ratings, rating_skew]
    
    def _calculate_temporal_patterns(self, user_ratings: pd.DataFrame) -> List[float]:
        """
        Calculate user's temporal rating patterns.
        
        Args:
            user_ratings: User's rating history
            
        Returns:
            list: Temporal pattern features
        """
        # Convert Date column to datetime if it exists
        if 'Date' in user_ratings.columns:
            user_ratings['Date'] = pd.to_datetime(user_ratings['Date'])
            
            # Calculate temporal features
            date_range = (user_ratings['Date'].max() - user_ratings['Date'].min()).days
            avg_days_between_ratings = date_range / len(user_ratings) if len(user_ratings) > 1 else 0
            
            # Rating trend (simplified)
            user_ratings_sorted = user_ratings.sort_values('Date')
            if len(user_ratings_sorted) > 1:
                rating_trend = np.polyfit(range(len(user_ratings_sorted)), user_ratings_sorted['Rating'], 1)[0]
            else:
                rating_trend = 0
        else:
            date_range = 0
            avg_days_between_ratings = 0
            rating_trend = 0
        
        # Rating frequency (ratings per day)
        rating_frequency = len(user_ratings) / max(date_range, 1)
        
        return [date_range, avg_days_between_ratings, rating_trend, rating_frequency]
    
    def prepare_item_features(self, wines_df: pd.DataFrame) -> Dict[int, np.ndarray]:
        """
        Prepare wine features for the item tower.
        
        Args:
            wines_df: DataFrame with wine information
            
        Returns:
            dict: Mapping of wine_id to wine feature vector
        """
        print("Preparing wine features...")
        
        wine_features = {}
        
        # Process each wine
        for _, wine in wines_df.iterrows():
            wine_id = wine['WineID']
            
            # Basic wine features
            features = []
            
            # 1. Wine type (one-hot encoded)
            wine_type = wine['Type']
            type_mapping = {'Red': 1, 'White': 2, 'Sparkling': 3, 'Rosé': 4, 'Dessert': 5, 'Dessert/Port': 6}
            features.append(type_mapping.get(wine_type, 0))
            
            # 2. ABV (alcohol by volume)
            features.append(float(wine['ABV']) if pd.notna(wine['ABV']) else 0)
            
            # 3. Body (ordinal encoding)
            body_mapping = {'Very light-bodied': 1, 'Light-bodied': 2, 'Medium-bodied': 3, 'Full-bodied': 4, 'Very full-bodied': 5}
            features.append(body_mapping.get(wine['Body'], 3))
            
            # 4. Acidity (ordinal encoding)
            acidity_mapping = {'Low': 1, 'Medium': 2, 'High': 3}
            features.append(acidity_mapping.get(wine['Acidity'], 2))
            
            # 5. Country (encoded)
            country = str(wine['Country'])
            country_hash = hash(country) % 100  # Simple hash encoding
            features.append(country_hash)
            
            # 6. Grape complexity
            grapes_str = wine['Grapes']
            try:
                import ast
                grapes_list = ast.literal_eval(grapes_str)
                grape_count = len(grapes_list)
            except:
                grape_count = 1
            features.append(grape_count)
            
            # 7. Primary grape (encoded)
            try:
                import ast
                grapes_list = ast.literal_eval(grapes_str)
                primary_grape = grapes_list[0] if grapes_list else 'Unknown'
            except:
                primary_grape = 'Unknown'
            grape_hash = hash(primary_grape) % 1000  # Simple hash encoding
            features.append(grape_hash)
            
            # 8. Region (encoded)
            region = str(wine['RegionName'])
            region_hash = hash(region) % 100  # Simple hash encoding
            features.append(region_hash)
            
            # 9. Winery (encoded)
            winery = str(wine['WineryName'])
            winery_hash = hash(winery) % 500  # Simple hash encoding
            features.append(winery_hash)
            
            # 10. Vintage information
            vintages_str = wine['Vintages']
            try:
                import ast
                vintages_list = ast.literal_eval(vintages_str)
                vintage_count = len(vintages_list)
                latest_vintage = max([v for v in vintages_list if isinstance(v, int)], default=0)
            except:
                vintage_count = 0
                latest_vintage = 0
            features.extend([vintage_count, latest_vintage])
            
            # 11. Additional features
            features.extend([
                wine_id % 1000,  # Wine ID pattern
                len(str(wine['WineName'])),  # Wine name length
                1 if 'Reserve' in str(wine['WineName']).lower() else 0,  # Reserve indicator
                1 if 'Grand' in str(wine['WineName']).lower() else 0,  # Grand indicator
            ])
            
            wine_features[wine_id] = np.array(features, dtype=np.float32)
        
        print(f"Prepared features for {len(wine_features)} wines")
        return wine_features
    
    def create_dataset(self, ratings_df: pd.DataFrame, user_features: Dict, item_features: Dict) -> WineInteractionDataset:
        """
        Create dataset for training the Two Tower Model.
        
        Args:
            ratings_df: DataFrame with ratings data
            user_features: User features dictionary
            item_features: Wine features dictionary
            
        Returns:
            WineInteractionDataset: Dataset for training
        """
        print("Creating training dataset...")
        
        # Filter interactions where both user and item have features
        valid_interactions = ratings_df[
            (ratings_df['UserID'].isin(user_features.keys())) &
            (ratings_df['WineID'].isin(item_features.keys()))
        ].copy()
        
        print(f"Valid interactions: {len(valid_interactions)} out of {len(ratings_df)}")
        
        return WineInteractionDataset(valid_interactions, user_features, item_features)
    
    def train_model(self, dataset: WineInteractionDataset, epochs: int = 50, 
                   batch_size: int = 256, learning_rate: float = 0.001,
                   test_size: float = 0.2) -> Dict:
        """
        Train the Two Tower Model.
        
        Args:
            dataset: Training dataset
            epochs: Number of training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate for optimizer
            test_size: Proportion of data to use for testing
            
        Returns:
            dict: Training results and metrics
        """
        print(f"Training Two Tower Model for {epochs} epochs...")
        
        # Split data
        train_size = int((1 - test_size) * len(dataset))
        train_dataset, test_dataset = torch.utils.data.random_split(
            dataset, [train_size, len(dataset) - train_size]
        )
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        # Get feature dimensions
        sample = dataset[0]
        user_input_dim = len(sample['user_features'])
        item_input_dim = len(sample['item_features'])
        
        # Initialize model
        self.model = TwoTowerModel(
            user_input_dim=user_input_dim,
            item_input_dim=item_input_dim,
            embedding_dim=64
        )
        
        # Set up training
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(device)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        
        # Training loop
        train_losses = []
        test_losses = []
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch in train_loader:
                user_features = batch['user_features'].to(device)
                item_features = batch['item_features'].to(device)
                ratings = batch['rating'].to(device)
                
                optimizer.zero_grad()
                predictions = self.model(user_features, item_features)
                loss = criterion(predictions, ratings)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation phase
            self.model.eval()
            test_loss = 0.0
            
            with torch.no_grad():
                for batch in test_loader:
                    user_features = batch['user_features'].to(device)
                    item_features = batch['item_features'].to(device)
                    ratings = batch['rating'].to(device)
                    
                    predictions = self.model(user_features, item_features)
                    loss = criterion(predictions, ratings)
                    test_loss += loss.item()
            
            # Calculate average losses
            avg_train_loss = train_loss / len(train_loader)
            avg_test_loss = test_loss / len(test_loader)
            
            train_losses.append(avg_train_loss)
            test_losses.append(avg_test_loss)
            
            # Learning rate scheduling
            scheduler.step(avg_test_loss)
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Train Loss = {avg_train_loss:.4f}, Test Loss = {avg_test_loss:.4f}")
        
        # Calculate final metrics
        self.model.eval()
        all_predictions = []
        all_ratings = []
        
        with torch.no_grad():
            for batch in test_loader:
                user_features = batch['user_features'].to(device)
                item_features = batch['item_features'].to(device)
                ratings = batch['rating'].to(device)
                
                predictions = self.model(user_features, item_features)
                all_predictions.extend(predictions.cpu().numpy().flatten())
                all_ratings.extend(ratings.cpu().numpy().flatten())
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(all_ratings, all_predictions))
        mae = mean_absolute_error(all_ratings, all_predictions)
        
        results = {
            'train_losses': train_losses,
            'test_losses': test_losses,
            'final_rmse': rmse,
            'final_mae': mae,
            'epochs': epochs
        }
        
        print(f"Training completed - Final RMSE: {rmse:.4f}, MAE: {mae:.4f}")
        
        return results
    
    def get_recommendations(self, user_id: int, n_recommendations: int = 10, 
                          exclude_rated: bool = True) -> List[Tuple[int, float]]:
        """
        Get recommendations for a user using the Two Tower Model.
        
        Args:
            user_id: ID of the user to get recommendations for
            n_recommendations: Number of recommendations to return
            exclude_rated: Whether to exclude wines the user has already rated
            
        Returns:
            list: List of (wine_id, similarity_score) tuples
        """
        if self.model is None:
            raise ValueError("Model not trained. Please train the model first.")
        
        print(f"Getting recommendations for user {user_id}...")
        
        # Get user features
        if user_id not in self.user_features:
            print(f"User {user_id} not found in training data. Using default features.")
            user_feat = np.zeros(53, dtype=np.float32)  # Updated feature count
        else:
            user_feat = self.user_features[user_id]
        
        # Get user embedding
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        user_tensor = torch.FloatTensor(user_feat).unsqueeze(0).to(device)
        user_embedding = self.model.get_user_embedding(user_tensor)
        
        # Calculate similarities with all wines
        similarities = []
        
        for wine_id, wine_feat in self.item_features.items():
            wine_tensor = torch.FloatTensor(wine_feat).unsqueeze(0).to(device)
            wine_embedding = self.model.get_item_embedding(wine_tensor)
            
            # Calculate cosine similarity
            similarity = torch.cosine_similarity(user_embedding, wine_embedding, dim=1).item()
            similarities.append((wine_id, similarity))
        
        # Sort by similarity and return top recommendations
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Filter out already rated wines if requested
        if exclude_rated:
            # This would require access to user's rating history
            # For now, we'll return all recommendations
            pass
        
        return similarities[:n_recommendations]
    
    def save_model(self, filename: str = None):
        """
        Save the trained model and encoders.
        
        Args:
            filename: Optional filename for the model
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"two_tower_model_{timestamp}.pkl"
        
        model_path = os.path.join(self.model_save_path, filename)
        
        # Save model state and metadata
        save_data = {
            'model_state_dict': self.model.state_dict(),
            'user_features': self.user_features,
            'item_features': self.item_features,
            'model_config': {
                'user_input_dim': len(list(self.user_features.values())[0]),
                'item_input_dim': len(list(self.item_features.values())[0]),
                'embedding_dim': 64
            }
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"Model saved to {model_path}")
    
    def load_model(self, filename: str):
        """
        Load a trained model and encoders.
        
        Args:
            filename: Filename of the model to load
        """
        model_path = os.path.join(self.model_save_path, filename)
        
        with open(model_path, 'rb') as f:
            save_data = pickle.load(f)
        
        # Load model configuration
        config = save_data['model_config']
        
        # Initialize model
        self.model = TwoTowerModel(
            user_input_dim=config['user_input_dim'],
            item_input_dim=config['item_input_dim'],
            embedding_dim=config['embedding_dim']
        )
        
        # Load model state
        self.model.load_state_dict(save_data['model_state_dict'])
        self.model.eval()
        
        # Load features
        self.user_features = save_data['user_features']
        self.item_features = save_data['item_features']
        
        print(f"Model loaded from {model_path}")
    
    def run_full_pipeline(self, epochs: int = 50, batch_size: int = 256) -> Dict:
        """
        Run the complete Two Tower Model pipeline.
        
        Args:
            epochs: Number of training epochs
            batch_size: Batch size for training
            
        Returns:
            dict: Training results
        """
        print("Two Tower Model Recommender System")
        print("=" * 40)
        print("Learning separate embeddings for users and wines")
        print("Using similarity scoring for recommendations")
        print()
        
        # Load data
        ratings_df, wines_df = self.load_data()
        
        # Prepare features
        self.user_features = self.prepare_user_features(ratings_df, wines_df)
        self.item_features = self.prepare_item_features(wines_df)
        
        # Create dataset
        dataset = self.create_dataset(ratings_df, self.user_features, self.item_features)
        
        # Train model
        results = self.train_model(dataset, epochs=epochs, batch_size=batch_size)
        
        # Save model
        self.save_model()
        
        return results


def main():
    """
    Main function to run the Two Tower Model recommender system.
    """
    # Initialize recommender
    recommender = TwoTowerRecommender()
    
    # Run full pipeline
    results = recommender.run_full_pipeline(epochs=50, batch_size=256)
    
    print("\nTwo Tower Model training completed successfully!")
    return results


if __name__ == "__main__":
    main()
