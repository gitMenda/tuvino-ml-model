# Two Tower Model for Wine Recommendation System

## Overview

The Two Tower Model is a modern recommendation architecture that learns separate embeddings for users and items (wines) and uses similarity scoring to generate recommendations. This approach is particularly effective for scalable, real-time recommendation systems and addresses cold start problems.

## Architecture

### Core Components

1. **User Tower**: Encodes user features and interaction history
2. **Item Tower**: Encodes wine features and content information  
3. **Similarity Scoring**: Computes user-item similarity for recommendations

### Key Features

- **Scalable**: Efficient for large-scale recommendation systems
- **Real-time**: Fast inference for online recommendations
- **Cold Start**: Handles new users and items effectively
- **Hybrid Ready**: Integrates seamlessly with existing models

## Implementation Details

### User Tower

The User Tower learns user embeddings based on:

- **Interaction Patterns**: User rating behavior and preferences
- **User Statistics**: Average rating, rating consistency, number of wines tried
- **Preference Features**: Wine type preferences (extensible)
- **Demographic Features**: Can be extended with user demographics

**Input Features (10 dimensions):**
- Average rating given
- Rating consistency (standard deviation)
- Number of ratings
- Minimum/maximum ratings given
- Number of different wines tried
- Average ratings per wine
- Coefficient of variation
- Wine type preferences (2 placeholder features)

**Architecture:**
```
Input (10) → [128, 64] → Output (64)
```

### Item Tower

The Item Tower learns wine embeddings based on:

- **Wine Characteristics**: Type, ABV, body, acidity
- **Regional Information**: Country, region, winery
- **Grape Information**: Primary grape, grape complexity
- **Quality Indicators**: Vintage information, wine name patterns

**Input Features (15 dimensions):**
- Wine type (encoded)
- ABV (alcohol by volume)
- Body (ordinal encoding)
- Acidity (ordinal encoding)
- Country (hash encoded)
- Grape complexity (number of grape varieties)
- Primary grape (hash encoded)
- Region (hash encoded)
- Winery (hash encoded)
- Vintage count and latest vintage
- Wine ID pattern
- Wine name length
- Reserve/Grand indicators

**Architecture:**
```
Input (15) → [128, 64] → Output (64)
```

### Similarity Scoring

The model uses cosine similarity between normalized user and item embeddings:

1. **Embedding Generation**: Both towers produce 64-dimensional embeddings
2. **Normalization**: L2 normalization for better similarity computation
3. **Similarity Calculation**: Cosine similarity between user and item embeddings
4. **Rating Prediction**: Learned transformation from similarity to rating (1-5 scale)

## Integration with Existing System

### Hybrid Strategies

The Two Tower Model integrates with existing models through multiple strategies:

#### 1. Ensemble Voting
- Combines predictions from multiple models
- Uses top N performing models
- Weights by inverse RMSE (better performance = higher weight)

#### 2. Weighted Fusion
- Combines predictions using learned weights
- Weights based on model performance
- Dynamic weight adjustment based on performance metrics

#### 3. Contextual Switching
- Selects different models based on context
- New users/items → Two Tower Model (better cold start)
- Content-focused users → Hybrid DeepFM
- Default → Best performing model (DeepFM)

#### 4. Feature Fusion
- Combines embeddings from different models
- Uses fusion network to combine features
- More sophisticated than simple averaging

### Model Weights (Default)

```python
model_weights = {
    'two_tower': 0.3,      # Good for cold start
    'deepfm': 0.25,        # Best overall performance
    'hybrid_deepfm': 0.25, # Good for content-based
    'nmf': 0.2            # Baseline model
}
```

## Usage Examples

### Basic Two Tower Model

```python
from two_tower_recommender import TwoTowerRecommender

# Initialize and train
recommender = TwoTowerRecommender()
results = recommender.run_full_pipeline(epochs=50, batch_size=256)

# Get recommendations
recommendations = recommender.get_recommendations(user_id=1356810, n_recommendations=10)
```

### Hybrid Integration

```python
from hybrid_two_tower_integration import HybridTwoTowerIntegration

# Initialize hybrid system
hybrid_system = HybridTwoTowerIntegration()

# Load pre-trained models
model_files = {
    'two_tower': 'two_tower_model.pkl',
    'deepfm': 'deepfm_model.pkl',
    'hybrid_deepfm': 'hybrid_deepfm_model.pkl',
    'nmf': 'nmf_model.pkl'
}
hybrid_system.load_trained_models(model_files)

# Get hybrid recommendations
recommendations = hybrid_system.get_hybrid_recommendations(
    user_id=1356810, 
    n_recommendations=10,
    strategy='weighted_fusion'
)
```

## Training Process

### Data Preparation

1. **Load Data**: XWines_Slim dataset (150K ratings, 1K wines)
2. **User Features**: Extract user interaction patterns and statistics
3. **Item Features**: Process wine characteristics and content information
4. **Dataset Creation**: Create PyTorch dataset for training

### Training Configuration

```python
# Model parameters
embedding_dim = 64
user_hidden_dims = [128, 64]
item_hidden_dims = [128, 64]

# Training parameters
epochs = 50
batch_size = 256
learning_rate = 0.001
test_size = 0.2
```

### Training Loop

1. **Forward Pass**: User and item features through respective towers
2. **Similarity Calculation**: Cosine similarity between embeddings
3. **Rating Prediction**: Transform similarity to rating scale
4. **Loss Calculation**: MSE loss between predicted and actual ratings
5. **Backpropagation**: Update model parameters
6. **Validation**: Evaluate on test set

## Performance Characteristics

### Strengths

- **Cold Start**: Excellent for new users and items
- **Scalability**: Efficient for large-scale systems
- **Real-time**: Fast inference for online recommendations
- **Interpretability**: Clear user and item representations
- **Flexibility**: Easy to extend with new features

### Limitations

- **Collaborative Filtering**: May not capture complex user-item interactions as well as DeepFM
- **Feature Engineering**: Requires careful feature design
- **Training Data**: Needs sufficient user-item interactions

### Expected Performance

Based on the architecture and feature design:
- **RMSE**: ~0.8-1.2 (estimated)
- **MAE**: ~0.6-0.9 (estimated)
- **Cold Start**: Significantly better than collaborative-only models

## Future Enhancements

### 1. Advanced User Features
- User demographic information
- Temporal features (seasonal preferences)
- Social features (friend preferences)
- Contextual features (time of day, occasion)

### 2. Advanced Item Features
- Wine reviews and descriptions (NLP features)
- Wine images (computer vision features)
- Price and availability information
- Wine ratings from critics

### 3. Model Improvements
- **Contrastive Learning**: Use contrastive loss for better embeddings
- **Multi-task Learning**: Predict multiple objectives simultaneously
- **Attention Mechanisms**: Focus on important features
- **Graph Neural Networks**: Model user-item relationships

### 4. Integration Enhancements
- **Dynamic Weighting**: Learn optimal model weights
- **Contextual Models**: Different models for different contexts
- **Ensemble Methods**: More sophisticated ensemble techniques
- **Online Learning**: Update models with new data

## File Structure

```
Wine-Recommender-System/
├── two_tower_recommender.py          # Core Two Tower Model implementation
├── hybrid_two_tower_integration.py   # Integration with existing models
├── TWO_TOWER_MODEL_DOCUMENTATION.md  # This documentation
└── models/                           # Trained model files
    ├── two_tower_model_*.pkl
    └── hybrid_two_tower_system_*.pkl
```

## Dependencies

```python
torch>=1.9.0
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
```

## Next Steps

1. **Training**: Train the Two Tower Model on the XWines dataset
2. **Evaluation**: Compare performance with existing models
3. **Integration**: Implement full integration with existing hybrid system
4. **Optimization**: Fine-tune hyperparameters and architecture
5. **Deployment**: Prepare for production deployment

## Conclusion

The Two Tower Model provides a modern, scalable approach to wine recommendations that complements the existing hybrid system. Its strength in handling cold start problems and real-time inference makes it an excellent addition to the recommendation pipeline, while its integration capabilities allow for sophisticated hybrid approaches that leverage the strengths of multiple models.

