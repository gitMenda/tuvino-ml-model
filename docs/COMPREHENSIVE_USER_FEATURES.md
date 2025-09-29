# Comprehensive User Features for Two Tower Model

## Overview

The Two Tower Model now includes **53 comprehensive user features** that capture detailed user preferences across all major wine attributes. This represents a significant enhancement from the basic 10 features, providing rich user representations for better personalization.

## Complete Feature Breakdown (53 Total Features)

### 1. Basic User Statistics (8 features)
- **Average rating given**: Mean of all user's ratings
- **Rating consistency**: Standard deviation of ratings
- **Number of ratings**: Total count of ratings given
- **Minimum rating given**: Lowest rating the user has given
- **Maximum rating given**: Highest rating the user has given
- **Number of different wines tried**: Unique wines rated
- **Average ratings per wine**: Ratings count / wines tried
- **Coefficient of variation**: Rating std / rating mean

### 2. Wine Type Preferences (6 features)
Based on actual user ratings for different wine types:
- **Red wine preference**: Weighted average rating for red wines
- **White wine preference**: Weighted average rating for white wines
- **Sparkling wine preference**: Weighted average rating for sparkling wines
- **Rosé wine preference**: Weighted average rating for rosé wines
- **Dessert wine preference**: Weighted average rating for dessert wines
- **Dessert/Port wine preference**: Weighted average rating for dessert/port wines

### 3. Wine Attribute Preferences (25 features)

#### 3.1 ABV Preferences (3 features)
- **Weighted average ABV**: ABV weighted by user ratings
- **Average ABV tried**: Simple average of ABV values
- **ABV preference**: High ABV rating - Low ABV rating (preference for high vs low alcohol)

#### 3.2 Body Type Preferences (5 features)
- **Very light-bodied preference**: Weighted average rating for very light-bodied wines
- **Light-bodied preference**: Weighted average rating for light-bodied wines
- **Medium-bodied preference**: Weighted average rating for medium-bodied wines
- **Full-bodied preference**: Weighted average rating for full-bodied wines
- **Very full-bodied preference**: Weighted average rating for very full-bodied wines

#### 3.3 Acidity Preferences (3 features)
- **Low acidity preference**: Weighted average rating for low acidity wines
- **Medium acidity preference**: Weighted average rating for medium acidity wines
- **High acidity preference**: Weighted average rating for high acidity wines

#### 3.4 Country Preferences (5 features)
- **Top 5 country preferences**: Weighted average ratings for user's top 5 most-rated countries
- Countries are ranked by the number of ratings given by the user
- Provides regional taste preferences

#### 3.5 Grape Variety Preferences (5 features)
- **Top 5 grape preferences**: Weighted average ratings for user's top 5 most-rated primary grapes
- Grapes are ranked by the number of ratings given by the user
- Captures varietal preferences

#### 3.6 Wine Complexity Preferences (2 features)
- **Complexity preference**: Complex wine rating - Simple wine rating
- **Average complexity tried**: Average complexity level of wines tried (1=Single, 2=Simple Blend, 3=Complex Blend)

#### 3.7 Wine Quality Indicators (2 features)
- **Reserve preference**: Reserve wine rating - Non-reserve wine rating
- **Grand preference**: Grand wine rating - Non-grand wine rating

### 4. Rating Behavior Patterns (8 features)
- **High rating proportion**: Proportion of 4-5 star ratings
- **Low rating proportion**: Proportion of 1-2 star ratings
- **Rating entropy**: Entropy of rating distribution (diversity measure)
- **1-star rating proportion**: Proportion of 1-star ratings
- **2-star rating proportion**: Proportion of 2-star ratings
- **3-star rating proportion**: Proportion of 3-star ratings
- **4-star rating proportion**: Proportion of 4-star ratings
- **5-star rating proportion**: Proportion of 5-star ratings

### 5. Preference Diversity Metrics (4 features)
- **Rating range**: Difference between max and min ratings
- **Rating variance**: Variance of user's ratings
- **Unique ratings count**: Number of different rating values used
- **Rating skewness**: Skewness of rating distribution

### 6. Temporal Rating Patterns (4 features)
- **Date range**: Days between first and last rating
- **Average days between ratings**: Temporal spacing of ratings
- **Rating trend**: Linear trend in ratings over time
- **Rating frequency**: Ratings per day

## Key Enhancements

### 1. **Comprehensive Attribute Coverage**
- **ABV Analysis**: Captures alcohol preference patterns
- **Body Type Analysis**: Detailed body preference across all 5 levels
- **Acidity Analysis**: Complete acidity preference spectrum
- **Geographic Preferences**: Country-based taste patterns
- **Varietal Preferences**: Grape variety preferences
- **Complexity Analysis**: Simple vs complex wine preferences
- **Quality Indicators**: Premium wine preferences

### 2. **Weighted Preference Calculation**
All preferences use **weighted averages** where:
- **Weight = User's Rating** (higher ratings = more influence)
- **Formula**: `Σ(rating × attribute_value) / Σ(rating)`
- This ensures that wines the user liked more have greater influence on their preference profile

### 3. **Dynamic Top-N Selection**
- **Countries**: Top 5 by rating count (not global popularity)
- **Grapes**: Top 5 by rating count (personal favorites)
- This ensures features reflect the user's actual consumption patterns

### 4. **Preference Difference Metrics**
- **ABV Preference**: High ABV rating - Low ABV rating
- **Complexity Preference**: Complex wine rating - Simple wine rating
- **Quality Preferences**: Premium wine rating - Regular wine rating
- These capture relative preferences rather than absolute ratings

## Example User Feature Vector

```python
# Example for a user who prefers full-bodied red wines with high ABV
user_features = [
    # Basic stats (8)
    4.1, 0.7, 32, 2.5, 5.0, 28, 1.14, 0.17,
    
    # Wine type preferences (6)
    4.3, 3.8, 3.2, 0.0, 0.0, 0.0,  # Strong red wine preference
    
    # ABV preferences (3)
    13.8, 13.2, 0.4,  # Prefers higher ABV wines
    
    # Body preferences (5)
    0.0, 0.0, 3.5, 4.2, 4.0,  # Prefers full-bodied wines
    
    # Acidity preferences (3)
    3.8, 4.0, 4.1,  # Slight preference for higher acidity
    
    # Country preferences (5) - top 5 by user's rating count
    4.2, 4.0, 3.8, 3.5, 0.0,  # France, Italy, Spain, US, etc.
    
    # Grape preferences (5) - top 5 by user's rating count
    4.3, 4.1, 3.9, 3.7, 0.0,  # Cabernet, Merlot, Syrah, etc.
    
    # Complexity preferences (2)
    0.2, 2.1,  # Slight preference for complex wines
    
    # Quality preferences (2)
    0.3, 0.1,  # Slight preference for reserve wines
    
    # Rating patterns (8)
    0.75, 0.05, 1.1, 0.02, 0.03, 0.20, 0.40, 0.35,
    
    # Diversity metrics (4)
    2.5, 0.49, 4, 0.2,
    
    # Temporal patterns (4)
    180, 5.6, 0.001, 0.18
]
```

## Benefits of Enhanced Features

### 1. **Precise Personalization**
- Captures nuanced preferences across all wine attributes
- Enables fine-grained recommendation matching
- Better handles diverse user taste profiles

### 2. **Cold Start Improvement**
- Rich default features for new users
- Gradual feature refinement as user rates more wines
- Better initial recommendations

### 3. **Recommendation Quality**
- More accurate user embeddings
- Better similarity scoring between users and wines
- Improved recommendation diversity and relevance

### 4. **Model Interpretability**
- Features are human-interpretable
- Enables user profiling and analysis
- Facilitates model debugging and improvement

### 5. **Scalability**
- Features are efficiently calculated
- Suitable for real-time recommendation systems
- Can be updated incrementally

## Usage Example

```python
# Load data and prepare comprehensive user features
ratings_df, wines_df = recommender.load_data()
user_features = recommender.prepare_user_features(ratings_df, wines_df)

# Each user now has 53-dimensional feature vector
user_id = 1356810
features = user_features[user_id]  # Shape: (53,)

# Features are automatically weighted by user ratings
# Higher-rated wines have more influence on preference calculations
```

## Future Enhancements

1. **Advanced Temporal Features**: Seasonal patterns, rating momentum
2. **Social Features**: Friend preferences, social influence
3. **Contextual Features**: Time of day, occasion preferences
4. **Demographic Features**: Age, location, profession (if available)
5. **Advanced Quality Indicators**: Price range, critic scores
6. **Preference Clustering**: Group users with similar taste profiles
7. **Dynamic Feature Updates**: Real-time feature updates as users rate

## Conclusion

The comprehensive user features provide a rich foundation for the Two Tower Model, enabling highly personalized wine recommendations that capture the full spectrum of user preferences across all major wine attributes. This enhancement significantly improves the model's ability to understand and predict user preferences, leading to better recommendation quality and user satisfaction.
