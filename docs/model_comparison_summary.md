# Model Comparison Summary

## Overview
This document compares three different recommender system models trained on the XWines_Slim dataset using 5-fold cross-validation.

## Models Compared

### 1. **DeepFM (Collaborative Filtering Only)**
- **File:** `deepfm_recommender.py`
- **Type:** Pure collaborative filtering
- **Data:** UserID, WineID, Rating only
- **Algorithm:** DeepFM with FM + Deep components
- **Library:** libreco (DatasetPure)

### 2. **NMF (Matrix Factorization)**
- **File:** `nmf_recommender.py`
- **Type:** Collaborative filtering
- **Data:** User-item interaction matrix
- **Algorithm:** Non-negative Matrix Factorization
- **Library:** scikit-learn

### 3. **Hybrid DeepFM (Collaborative + Content-Based)**
- **File:** `hybrid_deepfm_recommender.py`
- **Type:** Hybrid (Collaborative + Content-based filtering)
- **Data:** UserID, WineID, Rating + Wine features
- **Algorithm:** DeepFM with wine content features
- **Library:** libreco (DatasetFeat)

## Wine Features Used in Hybrid Model

The hybrid DeepFM model incorporates the following wine characteristics:

- **Type:** Red, White, Rosé, etc.
- **Grapes:** Grape varieties used
- **ABV:** Alcohol by volume
- **Body:** Light, Medium, Full
- **Acidity:** Low, Medium, High
- **Country:** Wine origin country
- **PrimaryGrape:** Main grape variety
- **WineCategory:** Red/White/Other classification
- **BodyCategory:** Body classification
- **AcidityCategory:** Acidity classification

## Performance Comparison

| Model | Type | RMSE | MAE | Parameters | Notes |
|-------|------|------|-----|------------|-------|
| **DeepFM (CF Only)** | Collaborative Filtering | 0.5720 ± 0.0028 | 0.4283 ± 0.0018 | ~399K | Pure user-item interactions |
| **NMF** | Collaborative Filtering | 2.7589 ± 0.0098 | 2.2713 ± 0.0127 | ~64 components | Matrix factorization baseline |
| **Hybrid DeepFM** | Hybrid (CF + CB) | 0.5883 ± 0.0053 | 0.4414 ± 0.0027 | ~460K | User-item + wine features |

## Key Insights

### 1. **DeepFM vs NMF**
- DeepFM significantly outperforms NMF (RMSE: 0.57 vs 2.76)
- DeepFM's neural network components capture complex patterns better than linear factorization
- NMF serves as a good baseline but struggles with the complexity of user preferences

### 2. **Collaborative vs Hybrid DeepFM**
- **Surprising Result:** Pure collaborative DeepFM slightly outperforms hybrid DeepFM
- **RMSE:** 0.5720 vs 0.5883 (collaborative is better)
- **MAE:** 0.4283 vs 0.4414 (collaborative is better)

### 3. **Why Hybrid Model Didn't Improve Performance**

Several possible reasons:

1. **Feature Quality:** Wine features might not be discriminative enough for this dataset
2. **Feature Engineering:** Raw wine features may need better preprocessing or encoding
3. **Data Sparsity:** Wine features might be too sparse or have too many unique values
4. **Model Complexity:** Additional features increase model complexity without adding predictive power
5. **User Behavior:** Users might rate based on personal taste rather than wine characteristics

### 4. **Model Architecture Differences**

- **DeepFM (CF):** ~399K parameters, focuses purely on user-item patterns
- **Hybrid DeepFM:** ~460K parameters, learns both user-item and wine feature interactions
- **NMF:** ~64 components, linear factorization approach

## Recommendations

1. **For Production:** Use the **pure collaborative DeepFM** model as it provides the best performance
2. **For Research:** Investigate why wine features don't improve performance - consider:
   - Better feature engineering (e.g., wine similarity matrices)
   - User demographic features
   - Temporal features (season, vintage year)
   - More sophisticated content-based approaches

3. **Hybrid Approach:** The hybrid model shows that DeepFM can successfully incorporate content features, but the current wine features may not be the right ones for this recommendation task.

## Conclusion

While the hybrid approach is theoretically sound and technically successful, the pure collaborative filtering DeepFM model performs best on this dataset. This suggests that user rating patterns are more predictive than wine characteristics for this specific recommendation task, which is common in many real-world scenarios where user preferences are highly personal and don't follow obvious content-based patterns.
