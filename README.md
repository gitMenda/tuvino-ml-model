# Hybrid Wine Recommender System

A machine learning-based wine recommendation system that combines collaborative filtering and content-based filtering to provide personalized wine recommendations.

## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Using the Model](#using-the-model)
- [Running Tests](#running-tests)
- [Understanding Results](#understanding-results)
- [File Structure](#file-structure)
- [Troubleshooting](#troubleshooting)

## Overview

This system recommends wines to users by analyzing:
- **Collaborative Filtering**: Similar users' preferences and ratings
- **Content-Based Filtering**: Wine characteristics (type, grapes, country, ABV, etc.)
- **Hybrid Approach**: Combines both methods for better recommendations

### Key Features
- Personalized wine recommendations
- Interpretable scoring system (1-5 scale)
- Model persistence (saves trained models)
- Comprehensive evaluation metrics
- Memory-efficient processing

## Installation

### Prerequisites
- Python 3.8 or higher
- At least 8GB RAM (recommended)
- 2GB free disk space

### Step 1: Install Python Dependencies

#### Option A: Using requirements.txt (Recommended)

```bash
# Install all dependencies from requirements.txt
pip3 install --break-system-packages -r requirements.txt
```

#### Option B: Using Virtual Environment (Best Practice)

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate  # On Linux/Mac
# OR
venv\Scripts\activate     # On Windows

# Install dependencies
pip install -r requirements.txt
```

**Note**: The `--break-system-packages` flag is needed on some Linux systems when installing globally. If using a virtual environment, you can omit this flag.

## Quick Start

### Option 1: Use Pre-trained Model (Fastest)

If you have a pre-trained model (`hybrid_model.pkl`):

```python
import pickle
from hybrid_recommender import HybridWineRecommender

# Load the trained model
with open('hybrid_model.pkl', 'rb') as f:
    recommender = pickle.load(f)

# Get recommendations for a user
user_id = 1216278  # Replace with actual user ID
recommendations = recommender.get_hybrid_recommendations(user_id, n_recommendations=5)

# Display recommendations
for wine_id, score in recommendations:
    wine_info = recommender.get_wine_info(wine_id)
    print(f"🍷 {wine_info['WineName']} - Score: {score:.2f}/5.0")
```

### Option 2: Train New Model

```python
from hybrid_recommender import HybridWineRecommender

# Initialize and train the model
recommender = HybridWineRecommender(
    ratings_path='data/XWines_Full_21M_ratings.csv',
    wines_path='data/XWines_Full_100K_wines.csv',
    sample_size=50000  # Adjust based on your system's memory
)

# Train both models
collab_rmse, collab_mae = recommender.train_collaborative_model()
content_rmse, content_mae = recommender.train_content_model()

# Save the trained model
import pickle
with open('hybrid_model.pkl', 'wb') as f:
    pickle.dump(recommender, f)
```

## Using the Model

### Getting Recommendations

```python
# Load the model
with open('hybrid_model.pkl', 'rb') as f:
    recommender = pickle.load(f)

# Get different types of recommendations
user_id = 1216278

# 1. Collaborative Filtering Only
collab_recs = recommender.get_collaborative_recommendations(user_id, 5)
print("Collaborative Recommendations:")
for wine_id, score in collab_recs:
    wine_info = recommender.get_wine_info(wine_id)
    print(f"  {wine_info['WineName']} - {score:.2f}/5.0")

# 2. Content-Based Only
content_recs = recommender.get_content_recommendations(user_id, 5)
print("\nContent-Based Recommendations:")
for wine_id, score in content_recs:
    wine_info = recommender.get_wine_info(wine_id)
    print(f"  {wine_info['WineName']} - {score:.2f}/5.0")

# 3. Hybrid (Combined)
hybrid_recs = recommender.get_hybrid_recommendations(user_id, 5)
print("\nHybrid Recommendations:")
for wine_id, score in hybrid_recs:
    wine_info = recommender.get_wine_info(wine_id)
    print(f"  {wine_info['WineName']} - {score:.2f}/5.0")
```

### Understanding Scores

- **Scale**: 1.0 to 5.0 (same as wine ratings)
- **Meaning**: Predicted rating the user would give to this wine

## Running Tests

### Comprehensive Model Evaluation

Run the full test suite to evaluate model performance:

```bash
python3 hybrid_model_test.py
```

This will:
1. Load and filter data (users with ≥30 ratings)
2. Train or load the hybrid model
3. Evaluate on test users
4. Calculate RMSE and MAE metrics
5. Save results to a text file

### Expected Output

```
============================================================
HYBRID WINE RECOMMENDER MODEL EVALUATION
============================================================
=== LOADING AND FILTERING DATA ===
Memory usage before loading: 50.9% (7.5GB / 30.6GB)
Loading ratings data (sample size: 50000)...
Loaded 50000 ratings
...
=== EVALUATION RESULTS ===
Total predictions made: 481
Users with valid predictions: 12
Overall RMSE: 0.6080
Overall MAE: 0.4272
...
✓ Model successfully evaluated on 12 users
✓ Overall RMSE: 0.6080
✓ Overall MAE: 0.4272
✓ Results saved to file
```

## File Structure

```
├── README.md                           # This file
├── DEEPFM_USAGE.md                     # DeepFM usage guide
├── MODEL_COMPARISON.md                 # Tree vs Neural comparison
├── MODEL_RESULTS_COMPARISON.md         # Performance comparison results
├── requirements.txt                    # Python dependencies (with versions)
├── 
├── # Traditional Hybrid Models
├── hybrid_recommender.py               # Traditional hybrid recommender
├── hybrid_model_test.py                # Traditional model test
├── hybrid_model.pkl                    # Trained traditional model
├── 
├── # DeepFM Models (Recommended)
├── lightweight_deepfm_test.py          # Train tree-based model
├── deepfm_test.py                      # Test tree-based model
├── lightweight_deepfm_model.pkl        # Trained tree model
├── real_deepfm_recommender.py          # Train neural DeepFM model
├── test_real_deepfm.py                 # Test neural DeepFM model
├── real_deepfm_model.pkl               # Trained neural model
├── 
├── # Demos and Analysis
├── clear_recommender_demo.py           # Demo with explanations
├── 
├── # Data and Results
├── data/
│   ├── XWines_Full_21M_ratings.csv     # User ratings data
│   └── XWines_Full_100K_wines.csv      # Wine information
├── *_results_*.txt                     # Test results files
└── venv/                               # Virtual environment (if created)
```

## Quick Start

### Option 1: Tree-based DeepFM (Fast & Reliable)
```bash
# Train the tree model
python3 lightweight_deepfm_test.py

# Test the tree model
python3 deepfm_test.py --sample_size 100000 --min_ratings 20
```

### Option 2: Neural DeepFM (True Deep Learning)
```bash
# Train the neural model
python3 real_deepfm_recommender.py

# Test the neural model
python3 test_real_deepfm.py --sample_size 100000 --min_ratings 20
```

### Option 3: Traditional Hybrid Model
```bash
# Test the traditional model
python3 hybrid_model_test.py
```
