#!/usr/bin/env python3
"""
Create visual summary of model comparison results
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def create_performance_chart():
    """Create a bar chart comparing model performance."""
    
    # Model results
    models = ['NCF (Neural CF)', 'Hybrid DeepFM', 'DeepFM (Collaborative)', 'Baseline (Cosine)', 'NMF (Matrix Fact.)']
    rmse_scores = [0.4782, 0.5711, 0.5720, 1.3368, 2.7589]
    mae_scores = [0.3500, 0.4222, 0.4283, 1.1734, 2.2713]
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # RMSE comparison
    bars1 = ax1.bar(models, rmse_scores, color=['#FF1493', '#2E8B57', '#4169E1', '#FF6347', '#FFD700'])
    ax1.set_title('RMSE Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylabel('RMSE', fontsize=12)
    ax1.set_ylim(0, 3.0)
    
    # Add value labels on bars
    for bar, score in zip(bars1, rmse_scores):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                f'{score:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Rotate x-axis labels
    ax1.tick_params(axis='x', rotation=45)
    
    # MAE comparison
    bars2 = ax2.bar(models, mae_scores, color=['#FF1493', '#2E8B57', '#4169E1', '#FF6347', '#FFD700'])
    ax2.set_title('MAE Comparison', fontsize=14, fontweight='bold')
    ax2.set_ylabel('MAE', fontsize=12)
    ax2.set_ylim(0, 2.5)
    
    # Add value labels on bars
    for bar, score in zip(bars2, mae_scores):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                f'{score:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Rotate x-axis labels
    ax2.tick_params(axis='x', rotation=45)
    
    # Add overall title
    fig.suptitle('Recommender System Model Performance Comparison\nXWines_Slim Dataset (5-fold CV)', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('results/model_performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig('results/model_performance_comparison.pdf', bbox_inches='tight')
    
    print("Performance charts saved to:")
    print("- results/model_performance_comparison.png")
    print("- results/model_performance_comparison.pdf")
    
    return fig

def create_model_type_chart():
    """Create a chart showing model types and performance."""
    
    # Model data
    model_data = {
        'Model': ['NCF (Neural CF)', 'Hybrid DeepFM', 'DeepFM (Collaborative)', 'Baseline (Cosine)', 'NMF (Matrix Fact.)'],
        'Type': ['Collaborative', 'Hybrid', 'Collaborative', 'Content-Based', 'Collaborative'],
        'RMSE': [0.4782, 0.5711, 0.5720, 1.3368, 2.7589],
        'MAE': [0.3500, 0.4222, 0.4283, 1.1734, 2.2713],
        'Complexity': ['High', 'Very High', 'High', 'Low', 'Medium']
    }
    
    df = pd.DataFrame(model_data)
    
    # Create scatter plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Color map for model types
    colors = {'Hybrid': '#2E8B57', 'Collaborative': '#4169E1', 'Content-Based': '#FF6347'}
    
    for model_type in df['Type'].unique():
        subset = df[df['Type'] == model_type]
        ax.scatter(subset['RMSE'], subset['MAE'], 
                  c=colors[model_type], s=200, alpha=0.7, 
                  label=f'{model_type} Filtering', edgecolors='black', linewidth=1)
    
    # Add model labels
    for i, row in df.iterrows():
        ax.annotate(row['Model'], (row['RMSE'], row['MAE']), 
                   xytext=(5, 5), textcoords='offset points', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('RMSE', fontsize=12)
    ax.set_ylabel('MAE', fontsize=12)
    ax.set_title('Model Performance by Type\n(Lower is Better)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Invert axes for better visualization (lower is better)
    ax.set_xlim(0.5, 3.0)
    ax.set_ylim(0.3, 2.5)
    
    plt.tight_layout()
    plt.savefig('results/model_type_performance.png', dpi=300, bbox_inches='tight')
    plt.savefig('results/model_type_performance.pdf', bbox_inches='tight')
    
    print("Model type chart saved to:")
    print("- results/model_type_performance.png")
    print("- results/model_type_performance.pdf")
    
    return fig

def main():
    """Create all summary charts."""
    print("Creating model comparison charts...")
    
    # Create performance comparison chart
    fig1 = create_performance_chart()
    
    # Create model type chart
    fig2 = create_model_type_chart()
    
    print("\nCharts created successfully!")
    print("\nKey Insights:")
    print("1. NCF (Neural CF) performs best (RMSE: 0.4782, MAE: 0.3500)")
    print("2. Hybrid DeepFM is second (RMSE: 0.5711, MAE: 0.4222)")
    print("3. DeepFM Collaborative is third (RMSE: 0.5720, MAE: 0.4283)")
    print("4. Content-based baseline performs poorly (RMSE: 1.3368, MAE: 1.1734)")
    print("5. NMF Matrix Factorization performs worst (RMSE: 2.7589, MAE: 2.2713)")
    print("6. Neural Collaborative Filtering shows superior performance with user-item interactions only")

if __name__ == "__main__":
    main()
