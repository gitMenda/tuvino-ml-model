#!/usr/bin/env python3
"""
Model Comparison Script
Compares all implemented recommender models
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

def load_model_results():
    """Load results from all model files."""
    results = {}
    
    # Load DeepFM Collaborative results
    deepfm_files = [f for f in os.listdir('results') if f.startswith('deepfm_cv_results_')]
    if deepfm_files:
        latest_deepfm = sorted(deepfm_files)[-1]
        with open(f'results/{latest_deepfm}', 'r') as f:
            content = f.read()
            rmse_line = [line for line in content.split('\n') if 'Mean RMSE:' in line][0]
            mae_line = [line for line in content.split('\n') if 'Mean MAE:' in line][0]
            rmse = float(rmse_line.split(':')[1].split('±')[0].strip())
            mae = float(mae_line.split(':')[1].split('±')[0].strip())
            results['DeepFM (Collaborative)'] = {'RMSE': rmse, 'MAE': mae}
    
    # Load Hybrid DeepFM results
    hybrid_files = [f for f in os.listdir('results') if f.startswith('hybrid_deepfm_cv_results_')]
    if hybrid_files:
        latest_hybrid = sorted(hybrid_files)[-1]
        with open(f'results/{latest_hybrid}', 'r') as f:
            content = f.read()
            rmse_line = [line for line in content.split('\n') if 'Mean RMSE:' in line][0]
            mae_line = [line for line in content.split('\n') if 'Mean MAE:' in line][0]
            rmse = float(rmse_line.split(':')[1].split('±')[0].strip())
            mae = float(mae_line.split(':')[1].split('±')[0].strip())
            results['Hybrid DeepFM'] = {'RMSE': rmse, 'MAE': mae}
    
    # Load NMF results
    nmf_files = [f for f in os.listdir('results') if f.startswith('nmf_cv_results_')]
    if nmf_files:
        latest_nmf = sorted(nmf_files)[-1]
        with open(f'results/{latest_nmf}', 'r') as f:
            content = f.read()
            rmse_line = [line for line in content.split('\n') if 'Mean RMSE:' in line][0]
            mae_line = [line for line in content.split('\n') if 'Mean MAE:' in line][0]
            rmse = float(rmse_line.split(':')[1].split('±')[0].strip())
            mae = float(mae_line.split(':')[1].split('±')[0].strip())
            results['NMF (Matrix Factorization)'] = {'RMSE': rmse, 'MAE': mae}
    
    # Load Baseline results
    baseline_files = [f for f in os.listdir('results') if f.startswith('baseline_cv_results_')]
    if baseline_files:
        latest_baseline = sorted(baseline_files)[-1]
        with open(f'results/{latest_baseline}', 'r') as f:
            content = f.read()
            rmse_line = [line for line in content.split('\n') if 'Mean RMSE:' in line][0]
            mae_line = [line for line in content.split('\n') if 'Mean MAE:' in line][0]
            rmse = float(rmse_line.split(':')[1].split('±')[0].strip())
            mae = float(mae_line.split(':')[1].split('±')[0].strip())
            results['Baseline (Cosine Similarity)'] = {'RMSE': rmse, 'MAE': mae}
    
    # Load NCF results
    ncf_files = [f for f in os.listdir('results') if f.startswith('ncf_cv_results_')]
    if ncf_files:
        latest_ncf = sorted(ncf_files)[-1]
        with open(f'results/{latest_ncf}', 'r') as f:
            content = f.read()
            rmse_line = [line for line in content.split('\n') if 'Mean RMSE:' in line][0]
            mae_line = [line for line in content.split('\n') if 'Mean MAE:' in line][0]
            rmse = float(rmse_line.split(':')[1].split('±')[0].strip())
            mae = float(mae_line.split(':')[1].split('±')[0].strip())
            results['NCF (Neural CF)'] = {'RMSE': rmse, 'MAE': mae}
    
    return results

def create_comparison_table(results):
    """Create a comparison table of all models."""
    if not results:
        print("No results found!")
        return
    
    # Create DataFrame
    df = pd.DataFrame(results).T
    df = df.sort_values('RMSE')
    
    # Add ranking
    df['RMSE_Rank'] = df['RMSE'].rank()
    df['MAE_Rank'] = df['MAE'].rank()
    
    return df

def print_detailed_comparison(df):
    """Print detailed comparison analysis."""
    print("=" * 80)
    print("RECOMMENDER SYSTEM MODEL COMPARISON")
    print("=" * 80)
    print(f"Dataset: XWines_Slim (150K ratings, 1K wines)")
    print(f"Evaluation: 5-fold Cross-Validation")
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    print("PERFORMANCE RANKINGS:")
    print("-" * 40)
    print(df[['RMSE', 'MAE', 'RMSE_Rank', 'MAE_Rank']].to_string())
    print()
    
    print("DETAILED ANALYSIS:")
    print("-" * 40)
    
    # Best performing model
    best_rmse = df.loc[df['RMSE_Rank'] == 1]
    best_mae = df.loc[df['MAE_Rank'] == 1]
    
    print(f"🥇 Best RMSE: {best_rmse.index[0]} ({best_rmse['RMSE'].iloc[0]:.4f})")
    print(f"🥇 Best MAE: {best_mae.index[0]} ({best_mae['MAE'].iloc[0]:.4f})")
    print()
    
    # Performance gaps
    best_rmse_score = df['RMSE'].min()
    best_mae_score = df['MAE'].min()
    
    print("PERFORMANCE GAPS (vs Best):")
    print("-" * 40)
    for model in df.index:
        rmse_gap = df.loc[model, 'RMSE'] - best_rmse_score
        mae_gap = df.loc[model, 'MAE'] - best_mae_score
        print(f"{model}:")
        print(f"  RMSE gap: +{rmse_gap:.4f} ({rmse_gap/best_rmse_score*100:.1f}% worse)")
        print(f"  MAE gap: +{mae_gap:.4f} ({mae_gap/best_mae_score*100:.1f}% worse)")
        print()
    
    # Model characteristics
    print("MODEL CHARACTERISTICS:")
    print("-" * 40)
    characteristics = {
        'DeepFM (Collaborative)': {
            'Type': 'Collaborative Filtering',
            'Features': 'User-Item interactions only',
            'Architecture': 'DeepFM (FM + DNN)',
            'Complexity': 'High',
            'Training Time': 'Medium'
        },
        'Hybrid DeepFM': {
            'Type': 'Hybrid (Collaborative + Content)',
            'Features': 'User-Item + Wine characteristics',
            'Architecture': 'DeepFM with content features',
            'Complexity': 'Very High',
            'Training Time': 'High'
        },
        'NMF (Matrix Factorization)': {
            'Type': 'Collaborative Filtering',
            'Features': 'User-Item interactions only',
            'Architecture': 'Non-negative Matrix Factorization',
            'Complexity': 'Medium',
            'Training Time': 'Low'
        },
        'NCF (Neural CF)': {
            'Type': 'Collaborative Filtering',
            'Features': 'User-Item interactions only',
            'Architecture': 'Neural Collaborative Filtering',
            'Complexity': 'High',
            'Training Time': 'Medium'
        },
        'Baseline (Cosine Similarity)': {
            'Type': 'Content-Based',
            'Features': 'Wine characteristics only',
            'Architecture': 'Cosine similarity',
            'Complexity': 'Low',
            'Training Time': 'Very Low'
        }
    }
    
    for model in df.index:
        if model in characteristics:
            char = characteristics[model]
            print(f"{model}:")
            for key, value in char.items():
                print(f"  {key}: {value}")
            print()

def save_comparison_report(df):
    """Save comparison report to file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"results/model_comparison_report_{timestamp}.txt"
    
    with open(filename, 'w') as f:
        f.write("RECOMMENDER SYSTEM MODEL COMPARISON REPORT\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Dataset: XWines_Slim (150K ratings, 1K wines)\n")
        f.write(f"Evaluation: 5-fold Cross-Validation\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("PERFORMANCE RESULTS:\n")
        f.write("-" * 30 + "\n")
        f.write(df.to_string())
        f.write("\n\n")
        
        f.write("KEY INSIGHTS:\n")
        f.write("-" * 30 + "\n")
        
        best_rmse_model = df.loc[df['RMSE_Rank'] == 1].index[0]
        best_mae_model = df.loc[df['MAE_Rank'] == 1].index[0]
        
        f.write(f"• Best RMSE: {best_rmse_model} ({df.loc[best_rmse_model, 'RMSE']:.4f})\n")
        f.write(f"• Best MAE: {best_mae_model} ({df.loc[best_mae_model, 'MAE']:.4f})\n")
        
        # Performance improvement analysis
        worst_rmse = df['RMSE'].max()
        best_rmse = df['RMSE'].min()
        rmse_improvement = (worst_rmse - best_rmse) / worst_rmse * 100
        
        worst_mae = df['MAE'].max()
        best_mae = df['MAE'].min()
        mae_improvement = (worst_mae - best_mae) / worst_mae * 100
        
        f.write(f"• RMSE improvement: {rmse_improvement:.1f}% (best vs worst)\n")
        f.write(f"• MAE improvement: {mae_improvement:.1f}% (best vs worst)\n")
        
        f.write(f"\n• Total models compared: {len(df)}\n")
        f.write(f"• Performance range (RMSE): {best_rmse:.4f} - {worst_rmse:.4f}\n")
        f.write(f"• Performance range (MAE): {best_mae:.4f} - {worst_mae:.4f}\n")
    
    print(f"Comparison report saved to {filename}")

def main():
    """Main function to run model comparison."""
    print("Loading model results...")
    results = load_model_results()
    
    if not results:
        print("No model results found!")
        return
    
    print("Creating comparison table...")
    df = create_comparison_table(results)
    
    print_detailed_comparison(df)
    save_comparison_report(df)
    
    return df

if __name__ == "__main__":
    df = main()
