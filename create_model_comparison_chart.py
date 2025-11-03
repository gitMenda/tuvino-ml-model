import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def load_model_results(file_path):
    with open(file_path, 'r') as f:
        return json.load(f)

def extract_metrics(data, model_name):
    if 'cross_validation' in data:
        metrics = {
            'rmse': data['cross_validation']['mean_rmse'],
            'mae': data['cross_validation']['mean_mae'],
            'user_rmse': data['cross_validation']['mean_user_rmse'],
            'user_mae': data['cross_validation']['mean_user_mae']
        }
    elif 'test_metrics' in data:
        metrics = {
            'rmse': data['test_metrics']['rmse'],
            'mae': data['test_metrics']['mae'],
            'user_rmse': data['test_metrics']['user_rmse'],
            'user_mae': data['test_metrics']['user_mae']
        }
    else:
        raise ValueError(f"No metrics found in {model_name} results")
    
    return metrics

def create_comparison_chart(results_dir='results/tuned_models'):
    results_path = Path(results_dir)
    
    hybrid_deepfm_file = results_path / 'final_hybrid_deepfm_model_results_20251103_182651.json'
    two_tower_file = results_path / 'final_two_tower_model_results_20251102_133616.json'
    ncf_file = results_path / 'final_ncf_model_results_20251013_180732.json'
    
    hybrid_deepfm_data = load_model_results(hybrid_deepfm_file)
    two_tower_data = load_model_results(two_tower_file)
    ncf_data = load_model_results(ncf_file)
    
    hybrid_metrics = extract_metrics(hybrid_deepfm_data, 'Hybrid DeepFM')
    two_tower_metrics = extract_metrics(two_tower_data, 'Two Tower')
    ncf_metrics = extract_metrics(ncf_data, 'NCF')
    
    models = ['Hybrid DeepFM', 'Two Tower', 'NCF']
    
    rmse_values = [
        hybrid_metrics['rmse'],
        two_tower_metrics['rmse'],
        ncf_metrics['rmse']
    ]
    mae_values = [
        hybrid_metrics['mae'],
        two_tower_metrics['mae'],
        ncf_metrics['mae']
    ]
    user_rmse_values = [
        hybrid_metrics['user_rmse'],
        two_tower_metrics['user_rmse'],
        ncf_metrics['user_rmse']
    ]
    user_mae_values = [
        hybrid_metrics['user_mae'],
        two_tower_metrics['user_mae'],
        ncf_metrics['user_mae']
    ]
    
    x = np.arange(len(models))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    bars1 = ax.bar(x - 1.5*width, rmse_values, width, label='RMSE', alpha=0.8)
    bars2 = ax.bar(x - 0.5*width, mae_values, width, label='MAE', alpha=0.8)
    bars3 = ax.bar(x + 0.5*width, user_rmse_values, width, label='User RMSE', alpha=0.8)
    bars4 = ax.bar(x + 1.5*width, user_mae_values, width, label='User MAE', alpha=0.8)
    
    ax.set_xlabel('Models', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    def add_value_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom', fontsize=8)
    
    add_value_labels(bars1)
    add_value_labels(bars2)
    add_value_labels(bars3)
    add_value_labels(bars4)
    
    plt.tight_layout()
    
    output_path = Path('graphs') / 'model_metrics_comparison.png'
    output_path.parent.mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Chart saved to {output_path}")
    
    plt.close()

if __name__ == '__main__':
    create_comparison_chart()

