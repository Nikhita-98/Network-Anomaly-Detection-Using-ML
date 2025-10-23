"""
Main script to train all models and compare results
"""

import os
import sys
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append('src')

from utils.data_loader import UNSWNB15DataLoader, load_preprocessed_data
from models.logistic_regression_model import train_logistic_regression
from models.decision_tree_model import train_decision_tree
from models.random_forest_model import train_random_forest
from models.xgboost_model import train_xgboost
from models.lightgbm_model import train_lightgbm
from models.catboost_model import train_catboost
from models.svm_model import train_svm
from models.knn_model import train_knn
from models.naive_bayes_model import train_naive_bayes
from models.mlp_model import train_mlp
from models.autoencoder_model import train_autoencoder

def preprocess_data():
    """Step 1: Load and preprocess data"""
    print("\n" + "="*70)
    print("STEP 1: DATA PREPROCESSING")
    print("="*70)
    
    # Initialize data loader
    loader = UNSWNB15DataLoader(
        train_path='data/raw/UNSW_NB15_training-set.csv',
        test_path='data/raw/UNSW_NB15_testing-set.csv'
    )
    
    # Load and preprocess
    loader.load_data()
    X_train, X_test, y_train, y_test = loader.preprocess_data()
    
    return X_train, X_test, y_train, y_test

def train_all_models(X_train, y_train, X_test, y_test):
    """Step 2: Train all models"""
    print("\n" + "="*70)
    print("STEP 2: HANDLING CLASS IMBALANCE & TRAINING ALL MODELS")
    print("="*70)
    
    # Handle class imbalance
    from src.utils.data_loader import UNSWNB15DataLoader
    loader = UNSWNB15DataLoader('dummy', 'dummy')
    X_train_balanced, y_train_balanced = loader.handle_class_imbalance(X_train, y_train)
    
    results = []


    # 1. Logistic Regression
    print("\n[1/10] Logistic Regression")
    lr_result = train_logistic_regression(X_train_balanced, y_train_balanced, X_test, y_test)
    results.append(lr_result['metrics'])
    
    # 2. Decision Tree
    print("\n[2/10] Decision Tree")
    dt_result = train_decision_tree(X_train, y_train, X_test, y_test)
    results.append(dt_result['metrics'])
    
    # 3. Random Forest
    print("\n[3/10] Random Forest")
    rf_result = train_random_forest(X_train, y_train, X_test, y_test)
    results.append(rf_result['metrics'])
    
    # 4. XGBoost
    print("\n[4/10] XGBoost")
    xgb_result = train_xgboost(X_train, y_train, X_test, y_test)
    results.append(xgb_result['metrics'])
    
    # 5. LightGBM
    print("\n[5/10] LightGBM")
    lgb_result = train_lightgbm(X_train, y_train, X_test, y_test)
    results.append(lgb_result['metrics'])
    
    # 6. CatBoost
    print("\n[6/10] CatBoost")
    cb_result = train_catboost(X_train, y_train, X_test, y_test)
    results.append(cb_result['metrics'])
    
    # 7. SVM (can be slow on large datasets)
    print("\n[7/10] Support Vector Machine")
    print("WARNING: SVM can be very slow on large datasets!")
    # Uncomment the next two lines if you want to train SVM
    # svm_result = train_svm(X_train, y_train, X_test, y_test)
    # results.append(svm_result['metrics'])
    
    # 8. k-NN
    print("\n[8/10] k-Nearest Neighbors")
    knn_result = train_knn(X_train, y_train, X_test, y_test)
    results.append(knn_result['metrics'])
    
    # 9. Naive Bayes
    print("\n[9/10] Naive Bayes")
    nb_result = train_naive_bayes(X_train, y_train, X_test, y_test)
    results.append(nb_result['metrics'])
    
    # 10. MLP
    print("\n[10/10] Multilayer Perceptron")
    mlp_result = train_mlp(X_train, y_train, X_test, y_test)
    results.append(mlp_result['metrics'])
    
    # 11. Autoencoder (Bonus - Unsupervised)
    print("\n[BONUS] Autoencoder (Unsupervised)")
    ae_result = train_autoencoder(X_train, y_train, X_test, y_test)
    results.append(ae_result['metrics'])
    
    return results

def compare_results(results):
    """Step 3: Compare all model results"""
    print("\n" + "="*70)
    print("STEP 3: MODEL COMPARISON")
    print("="*70)
    
    # Create DataFrame
    df_results = pd.DataFrame(results)
    
    # Select key metrics
    comparison_cols = ['model_name', 'accuracy', 'precision', 'recall', 
                      'f1_score', 'roc_auc', 'training_time', 'testing_time']
    df_comparison = df_results[comparison_cols].copy()
    
    # Sort by F1-score (best for imbalanced datasets)
    df_comparison = df_comparison.sort_values('f1_score', ascending=False)
    
    print("\n" + "="*70)
    print("MODEL COMPARISON TABLE (Sorted by F1-Score)")
    print("="*70)
    print(df_comparison.to_string(index=False))
    
    # Save to CSV
    output_path = 'results/metrics/model_comparison.csv'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_comparison.to_csv(output_path, index=False)
    print(f"\nComparison saved to: {output_path}")
    
    # Find best model
    best_model = df_comparison.iloc[0]
    print("\n" + "="*70)
    print("BEST MODEL RECOMMENDATION")
    print("="*70)
    print(f"Model: {best_model['model_name']}")
    print(f"F1-Score: {best_model['f1_score']:.4f}")
    print(f"Accuracy: {best_model['accuracy']:.4f}")
    print(f"Recall: {best_model['recall']:.4f}")
    print(f"Precision: {best_model['precision']:.4f}")
    if best_model['roc_auc']:
        print(f"ROC-AUC: {best_model['roc_auc']:.4f}")
    print(f"Training Time: {best_model['training_time']:.2f}s")
    print(f"Testing Time: {best_model['testing_time']:.2f}s")
    
    return df_comparison, best_model

def main():
    """Main execution function"""
    print("\n" + "="*70)
    print("NETWORK ANOMALY DETECTION - ML MODELS COMPARISON")
    print("UNSW-NB15 Dataset")
    print("="*70)
    
    # Check if preprocessed data exists
    if os.path.exists('data/processed/X_train.csv'):
        print("\nPreprocessed data found. Loading...")
        X_train, X_test, y_train, y_test = load_preprocessed_data()
    else:
        print("\nPreprocessed data not found. Starting preprocessing...")
        X_train, X_test, y_train, y_test = preprocess_data()
    
    # Train all models
    results = train_all_models(X_train, y_train, X_test, y_test)
    
    # Compare results
    comparison_df, best_model = compare_results(results)
    
    print("\n" + "="*70)
    print("ALL TASKS COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nNext Steps:")
    print("1. Check 'results/confusion_matrices/' for confusion matrix plots")
    print("2. Check 'results/roc_curves/' for ROC curve plots")
    print("3. Check 'results/metrics/model_comparison.csv' for detailed comparison")
    print("4. Use the best model for real-time detection")
    print(f"5. Best model saved at: results/model_artifacts/{best_model['model_name']}.pkl")

if __name__ == "__main__":
    main()
