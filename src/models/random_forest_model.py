"""
Random Forest Model
"""

import time
import joblib
from sklearn.ensemble import RandomForestClassifier
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation.metrics import calculate_metrics, plot_confusion_matrix, plot_roc_curve, print_classification_report

def train_random_forest(X_train, y_train, X_test, y_test, model_name="Random_Forest"):
    """
    Train Random Forest model
    """
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    # Initialize model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
        verbose=1,
        class_weight='balanced'
    )
    
    # Train model
    print("Training started...")
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")
    
    # Make predictions
    print("Making predictions...")
    start_time = time.time()
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    testing_time = time.time() - start_time
    print(f"Prediction completed in {testing_time:.2f} seconds")
    
    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
    metrics['training_time'] = training_time
    metrics['testing_time'] = testing_time
    metrics['model_name'] = model_name
    
    # Print results
    print(f"\nResults:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1_score']:.4f}")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}" if metrics['roc_auc'] else "  ROC-AUC:   N/A")
    
    # Print classification report
    print_classification_report(y_test, y_pred, model_name)
    
    # Save visualizations
    cm_path = f"results/confusion_matrices/{model_name}_cm.png"
    roc_path = f"results/roc_curves/{model_name}_roc.png"
    
    plot_confusion_matrix(y_test, y_pred, model_name, cm_path)
    plot_roc_curve(y_test, y_pred_proba, model_name, roc_path)
    
    # Save model
    model_path = f"results/model_artifacts/{model_name}.pkl"
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"\nModel saved: {model_path}")
    
    return {
        'model': model,
        'metrics': metrics,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }
