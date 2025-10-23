"""
Logistic Regression Model
"""

import time
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation.metrics import calculate_metrics, plot_confusion_matrix, plot_roc_curve, print_classification_report

def train_logistic_regression(X_train, y_train, X_test, y_test, model_name="Logistic_Regression"):
    """
    Train Logistic Regression model
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Testing features
        y_test: Testing labels
        model_name: Name for saving artifacts
    
    Returns:
        Dictionary containing model, metrics, and training time
    """
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    # Initialize model
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        n_jobs=-1,
        solver='lbfgs',
        class_weight='balanced'  # ← ADD THIS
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
