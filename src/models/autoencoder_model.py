"""
Autoencoder Model for Anomaly Detection (Unsupervised)
"""

import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation.metrics import calculate_metrics, plot_confusion_matrix, plot_roc_curve, print_classification_report

def build_autoencoder(input_dim):
    """
    Build autoencoder architecture
    
    Args:
        input_dim: Number of input features
    
    Returns:
        Compiled autoencoder model
    """
    # Encoder
    encoder_input = layers.Input(shape=(input_dim,))
    encoded = layers.Dense(64, activation='relu')(encoder_input)
    encoded = layers.Dense(32, activation='relu')(encoded)
    encoded = layers.Dense(16, activation='relu')(encoded)
    
    # Decoder
    decoded = layers.Dense(32, activation='relu')(encoded)
    decoded = layers.Dense(64, activation='relu')(decoded)
    decoder_output = layers.Dense(input_dim, activation='sigmoid')(decoded)
    
    # Autoencoder model
    autoencoder = keras.Model(encoder_input, decoder_output)
    autoencoder.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    return autoencoder

def train_autoencoder(X_train, y_train, X_test, y_test, model_name="Autoencoder"):
    """
    Train Autoencoder model
    
    Note: Autoencoder is unsupervised, so we train only on normal data
    """
    print(f"\n{'='*60}")
    print(f"Training {model_name} (Unsupervised)")
    print(f"{'='*60}")
    
    # Filter only normal traffic for training (label = 0)
    X_train_normal = X_train[y_train == 0]
    print(f"Training on {len(X_train_normal)} normal samples")
    
    # Build model
    input_dim = X_train.shape[1]
    model = build_autoencoder(input_dim)
    
    print("\nModel Architecture:")
    model.summary()
    
    # Train model
    print("\nTraining started...")
    start_time = time.time()
    history = model.fit(
        X_train_normal, X_train_normal,
        epochs=50,
        batch_size=256,
        validation_split=0.1,
        verbose=1,
        shuffle=True
    )
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")
    
    # Calculate reconstruction error on training data to set threshold
    print("\nCalculating reconstruction threshold...")
    train_reconstructions = model.predict(X_train_normal)
    train_mse = np.mean(np.square(X_train_normal - train_reconstructions), axis=1)
    threshold = np.percentile(train_mse, 95)  # 95th percentile
    print(f"Threshold set at: {threshold:.6f}")
    
    # Make predictions on test set
    print("\nMaking predictions...")
    start_time = time.time()
    test_reconstructions = model.predict(X_test)
    test_mse = np.mean(np.square(X_test - test_reconstructions), axis=1)
    
    # Classify: reconstruction error > threshold = anomaly (1)
    y_pred = (test_mse > threshold).astype(int)
    y_pred_proba = test_mse / test_mse.max()  # Normalize for probability-like scores
    testing_time = time.time() - start_time
    print(f"Prediction completed in {testing_time:.2f} seconds")
    
    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
    metrics['training_time'] = training_time
    metrics['testing_time'] = testing_time
    metrics['model_name'] = model_name
    metrics['threshold'] = float(threshold)
    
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
    model_path = f"results/model_artifacts/{model_name}.h5"
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    
    # Save threshold
    threshold_path = f"results/model_artifacts/{model_name}_threshold.pkl"
    joblib.dump(threshold, threshold_path)
    
    print(f"\nModel saved: {model_path}")
    print(f"Threshold saved: {threshold_path}")
    
    return {
        'model': model,
        'metrics': metrics,
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'threshold': threshold
    }
