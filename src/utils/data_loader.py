"""
Data loading and preprocessing utilities for UNSW-NB15 dataset
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os

class UNSWNB15DataLoader:
    def __init__(self, train_path, test_path):
        """
        Initialize data loader with paths to training and testing data
        
        Args:
            train_path: Path to training CSV file
            test_path: Path to testing CSV file
        """
        self.train_path = train_path
        self.test_path = test_path
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_data(self):
        """Load raw training and testing data"""
        print("Loading data...")
        self.train_df = pd.read_csv(self.train_path)
        self.test_df = pd.read_csv(self.test_path)
        print(f"Training data shape: {self.train_df.shape}")
        print(f"Testing data shape: {self.test_df.shape}")
        return self.train_df, self.test_df
    
    def preprocess_data(self, save_path='data/processed/'):
        """
        Complete preprocessing pipeline:
        - Handle missing values
        - Encode categorical variables
        - Normalize numerical features
        - Separate features and labels
        """
        print("\n" + "="*50)
        print("Starting data preprocessing...")
        print("="*50)
        
        # Combine train and test for consistent preprocessing
        train_df = self.train_df.copy()
        test_df = self.test_df.copy()
        
        # Mark datasets
        train_df['dataset'] = 'train'
        test_df['dataset'] = 'test'
        combined_df = pd.concat([train_df, test_df], axis=0)
        
        print(f"\nCombined data shape: {combined_df.shape}")
        print(f"Columns: {list(combined_df.columns)}")
        
        # Handle missing values
        print("\nHandling missing values...")
        missing_before = combined_df.isnull().sum().sum()
        combined_df = combined_df.fillna(combined_df.median(numeric_only=True))
        combined_df = combined_df.fillna('missing')
        missing_after = combined_df.isnull().sum().sum()
        print(f"Missing values before: {missing_before}")
        print(f"Missing values after: {missing_after}")
        
        # Identify categorical and numerical columns
        # Adjust these column names based on actual UNSW-NB15 columns
        categorical_cols = combined_df.select_dtypes(include=['object']).columns.tolist()
        if 'label' in categorical_cols:
            categorical_cols.remove('label')
        if 'attack_cat' in categorical_cols:
            categorical_cols.remove('attack_cat')
        if 'dataset' in categorical_cols:
            categorical_cols.remove('dataset')
            
        print(f"\nCategorical columns to encode: {categorical_cols}")
        
        # Encode categorical variables
        print("\nEncoding categorical variables...")
        for col in categorical_cols:
            if col in combined_df.columns:
                le = LabelEncoder()
                combined_df[col] = le.fit_transform(combined_df[col].astype(str))
                self.label_encoders[col] = le
        
        # Separate features and target
        # UNSW-NB15 uses 'label' column: 0 = normal, 1 = attack
        if 'label' in combined_df.columns:
            y = combined_df['label']
            X = combined_df.drop(['label', 'dataset'], axis=1, errors='ignore')
            if 'attack_cat' in X.columns:
                X = X.drop('attack_cat', axis=1)
        else:
            raise ValueError("Label column not found in dataset!")
        
        # Remove any remaining non-numeric columns
        X = X.select_dtypes(include=[np.number])
        
        print(f"\nFeatures shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        print(f"Target distribution:\n{y.value_counts()}")
        
        # Normalize features
        print("\nNormalizing features...")
        X_normalized = self.scaler.fit_transform(X)
        X = pd.DataFrame(X_normalized, columns=X.columns, index=X.index)
        
        # Split back into train and test
        train_indices = combined_df['dataset'] == 'train'
        test_indices = combined_df['dataset'] == 'test'
        
        X_train = X[train_indices]
        y_train = y[train_indices]
        X_test = X[test_indices]
        y_test = y[test_indices]
        
        print(f"\nFinal training set: {X_train.shape}")
        print(f"Final testing set: {X_test.shape}")
        
        # Save preprocessed data
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        
        print(f"\nSaving preprocessed data to {save_path}...")
        X_train.to_csv(os.path.join(save_path, 'X_train.csv'), index=False)
        X_test.to_csv(os.path.join(save_path, 'X_test.csv'), index=False)
        y_train.to_csv(os.path.join(save_path, 'y_train.csv'), index=False)
        y_test.to_csv(os.path.join(save_path, 'y_test.csv'), index=False)
        
        # Save scaler and encoders
        joblib.dump(self.scaler, os.path.join(save_path, 'scaler.pkl'))
        joblib.dump(self.label_encoders, os.path.join(save_path, 'label_encoders.pkl'))
        
        print("\n" + "="*50)
        print("Preprocessing completed successfully!")
        print("="*50)
        
        return X_train, X_test, y_train, y_test
    
    def handle_class_imbalance(self, X_train, y_train):
        """
        Handle class imbalance using SMOTE
        """
        from imblearn.over_sampling import SMOTE
        
        print("\n" + "="*50)
        print("Handling Class Imbalance with SMOTE")
        print("="*50)
        
        print(f"\nBefore SMOTE:")
        print(f"  Normal (0): {sum(y_train == 0):,}")
        print(f"  Attack (1): {sum(y_train == 1):,}")
        
        # Apply SMOTE
        smote = SMOTE(random_state=42)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
        
        print(f"\nAfter SMOTE:")
        print(f"  Normal (0): {sum(y_train_balanced == 0):,}")
        print(f"  Attack (1): {sum(y_train_balanced == 1):,}")
        print("="*50)
        
        return X_train_balanced, y_train_balanced


def load_preprocessed_data(data_path='data/processed/'):
    """
    Load already preprocessed data
    
    Args:
        data_path: Path to preprocessed data folder
    
    Returns:
        X_train, X_test, y_train, y_test
    """
    print("Loading preprocessed data...")
    X_train = pd.read_csv(os.path.join(data_path, 'X_train.csv'))
    X_test = pd.read_csv(os.path.join(data_path, 'X_test.csv'))
    y_train = pd.read_csv(os.path.join(data_path, 'y_train.csv')).values.ravel()
    y_test = pd.read_csv(os.path.join(data_path, 'y_test.csv')).values.ravel()
    
    print(f"Training set: {X_train.shape}")
    print(f"Testing set: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test
