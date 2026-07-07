import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier

"""
Quantum Forest Classifier Module
Author: Senior Machine Learning Engineer
Description: A wrapper class that integrates QAOA-selected features (via binary mask)
             with a classical Random Forest for arrhythmia classification.
"""

class QuantumForestClassifier:
    def __init__(self, n_estimators=100, random_state=42):
        """
        Initializes the Quantum Forest Classifier.

        Args:
            n_estimators (int): Number of trees in the forest.
            random_state (int): Seed for reproducibility.
        """
        self.probs = None # Store probability outputs if needed
        self.feature_mask = None # Binary mask (1=selected, 0=ignored)
        self.selected_indices = None # Integer indices of selected features
        
        # Initialize standard Random Forest with class_weight='balanced' to handle imbalance
        self.rf_model = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight='balanced',
            random_state=random_state,
            n_jobs=-1 # Use all available cores
        )

    def set_mask(self, binary_mask):
        """
        Sets the feature selection mask from the QAOA optimizer.

        Args:
            binary_mask (array-like): Binary vector of shape (n_features,).
                                      Must sum to exactly 32.
        """
        mask = np.array(binary_mask, dtype=int)
        
        # Validation
        selected_count = np.sum(mask)
        if selected_count != 32:
            raise ValueError(f"Constraint Violation: Mask selects {selected_count} features, expected 32.")
            
        self.feature_mask = mask
        # Store indices for fast slicing
        self.selected_indices = np.where(mask == 1)[0]
        print(f"Feature Mask Set: {selected_count} features selected.")

    def _apply_mask(self, X_full):
        """
        Applies the stored feature mask to the input data.

        Args:
            X_full (array-like): (n_samples, 128) embedding matrix.

        Returns:
            X_reduced (array-like): (n_samples, 32) reduced feature matrix.
        """
        if self.feature_mask is None:
            raise RuntimeError("Feature Mask not set! Call set_mask() before training/prediction.")
            
        # Convert to numpy if it's a tensor (just in case)
        if hasattr(X_full, 'cpu'):
            X_full = X_full.detach().cpu().numpy()
        else:
            X_full = np.array(X_full)
            
        # Slice columns based on selected indices
        return X_full[:, self.selected_indices]

    def fit(self, X_full, y):
        """
        Trains the internal Random Forest on the masked features.

        Args:
            X_full (array-like): Raw embeddings (n_samples, 128).
            y (array-like): Labels (n_samples,).
        """
        if self.feature_mask is None:
            raise RuntimeError("Cannot fit: Feature Mask is missing.")

        # 1. Feature Selection
        X_selected = self._apply_mask(X_full)
        
        # 2. Train RF
        print(f"Training Quantum Forest on shape {X_selected.shape}...")
        self.rf_model.fit(X_selected, y)
        print("Model training complete.")

    def predict(self, X_full):
        """
        Predicts classes using the masked features.

        Args:
            X_full (array-like): Raw embeddings (n_samples, 128).

        Returns:
            preds (array-like): Predicted class labels.
        """
        # 1. Feature Selection
        X_selected = self._apply_mask(X_full)
        
        # 2. Inference
        return self.rf_model.predict(X_selected)

    def predict_proba(self, X_full):
        """
        Predicts probabilities for soft voting or analysis.
        """
        X_selected = self._apply_mask(X_full)
        return self.rf_model.predict_proba(X_selected)

    def save_model(self, path):
        """
        Saves the trained model and the specific feature mask used.
        """
        if self.rf_model is None or self.feature_mask is None:
            raise RuntimeError("Model or Mask is empty. Cannot save.")
            
        state = {
            'model': self.rf_model,
            'mask': self.feature_mask,
            'indices': self.selected_indices
        }
        joblib.dump(state, path)
        print(f"Model and Feature Mask saved to {path}")

    @classmethod
    def load_model(cls, path):
        """
        Loads a saved QuantumForestClassifier state.
        """
        state = joblib.load(path)
        
        # Re-instantiate
        instance = cls()
        instance.rf_model = state['model']
        instance.feature_mask = state['mask']
        instance.selected_indices = state['indices']
        print(f"Model loaded from {path} (Features: {len(instance.selected_indices)})")
        return instance

if __name__ == "__main__":
    # Test Block
    print("--- Testing QuantumForestClassifier ---")
    
    # 1. Create Dummy Data (Batch 100, 128 dims)
    X_dummy = np.random.rand(100, 128)
    y_dummy = np.random.randint(0, 3, size=100) # 3 classes
    
    # 2. Create Dummy Mask (Select first 32 features)
    mask = np.zeros(128)
    mask[:32] = 1
    
    # 3. Initialize & Train
    qfc = QuantumForestClassifier()
    qfc.set_mask(mask)
    qfc.fit(X_dummy, y_dummy)
    
    # 4. Predict
    preds = qfc.predict(X_dummy[:5])
    print(f"Predictions: {preds}")
    
    # 5. Save/Load Test
    save_path = "results/qfc_test_model.pkl"
    qfc.save_model(save_path)
    
    qfc_loaded = QuantumForestClassifier.load_model(save_path)
    preds_loaded = qfc_loaded.predict(X_dummy[:5])
    
    assert np.array_equal(preds, preds_loaded), "Save/Load mismatch!"
    print("✅ Test Passed: Classifier pipeline functional.")
