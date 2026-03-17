import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# --- Constants matching Luna16.ipynb ---
IMG_SIZE = (256, 256)
HU_WINDOW_CENTER = -600
HU_WINDOW_WIDTH = 1500

class PredictionEngine:
    def __init__(self, model_path):
        """Initialize and load the Keras 3 model."""
        self.model_path = model_path
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")
            
        print(f"Loading LUNA16 model from {model_path}...")
        # Keras 3 handles .keras format by default
        self.model = load_model(model_path, compile=False)
        print("Model loaded successfully.")

    def preprocess(self, image_array):
        """
        Apply HU windowing and resizing as per LUNA16 notebook specs.
        """
        # HU Windowing
        img = image_array.astype(np.float32)
        lower = HU_WINDOW_CENTER - HU_WINDOW_WIDTH / 2.0
        upper = HU_WINDOW_CENTER + HU_WINDOW_WIDTH / 2.0
        img = np.clip(img, lower, upper)
        img = (img - lower) / (HU_WINDOW_WIDTH) # Normalize to [0, 1]

        # Resize
        img_resized = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
        
        # Convert to 3-channel RGB for the CNN (expected input shape: 256, 256, 3)
        img_rgb = np.stack([img_resized] * 3, axis=-1).astype(np.float32)
        
        # Add batch dimension (1, 256, 256, 3)
        return np.expand_dims(img_rgb, axis=0)

    def predict(self, image_array):
        """
        Run inference on a single slice.
        Returns: (classification_result, segmentation_mask)
        """
        X = self.preprocess(image_array)
        
        # Model has two outputs: [class_output, seg_output]
        preds = self.model.predict(X, verbose=0)
        
        # Unpack outputs
        cls_proba = preds[0][0] # (NUM_CLASSES,) -> [Benign_prob, Nodule_prob]
        seg_mask = preds[1][0]  # (256, 256, 1)
        
        return cls_proba, seg_mask

    def get_bounding_boxes(self, mask, threshold=0.5):
        """
        Extract bounding boxes from the semantic segmentation mask.
        Returns: List of [x, y, w, h]
        """
        binary_mask = (mask > threshold).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        bboxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            # Filter out tiny noise (less than 3x3 pixels)
            if w > 2 and h > 2:
                bboxes.append([x, y, w, h])
        
        return bboxes
