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
        self.model = load_model(model_path, compile=False)
        print("Model loaded successfully.")

    def preprocess(self, image_array):
        """
        Apply HU windowing and resizing as per LUNA16 notebook specs.
        """
        img = image_array.astype(np.float32)
        lower = HU_WINDOW_CENTER - HU_WINDOW_WIDTH / 2.0
        upper = HU_WINDOW_CENTER + HU_WINDOW_WIDTH / 2.0
        img = np.clip(img, lower, upper)
        img = (img - lower) / HU_WINDOW_WIDTH  # Normalize to [0, 1]

        img_resized = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_LINEAR)

        # 3-channel RGB → (1, 256, 256, 3)
        img_rgb = np.stack([img_resized] * 3, axis=-1).astype(np.float32)
        return np.expand_dims(img_rgb, axis=0)

    def predict(self, image_array):
        """
        Run inference on a single slice.
        Returns: (cls_proba, seg_mask)
            cls_proba : (NUM_CLASSES,) → [Benign_prob, Nodule_prob]
            seg_mask  : (256, 256, 1)
        """
        X = self.preprocess(image_array)
        preds = self.model.predict(X, verbose=0)
        cls_proba = preds[0][0]
        seg_mask = preds[1][0]
        return cls_proba, seg_mask

    def get_bounding_boxes(self, mask, threshold=0.5):
        """
        Extract bounding boxes from the semantic segmentation mask.
        Returns: list of [x, y, w, h]
        """
        binary_mask = (mask > threshold).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bboxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w > 2 and h > 2:
                bboxes.append([x, y, w, h])
        return bboxes

    # ------------------------------------------------------------------
    # Grad-CAM helpers  (matching Luna16_result.ipynb exactly)
    # ------------------------------------------------------------------

    def _find_target_conv_layer(self):
        """
        Dynamically pick the last Conv2D at bottleneck spatial resolution
        (IMG_SIZE // 8  ≈ 32×32 for 256-input with 3 MaxPool stages).
        Falls back to highest-filter Conv2D, then last Conv2D in the model.
        """
        target = None

        # Strategy 1: last Conv2D whose output height == IMG_SIZE[0] // 8
        for layer in self.model.layers:
            if isinstance(layer, tf.keras.layers.Conv2D):
                try:
                    out_shape = layer.output.shape
                except Exception:
                    continue
                if out_shape[1] == IMG_SIZE[0] // 8:
                    target = layer.name

        # Strategy 2: Conv2D with most filters (= bottleneck)
        if target is None:
            max_filters = 0
            for layer in self.model.layers:
                if isinstance(layer, tf.keras.layers.Conv2D):
                    f = layer.filters
                    if f >= max_filters:
                        max_filters = f
                        target = layer.name

        # Strategy 3: last Conv2D in any position
        if target is None:
            for layer in reversed(self.model.layers):
                if isinstance(layer, tf.keras.layers.Conv2D):
                    target = layer.name
                    break

        return target

    def compute_gradcam(self, image_array, pred_index=None):
        """
        Compute a Grad-CAM heatmap for one CT slice.
        Mirrors make_gradcam_heatmap() from Luna16_result.ipynb.

        Args:
            image_array : raw 2-D CT slice (H, W)
            pred_index  : class to explain (None → argmax of prediction)

        Returns:
            heatmap    : (256, 256) float32 in [0, 1]
            pred_index : int
            pred_prob  : float
        """
        X = self.preprocess(image_array)          # (1, 256, 256, 3)
        img_tensor = tf.cast(X, tf.float32)

        last_conv = self._find_target_conv_layer()

        # Sub-model: target conv activations + classification head
        grad_model = tf.keras.models.Model(
            inputs=self.model.inputs,
            outputs=[
                self.model.get_layer(last_conv).output,
                self.model.get_layer('class_output').output,
            ]
        )

        with tf.GradientTape() as tape:
            tape.watch(img_tensor)
            conv_outputs, predictions = grad_model(img_tensor, training=False)

            if pred_index is None:
                pred_index = int(tf.argmax(predictions[0]))
            pred_prob = float(predictions[0][pred_index])

            class_channel = predictions[:, pred_index]

        grads = tape.gradient(class_channel, conv_outputs)    # (1, h, w, C)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # (C,)

        conv_out = conv_outputs[0]                             # (h, w, C)
        heatmap = conv_out @ pooled_grads[..., tf.newaxis]    # (h, w, 1)
        heatmap = tf.squeeze(heatmap)                          # (h, w)

        # ReLU + normalize to [0, 1] — exactly as in make_gradcam_heatmap()
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

        # Return at native conv spatial resolution (e.g. 32×32 for conv2d_7).
        # overlay_gradcam() will upscale to the image size, matching the notebook.
        return heatmap.numpy(), pred_index, pred_prob

    @staticmethod
    def overlay_gradcam(img_float32, heatmap, alpha=0.45, colormap=cv2.COLORMAP_JET):
        """
        Blend a Grad-CAM heatmap over the original image.

        Args:
            img_float32 : (H, W, 3) float32 in [0, 1]
            heatmap     : (H, W) float32 in [0, 1]
        Returns:
            (H, W, 3) uint8 blended image
        """
        heatmap_up = cv2.resize(heatmap, (img_float32.shape[1], img_float32.shape[0]))
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_up), colormap)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        img_uint8 = np.uint8(255 * img_float32)
        if img_uint8.ndim == 2 or img_uint8.shape[-1] == 1:
            img_uint8 = np.stack([img_uint8.squeeze()] * 3, axis=-1)

        return cv2.addWeighted(heatmap_color, alpha, img_uint8, 1 - alpha, 0)

    @staticmethod
    def get_gradcam_bboxes(heatmap, threshold=0.65):
        """
        Extract bounding boxes from hottest Grad-CAM regions.
        Mirrors get_gradcam_bboxes() from Luna16_result.ipynb.

        Returns: list of (x, y, w, h) in heatmap pixel coordinates
        """
        heatmap_uint8 = np.uint8(255 * heatmap)
        thresh_val = int(255 * threshold)
        _, binary_map = cv2.threshold(heatmap_uint8, thresh_val, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bboxes = []
        for cnt in contours:
            # NOTE: heatmap is at native conv resolution (e.g. 32×32).
            # At that scale, contourArea > 50 is far too large (50/32² = ~5% of the image).
            # Use > 1 to keep any meaningful attention region, matching the notebook's intent.
            if cv2.contourArea(cnt) > 1:
                x, y, w, h = cv2.boundingRect(cnt)
                bboxes.append((x, y, w, h))
        return bboxes
