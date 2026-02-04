import tensorflow as tf
import matplotlib.pyplot as plt
import time
import cv2
import os
import zipfile
import numpy as np
from tensorflow import keras
from scipy.signal import convolve2d
from skimage.morphology import skeletonize
from skimage.feature import graycomatrix, graycoprops
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_curve,f1_score, roc_auc_score, confusion_matrix
from random import choice
from tensorflow.keras import layers, callbacks

def configure_gpu():
    print("\n" + "="*70)
    print("GPU CONFIGURATION")
    print("="*70)

    # Check if GPU is available
    gpus = tf.config.list_physical_devices('GPU')

    if gpus:
        try:
            print(f"-Found {len(gpus)} GPU(s):")
            for i, gpu in enumerate(gpus):
                print(f"  GPU {i}: {gpu}")

            # Enable memory growth to avoid allocating all GPU memory at once
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print("-GPU memory growth enabled")

            print(f"-TensorFlow will use GPU for training")
            return True

        except RuntimeError as e:
            print(f"✗ GPU configuration error: {e}")
            return False
    else:
        print("X No GPU detected - will use CPU (slower)")
        return False

    print("="*70 + "\n")

def get_optimal_batch_size(using_gpu=False):
    if using_gpu:
        # Try to detect GPU memory and suggest batch size
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            return 128
    return 32

def fit_distance_calibration(y_true, y_pred):
    distances = 1.0 - y_pred.reshape(-1, 1)

    calibrator = LogisticRegression(
        solver='lbfgs',
        max_iter=1000
    )
    calibrator.fit(distances, y_true)

    return calibrator

def apply_calibration(calibrator, y_pred):
    distances = 1.0 - y_pred.reshape(-1, 1)
    calibrated_probs = calibrator.predict_proba(distances)[:, 1]
    return calibrated_probs

def compute_eer(y_true, scores):
    fpr, tpr, thresholds = roc_curve(y_true, scores)

    fnr = 1 - tpr

    eer_index = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_index] + fnr[eer_index]) / 2
    eer_threshold = thresholds[eer_index]

    return eer, eer_threshold

class DataLoader:
    """Load data from dataset to dictionary"""
    def __init__(self, zip_path, extract_path):
        self.zip_path = zip_path
        self.extract_path = extract_path

    def extract_data(self):
      os.makedirs(self.extract_path, exist_ok=True)

      expected_contents = os.listdir(self.extract_path)
      if expected_contents:
          print(f"Dataset already present in {self.extract_path}")
          return

      if not os.path.exists(self.zip_path):
          raise FileNotFoundError(f"ZIP file not found: {self.zip_path}")

      print("Extracting data...")
      with zipfile.ZipFile(self.zip_path, 'r') as zip_ref:
          zip_ref.extractall(self.extract_path)

      print(f"Data extracted to: {self.extract_path}")


    def load_user_images(self, base_dir):
        user_to_images = {}
        for user_folder in os.listdir(base_dir):
            user_path = os.path.join(base_dir, user_folder)
            if os.path.isdir(user_path):
                user_to_images[user_folder] = [
                    os.path.join(user_path, img) for img in os.listdir(user_path)
                    if img.endswith('.tif') and all(ord(c) < 128 for c in img)
                ]
        return user_to_images

class HandwritingFeatureExtractor:
    """Extract crafted features for handwriting comparing"""
    def __init__(self):
        self.num_gradient_bins = 8  # Bins for histogram
        self.glcm_distances = [1]   # Pixel distance for GLCM
        self.glcm_angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4] # Radians for GLCM

    def extract_all_features(self, image_path=None, image=None):
        if image is None and image_path is None:    # Catch invalid input
            raise ValueError("Either image_path or image must be provided")

        if image is None: # Load image from path
            try:
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)    # Ensure greyscale
                if image is None:
                    raise ValueError(f"Failed to load image from {image_path}")
            except Exception as e:
                raise ValueError(f"Error loading image: {e}")
        elif len(image.shape) > 2:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) # Convert to Grey if not already done

        # Extract all features with designated functions
        structural_features = self.extract_structural_features(image)
        stroke_features = self.extract_stroke_features(image)
        pressure_features = self.extract_pressure_features(image)
        texture_features = self.extract_texture_features(image)

        # Combine All features
        all_features = {
            **structural_features,
            **stroke_features,
            **pressure_features,
            **texture_features
        }

        # Put into one vector
        feature_vector = np.array([
            structural_features['aspect_ratio'],
            structural_features['slant'],
            structural_features['stroke_density'],
            stroke_features['endpoints'],
            stroke_features['junctions'],
            stroke_features['avg_stroke_width'],
            stroke_features['var_stroke_width'],
            stroke_features['stroke_length'],
            pressure_features['avg_pressure'],
            pressure_features['var_pressure'],
            pressure_features['pressure_range'],
            texture_features['contrast'],
            texture_features['homogeneity'],
            texture_features['energy'],
            texture_features['correlation'],
            *texture_features['gradient_hist']
        ])

        return all_features, feature_vector # Return dictionary and vector

    def extract_structural_features(self, image):
        # Binarization
        try:
            _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        except Exception:
            _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)

        # Calculate aspect ratio
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
            aspect_ratio = w / h if h > 0 else 0
        else:
            aspect_ratio = 0

        # Detect slant with Hough lines
        edges = cv2.Canny(binary, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, 30)
        slant_angles = []
        if lines is not None:
            for line in lines:
                rho, theta = line[0]
                if 0.5 < theta < 2.5:   # Filter out overly slanted lines
                    slant_angles.append(theta)

        avg_slant = np.mean(slant_angles) if slant_angles else np.pi / 2    # Get average

        return {
            'aspect_ratio': float(aspect_ratio),
            'slant': float(avg_slant),
            'stroke_density': float(np.sum(binary > 0) / (binary.shape[0] * binary.shape[1]))
        }

    def extract_stroke_features(self, image):
        # Skeletonize
        try:
            _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        except Exception:
            _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)

        binary_mask = binary > 0

        try:
            skeleton = skeletonize(binary_mask)

            # Stroke topology
            kernel = np.ones((3, 3), np.uint8)
            conv = convolve2d(skeleton, kernel, mode='same')
            conv[skeleton == 0] = 0

            endpoints = np.sum(conv == 2)   # Pixels with one neighbour
            junctions = np.sum(conv >= 4)   # Pixels with >= 3 neighbours

            # Analyse stroke width
            dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
            stroke_widths = dist[skeleton]
            avg_stroke_width = np.mean(stroke_widths) if len(stroke_widths) > 0 else 0
            var_stroke_width = np.var(stroke_widths) if len(stroke_widths) > 0 else 0

            # Normalize with diagonals
            diagonal = np.sqrt(image.shape[0] ** 2 + image.shape[1] ** 2)
            endpoints_norm = endpoints / diagonal
            junctions_norm = junctions / diagonal
            stroke_length_norm = np.sum(skeleton) / diagonal

        except Exception as e:
            print(f"Skeleton operation failed: {e}. Using fallback values.")
            endpoints_norm = 0
            junctions_norm = 0
            avg_stroke_width = 0
            var_stroke_width = 0
            stroke_length_norm = 0

        # Return calculated features
        return {
            'endpoints': float(endpoints_norm),
            'junctions': float(junctions_norm),
            'avg_stroke_width': float(avg_stroke_width),
            'var_stroke_width': float(var_stroke_width),
            'stroke_length': float(stroke_length_norm)
        }

    def extract_pressure_features(self, image):
        # Binarization
        try:
            _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        except Exception:
            _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)

        masked_intensity = cv2.bitwise_and(image, image, mask=binary)   # Keep original grey-scale values
        non_zero = masked_intensity[masked_intensity > 0]   # Darker - More pressure

        # Measure average, variance and range of pressure.
        if len(non_zero) > 0:
            avg_intensity = np.mean(non_zero)
            var_intensity = np.var(non_zero)
            max_intensity = np.max(non_zero)
            min_intensity = np.min(non_zero)
        else:
            avg_intensity = var_intensity = max_intensity = min_intensity = 0

        # Normalize
        return {
            'avg_pressure': float(avg_intensity / 255.0),
            'var_pressure': float(var_intensity / (255.0 * 255.0)),
            'pressure_range': float((max_intensity - min_intensity) / 255.0 if max_intensity > 0 else 0)
        }

    def extract_texture_features(self, image):
        try:
            quantized = (image // 8).astype(np.uint8)   # Reduce from 256 -> 32 shades of grey for computation
            glcm = graycomatrix(quantized, self.glcm_distances, self.glcm_angles)

            # Property Extraction
            contrast = graycoprops(glcm, 'contrast')
            homogeneity = graycoprops(glcm, 'homogeneity')
            energy = graycoprops(glcm, 'energy')
            correlation = graycoprops(glcm, 'correlation')
        except Exception as e:
            print(f"GLCM calculation failed: {e}. Using fallback values.")
            contrast = homogeneity = energy = correlation = np.zeros((1, len(self.glcm_angles)))

        sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)

        # Calculate direction of lines
        gradient_direction = np.arctan2(sobely, sobelx) * 180 / np.pi

        hist, _ = np.histogram(gradient_direction, bins=self.num_gradient_bins, range=(-180, 180))
        hist = hist / np.sum(hist) if np.sum(hist) > 0 else hist

        return {
            'contrast': float(np.mean(contrast)),
            'homogeneity': float(np.mean(homogeneity)),
            'energy': float(np.mean(energy)),
            'correlation': float(np.mean(correlation)),
            'gradient_hist': hist.tolist()
        }

    def preprocess_image_pair(self, img1_path, img2_path, target_size=(128, 128)):
        # Load in grey-scale
        img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)

        # Catch error if failed to load
        if img1 is None or img2 is None:
            raise ValueError(f"Failed to load one or both images: {img1_path}, {img2_path}")

        # Resized to 128x128
        img1_resized = cv2.resize(img1, target_size)
        img2_resized = cv2.resize(img2, target_size)

        # Normalized
        img1_norm = img1_resized.astype(np.float32) / 255.0
        img2_norm = img2_resized.astype(np.float32) / 255.0

        # Add a dimension to meet model expectations
        img1_cnn = np.expand_dims(img1_norm, axis=-1)
        img2_cnn = np.expand_dims(img2_norm, axis=-1)

        # Extract features
        _, features1 = self.extract_all_features(image=img1)
        _, features2 = self.extract_all_features(image=img2)

        # Return preprocessed data
        return img1_cnn, img2_cnn, features1, features2

class SiameseNetwork:
    """Main processing network, input turns into output"""
    def __init__(self, input_shape, feature_vector_size=23, model_path=None):
        self.input_shape = input_shape
        self.feature_vector_size = feature_vector_size

        # Load saved models or build a new one
        if model_path and os.path.exists(model_path):
            print(f"Loading existing model from {model_path}")
            self.model = keras.models.load_model(model_path) # Include 'safe_mode=False' in load_model if the model is trusted
        else:
            print("Building new Siamese model")
            self.model = self.build_siamese_model()

    def build_base_cnn(self):
        model = keras.Sequential()

        # Main block
        model.add(layers.Conv2D(64, (3, 3), padding='same', activation='relu', input_shape=self.input_shape))
        model.add(layers.Conv2D(64, (3, 3), padding='same', activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPooling2D((2, 2)))
        model.add(layers.Dropout(0.25))

        # Repeated with increased filters in Conv layers
        model.add(layers.Conv2D(128, (3, 3), padding='same', activation='relu'))
        model.add(layers.Conv2D(128, (3, 3), padding='same', activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPooling2D((2, 2)))
        model.add(layers.Dropout(0.25))

        # Repeated again for depth with more filters
        model.add(layers.Conv2D(256, (3, 3), padding='same', activation='relu'))
        model.add(layers.Conv2D(256, (3, 3), padding='same', activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPooling2D((2, 2)))
        model.add(layers.Dropout(0.4))

        # Reduce spatial dimensions using global average pooling
        model.add(layers.Conv2D(512, (3, 3), padding='same', activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.GlobalAveragePooling2D())

        # Compress for output
        model.add(layers.Dense(512, activation='relu'))
        model.add(layers.Dropout(0.6))
        model.add(layers.Dense(256, activation='relu'))
        return model

    def build_siamese_model(self):
        base_cnn = self.build_base_cnn()

        # Images to input
        input_image_a = layers.Input(shape=self.input_shape, name="Input_A")
        input_image_b = layers.Input(shape=self.input_shape, name="Input_B")

        # Receive features for input
        input_features_a = layers.Input(shape=(self.feature_vector_size,), name="Features_A")
        input_features_b = layers.Input(shape=(self.feature_vector_size,), name="Features_B")

        # Put input images through CNN
        cnn_features_a = base_cnn(input_image_a)
        cnn_features_b = base_cnn(input_image_b)

        # Process crafted features
        features_dense_a = layers.Dense(64, activation='relu')(input_features_a)
        features_dense_b = layers.Dense(64, activation='relu')(input_features_b)

        # Apply attention layer to input A
        feature_attention = layers.Dense(64, activation='sigmoid')(features_dense_a)
        features_dense_a = layers.multiply([features_dense_a, feature_attention])

        # Apply attention layer to input B
        feature_attention = layers.Dense(64, activation='sigmoid')(features_dense_b)
        features_dense_b = layers.multiply([features_dense_b, feature_attention])

        # Combine results from CNN and crafted features
        combined_a = layers.Concatenate()([cnn_features_a, features_dense_a])
        combined_b = layers.Concatenate()([cnn_features_b, features_dense_b])

        # Calculate similarity via distance
        l1_distance = layers.Subtract()([combined_a, combined_b])
        l1_distance = layers.Lambda(lambda x: tf.abs(x))(l1_distance)

        # Apply attention on differences
        diff_attention = layers.Dense(combined_a.shape[-1], activation='sigmoid')(l1_distance)
        weighted_distance = layers.multiply([l1_distance, diff_attention])

        # Final decision layers
        fc1 = layers.Dense(128, activation='relu')(weighted_distance)
        fc2 = layers.Dense(64, activation='relu')(fc1)
        output = layers.Dense(1, activation='sigmoid', name="Similarity_Output")(fc2)

        # Full model
        model = keras.Model(
            inputs=[input_image_a, input_image_b, input_features_a, input_features_b],
            outputs=output,
            name="Siamese_Network")
        return model

    def compile_model(self, learning_rate=0.0005, gamma=2, alpha=0.25):
        # Binary Focal loss with Adam optimizer
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        loss = tf.keras.losses.BinaryFocalCrossentropy(
            gamma=gamma,
            alpha=alpha,
            from_logits=False)
        self.model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

    def train_model(self, X_train, y_train, X_val, y_val, epochs=30, batch_size=32, save_path=None,
                    class_weight=None):
        # Early stopping to prevent overfitting
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss',
            mode='auto',
            min_delta=0.001,
            patience=7,
            verbose=0,
            restore_best_weights=True
        )

        # Change learning rate if val_loss does not improve
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=0.00001,
            verbose=1
        )

        # Saves best model and updates when there is improvement
        model_checkpoint = None
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            model_checkpoint = callbacks.ModelCheckpoint(
                save_path,
                monitor='val_loss',
                verbose=1,
                save_best_only=True,
                mode='min'
            )

        callback_list = [early_stopping, reduce_lr]
        if model_checkpoint:
            callback_list.append(model_checkpoint)

        history = self.model.fit(
            [X_train[0], X_train[1], X_train[2], X_train[3]], y_train,
            validation_data=([X_val[0], X_val[1], X_val[2], X_val[3]], y_val),
            callbacks=callback_list,
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weight
        )

        if save_path and not model_checkpoint:
            print(f"Saving model to {save_path}")
            self.model.save(save_path)

        return history

    def save_model(self, save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        print(f"Saving model to {save_path}")
        self.model.save(save_path)

    def load_model(self, model_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        print(f"Loading model from {model_path}")
        self.model = keras.models.load_model(model_path)

    def evaluate_model(self, img1_path, img2_path):
        feature_extractor = HandwritingFeatureExtractor()

        # Process input images
        img1 = self.load_and_preprocess_image(img1_path)
        img2 = self.load_and_preprocess_image(img2_path)

        # Extract features from user inputted images
        _, features1 = feature_extractor.extract_all_features(image_path=img1_path)
        _, features2 = feature_extractor.extract_all_features(image_path=img2_path)

        # Prepare for CNN
        img1 = np.expand_dims(img1, axis=0).astype(np.float32)
        img2 = np.expand_dims(img2, axis=0).astype(np.float32)
        features1 = np.expand_dims(features1, axis=0).astype(np.float32)
        features2 = np.expand_dims(features2, axis=0).astype(np.float32)

        if img1.shape != (1, 128, 128, 1):
            img1 = np.reshape(img1, (1, 128, 128, 1))
        if img2.shape != (1, 128, 128, 1):
            img2 = np.reshape(img2, (1, 128, 128, 1))

        # Try to predict score, if an error occurs change to tensors and try again.
        try:
            prediction = self.model.predict([img1, img2, features1, features2])
            print("Similarity Score (0: Different, 1: Same):", prediction[0][0])
            return prediction[0][0]
        except ValueError as e:
            print(f"Error during prediction: {e}")
            print("Trying alternative approach...")

            inputs = [tf.convert_to_tensor(img1), tf.convert_to_tensor(img2), tf.convert_to_tensor(features1), tf.convert_to_tensor(features2)]
            prediction = self.model(inputs, training=False).numpy()
            print("Similarity Score (0: Different, 1: Same):", prediction[0][0])
            return prediction[0][0]

    # Convert images to PNG using Pillow for preprocessing
    def convert_img(self, img1_path, img2_path, format='PNG'):
        if not img1_path.lower().endswith('.png'):
            with Image.open(img1_path) as img1:
                img1 = img1.convert('RGB')
                new_img1_path = img1_path.rsplit('.', 1)[0] + '.png'
                img1.save(new_img1_path, format=format)
            img1_path = new_img1_path

        if not img2_path.lower().endswith('.png'):
            with Image.open(img2_path) as img2:
                img2 = img2.convert('RGB')
                new_img2_path = img2_path.rsplit('.', 1)[0] + '.png'
                img2.save(new_img2_path, format=format)
            img2_path = new_img2_path

        return img1_path, img2_path

    @staticmethod
    def load_and_preprocess_image(image_path, target_size=(128, 128)):
        try:
            img = tf.keras.utils.load_img(image_path, color_mode='grayscale', target_size=target_size)
            img_array = tf.keras.utils.img_to_array(img) / 255.0
            return img_array
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            raise

    def summary(self):
        self.model.summary()

class ImagePairGenerator:
    """Generate and preprocess pairs for CNN"""
    @staticmethod
    def generate_image_pairs(user_to_images, num_pairs=10000):
        pairs = []
        labels = []
        users = list(user_to_images.keys()) # Assigns keys to users
        same_writer_pairs = num_pairs // 2  # Create even number of pairs
        diff_writer_pairs = num_pairs // 2

        # Filter images from same users to one list
        for _ in range(same_writer_pairs):
            valid_users = [u for u in users if len(user_to_images[u]) > 1]
            if not valid_users:
                continue
            user = choice(valid_users)
            img1, img2 = np.random.choice(user_to_images[user], size=2, replace=False)
            pairs.append((img1, img2))
            labels.append(1)

        # Randomly select distinct users and pair images
        for _ in range(diff_writer_pairs):
            user1, user2 = np.random.choice(users, size=2, replace=False)
            img1 = choice(user_to_images[user1])
            img2 = choice(user_to_images[user2])
            pairs.append((img1, img2))
            labels.append(0)

        # Combine, Shuffle
        combined = list(zip(pairs, labels))
        np.random.shuffle(combined)
        pairs, labels = zip(*combined)

        return list(pairs), list(labels)

    @staticmethod
    def preprocess_pairs(pairs, labels, target_size=(128, 128)):
        # Initialize lists
        feature_extractor = HandwritingFeatureExtractor()
        images1 = []
        images2 = []
        features1 = []
        features2 = []

        for i, (img1_path, img2_path) in enumerate(pairs):
            try:
                # Preprocess
                img1 = SiameseNetwork.load_and_preprocess_image(img1_path, target_size)
                img2 = SiameseNetwork.load_and_preprocess_image(img2_path, target_size)

                # Extract Features
                _, feat1 = feature_extractor.extract_all_features(image_path=img1_path)
                _, feat2 = feature_extractor.extract_all_features(image_path=img2_path)

                # Debug prints to ensure the shape is correct, also for tracking preprocessing progress
                if i < 5 or i % 1000 == 0:
                    print(f"Pair {i}: feat1 shape={feat1.shape}, feat2 shape={feat2.shape}")

                # Append lists
                images1.append(img1)
                images2.append(img2)
                features1.append(feat1)
                features2.append(feat2)
            except Exception as e:
                print(f"Skipping pair {i} due to error: {e}")

        if features1:
            print(f"Final feature shapes: {np.array(features1).shape}, {np.array(features2).shape}")

        # Return arrays
        return [
            np.array(images1),
            np.array(images2),
            np.array(features1),
            np.array(features2)
        ], np.array(labels)

class TrainingVisualizer:
    """Visualize the data"""
    @staticmethod
    def plot_training_results(history):
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Train Accuracy')
        plt.plot(history.history['val_accuracy'], label='Val Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Train Loss')
        plt.plot(history.history['val_loss'], label='Val Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

        if 'lr' in history.history:
            plt.subplot(1, 3, 3)
            plt.plot(history.history['lr'], label='Learning Rate')
            plt.title('Learning Rate')
            plt.xlabel('Epoch')
            plt.ylabel('Learning Rate')
            plt.yscale('log')
            plt.legend()

        plt.tight_layout()
        plt.show()

def main():
    """Use all classes to tie the process together"""

    using_gpu = configure_gpu()

    optimal_batch_size = get_optimal_batch_size(using_gpu)
    print(f"\n- Using batch size: {optimal_batch_size}")

    zip_path = 'cvl-database-1-1.zip'
    extract_path = "./extracted_data_v2"
    base_dir = './extracted_data_v2/cvl-database-1-1/trainset/words'
    model_path = './models/siamese_network.keras'          # Change model name to train more/ load different models

    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    data_loader = DataLoader(zip_path, extract_path)
    data_loader.extract_data()

    user_to_images = data_loader.load_user_images(base_dir)

    input_shape = (128, 128, 1)
    feature_vector_size = 23

    siamese_network = SiameseNetwork(input_shape, feature_vector_size=feature_vector_size,
                                     model_path=model_path if os.path.exists(model_path) else None)

    if not os.path.exists(model_path):
        initial_lr = 0.0005
        siamese_network.compile_model(learning_rate=initial_lr, gamma=2, alpha=0.25)
        siamese_network.summary()

        pairs, labels = ImagePairGenerator.generate_image_pairs(user_to_images, num_pairs=20000)
        X_train_pairs, X_val_pairs, y_train, y_val = train_test_split(pairs, labels, test_size=0.2, random_state=42)

        print("Preprocessing training data...")
        X_train, y_train = ImagePairGenerator.preprocess_pairs(X_train_pairs, y_train)

        print("Preprocessing validation data...")
        X_val, y_val = ImagePairGenerator.preprocess_pairs(X_val_pairs, y_val)

        # Time training process
        T1 = time.perf_counter()
        class_weights = {0: 1.45, 1: 1.0}   # Fine-tuned class weights
        history = siamese_network.train_model(X_train, y_train, X_val, y_val, epochs=30, batch_size=optimal_batch_size,
                                              save_path=model_path, class_weight=class_weights)
        T2 = time.perf_counter()
        print(f"Elapsed Time While Training: {T2 - T1:0.4f}")

        TrainingVisualizer.plot_training_results(history)

        y_pred = siamese_network.model.predict([X_val[0], X_val[1], X_val[2], X_val[3]])

        calibrator = fit_distance_calibration(y_val, y_pred)
        y_pred_calibrated = apply_calibration(calibrator, y_pred)

        eer, eer_threshold = compute_eer(y_val, y_pred_calibrated)
        print(f"EER: {eer:.4f}")
        print(f"EER Threshold: {eer_threshold:.4f}")

        y_pred_eer = (y_pred_calibrated >= eer_threshold).astype(int)

        precision = precision_score(y_val, y_pred_eer)
        recall = recall_score(y_val, y_pred_eer)
        f1 = f1_score(y_val, y_pred_eer)
        roc_auc = roc_auc_score(y_val, y_pred_calibrated)
        conf_matrix = confusion_matrix(y_val, y_pred_eer)

        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        print("Confusion Matrix:")
        print(conf_matrix)
    else:
        print("Using pre-trained model. Skipping training phase.")
        siamese_network.summary()

    # Interactive loop
    while True:
        img1_path = input("Enter path for the first image (or 'q' to quit): ")
        if img1_path.lower() == 'q':
            break
        img2_path = input("Enter path for the second image: ")

        try:
            new_path1, new_path2 = siamese_network.convert_img(img1_path, img2_path, format='PNG')
            similarity = siamese_network.evaluate_model(new_path1, new_path2)
            print(f"Images are {'likely the same handwriting' if similarity > 0.45 else 'likely different handwriting'}")
        except Exception as e:
            print(f"Error during evaluation: {e}")
            print("Please try again with different images.")

if __name__ == "__main__":
    main()