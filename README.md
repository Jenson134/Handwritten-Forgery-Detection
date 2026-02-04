# Handwritten Forgery Detection

A deep learning system for detecting handwritten signature and document forgery using Siamese Neural Networks. This project implements a similarity-based approach to determine whether two handwriting samples come from the same person.

## Overview

This project uses a Siamese Neural Network architecture to learn a similarity function between pairs of handwriting samples. The model extracts features from handwritten images and determines whether they belong to the same writer, making it useful for:

- Signature verification
- Document authentication
- Handwriting analysis
- Fraud detection

## Features

- **Siamese Network Architecture**: Uses twin neural networks to learn similarity metrics
- **Feature Extraction**: Combines image features with handcrafted descriptors (23-dimensional feature vectors)
- **GPU Acceleration**: Automatic GPU detection and configuration
- **Model Persistence**: Save and load trained models
- **Interactive Testing**: Test the model with your own handwriting samples
- **Comprehensive Metrics**: EER, precision, recall, F1-score, and ROC-AUC evaluation

## Architecture

The model consists of:
- **Image Processing Branch**: CNN layers for image feature extraction
- **Feature Vector Branch**: Dense layers for handcrafted feature processing
- **Attention Mechanism**: Shifting weights to the important features
- **Similarity Computation**: L1 distance-based similarity scoring
- **Focal Loss**: Handles class imbalance in genuine vs. forged samples

## Requirements

Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset

This project uses the **CVL Database** for training and evaluation.

### Downloading the Dataset

1. Visit the [CVL Database website](http://www.caa.tuwien.ac.at/cvl/research/cvl-databases/an-off-line-database-for-writer-retrieval-writer-identification-and-word-spotting/)
2. Download `cvl-database-1-1.zip` (approximately 4GB)
3. Place the zip file in your project root directory

**Dataset Structure:**
```
cvl-database-1-1/
├── trainset/
│   └── words/
│       ├── writer1/
│       ├── writer2/
│       └── ...
└── testset/
    └── words/
```

**Note**: The CVL database is provided for research purposes. Please review and comply with their licensing terms.

## Usage

### Running in Google Colab (Recommended)

1. Place the code in a notebook in Google Colab
2. Upload or mount Google Drive with the dataset
3. Run all cells to train the model (Preferred Runtime: L4 GPU or T4 GPU if L4 is unavailable)

### Training the Model

The file will:
1. Extract the dataset
2. Load and preprocess images
3. Generate training pairs (genuine and forged)
4. Train the Siamese network
5. Evaluate performance metrics

**Training Configuration:**
- Image pairs: 20,000 (configurable)
- Train/validation split: 80/20
- Epochs: 30
- Batch size: Auto-adjusted based on GPU availability (32 CPU, 128 GPU)
- Optimizer: Adam with learning rate scheduling

### Testing with Your Own Images

After training, the notebook enters an interactive mode:

```python
Enter path for the first image (or 'q' to quit): path/to/signature1.png
Enter path for the second image: path/to/signature2.png
```

The model will output whether the handwriting samples are likely from the same person.

## Model Performance

Expected performance metrics on CVL database:
- **EER (Equal Error Rate)**: ~0.14-0.19
- **Precision**: ~0.80-0.85
- **Recall**: ~0.80-0.85
- **F1-Score**: ~0.80-0.86
- **ROC-AUC**: ~0.88-0.93

![Graph Results](graph_img/Graph.png)

*Note: Actual performance may vary based on training parameters and dataset splits.*

## Project Structure

```
.
├── Handwritten_Forgery_Detection.py      # Main python file
├── README.md                             # This file
├── requirements.txt                      # Python dependencies
├── .gitignore                            # Git ignore rules
├── models/                               # Saved models (created during training)
│   └── siamese_network.keras
└── extracted_data_v2/                    # Extracted dataset (created automatically)
    └── cvl-database-1-1/
```

## Key Components

### Classes

1. **DataLoader**: Handles dataset extraction and image loading
2. **SiameseNetwork**: Builds and trains the neural network architecture
3. **ImagePairGenerator**: Generates positive/negative training pairs
4. **TrainingVisualizer**: Plots training metrics and results

### Functions

- `configure_gpu()`: Sets up GPU memory management
- `compute_eer()`: Calculates Equal Error Rate
- `fit_distance_calibration()`: Calibrates similarity scores
- `get_optimal_batch_size()`: Determines batch size based on hardware

## Configuration

### Hyperparameters

Key parameters you can adjust in the notebook:

```python
num_pairs = 20000          # Number of training pairs
epochs = 30                # Training epochs
initial_lr = 0.0005       # Initial learning rate
class_weights = {0: 1.45, 1: 1.0}  # Balance genuine vs forged
```

## GPU Support

The file automatically detects and configures GPU usage:
- Enables memory growth to prevent OOM errors
- Adjusts batch size based on available hardware
- Falls back to CPU if GPU is unavailable

## Acknowledgments

- **CVL Database**: Thanks to the Computer Vision Lab at TU Wien for providing the handwriting dataset

**Disclaimer**: This system is for research and educational purposes only. It should not be used as the sole method for legal document verification or fraud detection without additional validation and human oversight.

## License

MIT License - Copyright (c) 2026 Jenson Allaway. See [MIT License](https://opensource.org/licenses/MIT) for full terms.