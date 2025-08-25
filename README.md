# Random Forest Neural Classification

This repository contains a Random Forest classifier implementation for predicting behavioral outcomes from neural activity patterns in mouse visual cortex data.

## Project Overview

The Random Forest model performs binary classification of behavioral targets based on neural feature representations extracted from mouse visual cortex responses during visual discrimination tasks.

## Methodology

### Data Processing
- **Neural Features**: 3-channel neural activity features (2700 samples × ROIs × 3 channels)
- **Behavioral Filtering**: Removes error trials (allErrors == 0) for clean training data  
- **Feature Engineering**: Flattened neural responses across ROIs and channels
- **Target Labels**: Binary behavioral targets from discrimination task

### Model Architecture
- **Algorithm**: Random Forest Classifier
- **Features**: Multi-dimensional neural activity patterns
- **Output**: Binary classification (target 0 vs target 1)
- **Validation**: Train/test split with stratification

## Dataset Details

### Neural Data
- **Source**: Mouse visual cortex recordings (c04_u000_090)
- **Format**: 3D feature arrays (trials × frames × ROIs × channels)
- **Preprocessing**: Normalization and error trial exclusion
- **Dimensions**: Variable ROIs, 3 feature channels

### Behavioral Data
- **Tasks**: Visual discrimination behavioral trials
- **Labels**: Binary target classification (0/1)
- **Quality Control**: Error trial filtering for reliable neural-behavior relationships
- **Metadata**: Trial indices and frame timing information

## Key Features

### Classification Performance
- **Accuracy Assessment**: Test set performance evaluation
- **Confusion Matrix**: Detailed classification breakdown
- **Feature Importance**: Channel and ROI contribution analysis
- **Cross-Validation**: Robust model validation

### Interpretability
- **Channel Importance**: Visualization of neural feature contributions
- **ROI Analysis**: Spatial importance mapping across brain regions
- **Feature Ranking**: Most predictive neural patterns identification

## Usage

### Training and Evaluation
```bash
python rf.py
```

### Key Parameters
- **Random State**: 4007 (for reproducibility)
- **Train/Test Split**: Stratified sampling
- **Forest Parameters**: Default scikit-learn Random Forest settings
- **Feature Selection**: All available neural channels

## Results

### Model Performance
- **Classification Accuracy**: Evaluated on held-out test set
- **Confusion Matrix**: Visualization of prediction quality
- **Feature Analysis**: Channel importance rankings

### Visualizations
- **Importance Plot**: `channel_importance.png` - Shows relative importance of neural features
- **Confusion Matrix**: Classification performance breakdown
- **Feature Rankings**: Most predictive neural patterns

## Applications

1. **Neural Decoding**: Predicting behavior from neural activity
2. **Feature Selection**: Identifying important neural signatures
3. **Brain Region Analysis**: Understanding spatial contributions
4. **Model Validation**: Benchmarking neural encoding models

## Technical Implementation

### Data Loading
- **NPZ Format**: Efficient neural feature storage
- **MAT Files**: MATLAB behavioral data integration
- **Quality Filtering**: Automatic error trial removal

### Machine Learning Pipeline
- **Preprocessing**: Data cleaning and normalization
- **Model Training**: Random Forest with optimal parameters
- **Evaluation**: Comprehensive performance metrics
- **Visualization**: Interpretability analysis

### Feature Engineering
- **Flattening**: Multi-dimensional neural arrays → feature vectors
- **Normalization**: Standardized neural response scaling
- **Channel Integration**: 3-channel neural feature fusion

## Dependencies

- NumPy
- SciPy
- scikit-learn
- Matplotlib
- Seaborn
- Pandas (if used)

## File Structure

```
RF_project/
├── rf.py                    # Main Random Forest implementation
├── channel_importance.png   # Feature importance visualization
├── README.md               # This file
└── .gitignore             # Git ignore patterns
```

## Model Insights

### Neural-Behavioral Relationships
- **Predictive Features**: Identifies which neural patterns predict behavior
- **Channel Contributions**: Shows relative importance of different neural measurements
- **Spatial Mapping**: Brain region importance for behavioral prediction

### Performance Characteristics
- **Robustness**: Random Forest handles noisy neural data well
- **Interpretability**: Clear feature importance rankings
- **Generalization**: Cross-validation ensures reliable performance

## Future Enhancements

- **Hyperparameter Tuning**: Grid search optimization
- **Feature Selection**: Advanced neural feature engineering
- **Cross-Session Validation**: Multi-session model generalization
- **Deep Feature Analysis**: Detailed neural pattern investigation