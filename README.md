# BKNNCI: Dynamic Bayesian KNN with Confidence Intervals

This repository contains the implementation of **BKNNCI**, a novel missing data imputation algorithm. BKNNCI combines Bayesian principles with K-Nearest Neighbors and confidence intervals to strictly handle missing data, showing robustness even in the presence of outliers.

## Features

- **BKNNCI Algorithm**: Uses dynamic k-selection and Bayesian probability adjustments to find the best replacement values.
- **Comparison Models**: The code includes implementations of several state-of-the-art imputation methods for comparison:
  - Denoising Autoencoders (DAE)
  - GAIN (GAN-based approximation)
  - Granular Ball Computing (GBC)
  - MICE (Multiple Imputation by Chained Equations)
  - Standard KNN
- **Robust Evaluation**: Includes scripts to simulate missing data at various ratios and introduce outliers to test algorithm robustness.

## Installation

1. Clone the repository:
   ```bash
   git clone [https://github.com/mohsinalif5152-prog/Dynamic-Bayesian-KNN-with-Confidence-Intervals.git](https://github.com/mohsinalif5152-prog/Dynamic-Bayesian-KNN-with-Confidence-Intervals.git)
   cd Dynamic-Bayesian-KNN-with-Confidence-Intervals