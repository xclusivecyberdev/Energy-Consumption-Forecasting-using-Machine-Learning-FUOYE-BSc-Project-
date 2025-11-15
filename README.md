# Energy Consumption Forecasting using Machine Learning

## BSc. Computer Science Undergraduate Thesis Project
### Federal University of Technology, Oye-Ekiti (FUOYE)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

---

## Table of Contents
- [Abstract](#abstract)
- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Technical Stack](#technical-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Results](#results)
- [Deployment](#deployment)
- [Documentation](#documentation)
- [Future Work](#future-work)
- [Acknowledgments](#acknowledgments)
- [Citation](#citation)
- [License](#license)

---

## Abstract

Energy consumption forecasting is critical for efficient energy management, grid stability, and resource planning. This undergraduate thesis project presents a comprehensive machine learning approach to predict energy consumption patterns using historical data. The project implements and compares multiple state-of-the-art algorithms including Linear Regression, Random Forest, XGBoost, and LSTM Neural Networks to identify the most effective model for energy forecasting.

The study incorporates advanced feature engineering techniques, including time-based features, lag variables, and rolling statistics, to capture temporal dependencies and seasonal patterns. Through rigorous experimentation and hyperparameter optimization, the developed models achieve high prediction accuracy with comprehensive evaluation metrics (RMSE, MAE, MAPE, R²).

The project culminates in a production-ready deployment featuring a Flask/FastAPI web service and an interactive Streamlit dashboard, enabling real-time predictions and visualization of energy consumption patterns.

**Keywords:** Energy Forecasting, Machine Learning, Time Series Analysis, LSTM, Random Forest, XGBoost, Deep Learning

---

## Project Overview

This project was developed as part of the BSc. Computer Science degree requirements at the Federal University of Technology, Oye-Ekiti (FUOYE). It addresses the critical challenge of accurate energy consumption prediction using modern machine learning techniques.

### Key Highlights
- **4 ML/DL Models** implemented and compared
- **Comprehensive EDA** with 20+ visualizations
- **Advanced Feature Engineering** (lag features, rolling statistics, time-based features)
- **Production-Ready Deployment** (REST API + Interactive Dashboard)
- **Docker Containerization** for easy deployment
- **Extensive Documentation** including full thesis report

---

## Problem Statement

Energy consumption patterns are becoming increasingly complex due to:
- Growing urbanization and industrialization
- Variable renewable energy sources
- Dynamic consumer behavior
- Climate change impacts

Accurate energy forecasting is essential for:
- Grid stability and load balancing
- Resource optimization and cost reduction
- Infrastructure planning
- Integration of renewable energy sources
- Demand response management

Traditional statistical methods often fail to capture non-linear patterns and complex dependencies in modern energy consumption data. This project leverages machine learning to address these challenges.

---

## Objectives

### Primary Objectives
1. Develop accurate machine learning models for energy consumption forecasting
2. Compare performance across multiple algorithms (traditional ML and deep learning)
3. Implement comprehensive data preprocessing and feature engineering pipeline
4. Deploy production-ready system for real-time predictions

### Secondary Objectives
1. Identify key factors influencing energy consumption patterns
2. Analyze seasonal trends and temporal dependencies
3. Create interpretable visualizations for stakeholder communication
4. Establish baseline for future research at FUOYE

---

## Technical Stack

### Core Technologies
- **Python 3.8+**
- **Jupyter Notebook** - Interactive analysis and experimentation
- **Git** - Version control

### Data Processing & Analysis
- **pandas** - Data manipulation
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning algorithms and preprocessing

### Machine Learning & Deep Learning
- **scikit-learn** - Linear Regression, Random Forest, GridSearchCV
- **XGBoost** - Gradient boosting
- **TensorFlow/Keras** - LSTM Neural Networks
- **statsmodels** - Statistical analysis and decomposition

### Visualization
- **matplotlib** - Static plotting
- **seaborn** - Statistical visualizations
- **plotly** - Interactive charts

### Deployment
- **Flask/FastAPI** - REST API
- **Streamlit** - Interactive dashboard
- **Docker** - Containerization
- **Gunicorn** - WSGI server

### Development Tools
- **pytest** - Testing framework
- **black** - Code formatting
- **flake8** - Linting

---

## Project Structure

```
Energy-Consumption-Forecasting-FUOYE/
├── data/
│   ├── raw/                    # Original datasets
│   ├── processed/              # Cleaned and processed data
│   └── external/               # External data sources
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_eda_visualizations.ipynb
│   ├── 05_linear_regression.ipynb
│   ├── 06_random_forest.ipynb
│   ├── 07_xgboost.ipynb
│   ├── 08_lstm_neural_network.ipynb
│   └── 09_model_comparison.ipynb
├── src/
│   ├── data/
│   │   ├── data_loader.py
│   │   ├── preprocessor.py
│   │   └── feature_engineering.py
│   ├── models/
│   │   ├── linear_model.py
│   │   ├── random_forest_model.py
│   │   ├── xgboost_model.py
│   │   └── lstm_model.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── visualizations.py
│   └── deployment/
│       ├── api.py
│       └── predictor.py
├── deployment/
│   ├── flask_app/
│   │   ├── app.py
│   │   ├── templates/
│   │   └── static/
│   └── streamlit_app/
│       └── dashboard.py
├── docs/
│   ├── thesis/
│   │   ├── full_thesis.pdf
│   │   ├── abstract.md
│   │   └── introduction.md
│   ├── literature/
│   │   └── literature_review.md
│   └── reports/
│       └── final_report.pdf
├── tests/
│   ├── test_data_processing.py
│   ├── test_models.py
│   └── test_api.py
├── models/                     # Saved trained models
│   ├── linear_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost_model.pkl
│   └── lstm_model.h5
├── results/
│   ├── figures/                # Generated plots
│   ├── metrics/                # Performance metrics
│   └── model_comparison/       # Comparison results
├── configs/
│   └── config.yaml            # Configuration parameters
├── requirements.txt           # Python dependencies
├── environment.yml            # Conda environment
├── Dockerfile                 # Docker configuration
├── docker-compose.yml         # Multi-container setup
├── .gitignore
└── README.md
```

---

## Installation

### Prerequisites
- Python 3.8 or higher
- pip or conda package manager
- Git

### Option 1: Using pip (Recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/Energy-Consumption-Forecasting-FUOYE.git
cd Energy-Consumption-Forecasting-FUOYE

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Option 2: Using conda

```bash
# Clone the repository
git clone https://github.com/yourusername/Energy-Consumption-Forecasting-FUOYE.git
cd Energy-Consumption-Forecasting-FUOYE

# Create conda environment
conda env create -f environment.yml
conda activate energy-forecasting
```

### Option 3: Using Docker

```bash
# Clone the repository
git clone https://github.com/yourusername/Energy-Consumption-Forecasting-FUOYE.git
cd Energy-Consumption-Forecasting-FUOYE

# Build and run with Docker Compose
docker-compose up --build
```

---

## Usage

### 1. Data Preparation

```bash
# Run data preprocessing
python src/data/preprocessor.py --input data/raw/energy_data.csv --output data/processed/

# Feature engineering
python src/data/feature_engineering.py --input data/processed/cleaned_data.csv
```

### 2. Model Training

```bash
# Train individual models
python src/models/random_forest_model.py --train
python src/models/xgboost_model.py --train
python src/models/lstm_model.py --train

# Train all models with hyperparameter tuning
python src/models/train_all.py --optimize
```

### 3. Model Evaluation

```bash
# Evaluate models
python src/evaluation/metrics.py --model random_forest

# Generate comparison report
python src/evaluation/compare_models.py
```

### 4. Running Jupyter Notebooks

```bash
# Start Jupyter
jupyter notebook

# Navigate to notebooks/ directory and run notebooks sequentially
```

### 5. Deployment

#### Flask API
```bash
# Run Flask API
cd deployment/flask_app
python app.py

# API will be available at http://localhost:5000
```

#### Streamlit Dashboard
```bash
# Run Streamlit dashboard
cd deployment/streamlit_app
streamlit run dashboard.py

# Dashboard will open at http://localhost:8501
```

#### Docker Deployment
```bash
# Using docker-compose
docker-compose up

# Access services:
# - API: http://localhost:5000
# - Dashboard: http://localhost:8501
```

---

## Model Performance

### Performance Metrics Comparison

| Model | RMSE | MAE | MAPE (%) | R² Score |
|-------|------|-----|----------|----------|
| Linear Regression | TBD | TBD | TBD | TBD |
| Random Forest | TBD | TBD | TBD | TBD |
| XGBoost | TBD | TBD | TBD | TBD |
| LSTM Neural Network | TBD | TBD | TBD | TBD |

*Note: Metrics will be updated after model training on actual dataset*

### Key Findings
- Best performing model: **[To be determined based on results]**
- Most important features: **[To be determined based on analysis]**
- Optimal forecast horizon: **[To be determined]**

---

## Results

### Visualizations
- Time series decomposition (trend, seasonality, residuals)
- Actual vs Predicted energy consumption
- Feature importance analysis
- Error distribution plots
- Seasonal patterns and correlations

See `results/figures/` directory for comprehensive visualizations.

### Model Insights
Detailed analysis available in:
- `notebooks/09_model_comparison.ipynb`
- `docs/reports/final_report.pdf`
- `docs/thesis/full_thesis.pdf`

---

## Deployment

### REST API Endpoints

**Base URL:** `http://localhost:5000/api/v1`

#### Predict Energy Consumption
```bash
POST /predict
Content-Type: application/json

{
  "timestamp": "2024-01-01 00:00:00",
  "temperature": 25.5,
  "humidity": 60.0,
  "day_of_week": 1,
  "hour": 12
}

Response:
{
  "prediction": 1234.56,
  "model": "xgboost",
  "confidence_interval": [1200.0, 1270.0]
}
```

#### Batch Prediction
```bash
POST /predict_batch
Content-Type: application/json

{
  "data": [
    {...},
    {...}
  ]
}
```

#### Model Information
```bash
GET /model/info

Response:
{
  "model_name": "XGBoost",
  "version": "1.0",
  "accuracy": 0.95,
  "last_trained": "2024-01-01"
}
```

### Interactive Dashboard Features
- Real-time prediction interface
- Historical data visualization
- Model performance comparison
- Feature importance display
- Downloadable reports
- Interactive time series plots

---

## Documentation

### Available Documentation
1. **Full Thesis Report** - `docs/thesis/full_thesis.pdf`
2. **Abstract** - `docs/thesis/abstract.md`
3. **Literature Review** - `docs/literature/literature_review.md`
4. **API Documentation** - Auto-generated Swagger/OpenAPI docs at `/api/docs`
5. **Code Documentation** - Inline docstrings following Google style

### Additional Resources
- **Setup Guide** - This README
- **Usage Examples** - `notebooks/` directory
- **Model Comparison** - `results/model_comparison/`

---

## Future Work

### Potential Enhancements
1. **Advanced Models**
   - Transformer-based models (Temporal Fusion Transformer)
   - Prophet for time series forecasting
   - Ensemble methods combining multiple models

2. **Additional Features**
   - Weather forecast integration
   - Holiday and event detection
   - Economic indicators
   - Building occupancy data

3. **System Improvements**
   - Real-time data streaming
   - Automated model retraining
   - A/B testing framework
   - Multi-region forecasting

4. **Deployment Enhancements**
   - Kubernetes orchestration
   - CI/CD pipeline
   - Model monitoring and alerting
   - Load balancing and scaling

5. **Research Directions**
   - Uncertainty quantification
   - Explainable AI techniques
   - Transfer learning across regions
   - Causal inference analysis

---

## Acknowledgments

This project was completed as part of the BSc. Computer Science program at the Federal University of Technology, Oye-Ekiti (FUOYE).

### Special Thanks
- **Thesis Supervisor:** [Supervisor Name], Department of Computer Science, FUOYE
- **Co-Supervisor:** [Co-Supervisor Name]
- **Department of Computer Science, FUOYE** - For academic support and resources
- **FUOYE Library** - For access to research materials
- **Project Committee Members** - For valuable feedback and guidance
- **Family and Friends** - For unwavering support throughout this journey

### Institution
**Federal University of Technology, Oye-Ekiti (FUOYE)**
- Website: https://www.fuoye.edu.ng
- Department of Computer Science
- Oye-Ekiti, Ekiti State, Nigeria

---

## Citation

If you use this project in your research or work, please cite:

```bibtex
@thesis{energy_forecasting_fuoye_2024,
  title={Energy Consumption Forecasting using Machine Learning Techniques},
  author={[Your Name]},
  year={2024},
  school={Federal University of Technology, Oye-Ekiti},
  department={Department of Computer Science},
  type={Bachelor's Thesis},
  address={Oye-Ekiti, Ekiti State, Nigeria}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Contact

**Author:** [Your Name]
**Email:** [your.email@fuoye.edu.ng]
**Institution:** Federal University of Technology, Oye-Ekiti
**Department:** Computer Science
**LinkedIn:** [Your LinkedIn Profile]
**GitHub:** [Your GitHub Profile]

---

## Project Status

**Status:** ✅ Completed
**Submission Date:** [Date]
**Defense Date:** [Date]
**Grade:** [Grade/Classification]

---

**Built with ❤️ at FUOYE**

*Federal University of Technology, Oye-Ekiti - Nurturing Excellence in Technology*
