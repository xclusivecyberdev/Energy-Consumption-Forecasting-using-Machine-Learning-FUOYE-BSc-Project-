# Chapter 2: Literature Review

## 2.1 Introduction

This chapter reviews existing literature on energy consumption forecasting, with particular emphasis on machine learning and deep learning approaches. The review is organized into several thematic sections covering traditional statistical methods, machine learning techniques, deep learning architectures, feature engineering strategies, and applications in the energy sector.

## 2.2 Traditional Energy Forecasting Methods

### 2.2.1 Statistical Time Series Models

**Autoregressive Integrated Moving Average (ARIMA)**

ARIMA models have been the workhorse of time series forecasting for decades (Box & Jenkins, 1970). These models capture temporal dependencies through:
- **AR (Autoregressive)** components modeling dependence on past values
- **I (Integrated)** components handling non-stationarity through differencing
- **MA (Moving Average)** components modeling dependence on past forecast errors

*Key Studies:*
- Ediger & Akar (2007) applied ARIMA to forecast primary energy demand in Turkey, achieving reasonable accuracy for medium-term predictions
- Pappas et al. (2008) used ARIMA for electricity demand forecasting in Greece, highlighting limitations in capturing non-linear patterns
- Limitations: Assumes linearity, requires stationarity, struggles with complex patterns

**Seasonal ARIMA (SARIMA)**

Extensions of ARIMA to handle seasonal patterns (Box & Jenkins, 1970):
- Incorporates seasonal autoregressive and moving average terms
- Captures periodic fluctuations (daily, weekly, annual cycles)
- Widely used in energy forecasting due to strong seasonal patterns

*Key Studies:*
- Taylor (2003) demonstrated SARIMA effectiveness for short-term electricity load forecasting
- Yuan et al. (2014) compared SARIMA with exponential smoothing for energy demand prediction

**Exponential Smoothing Methods**

Holt-Winters and other exponential smoothing techniques provide alternatives to ARIMA:
- Simple, fast computation
- Automatically adapts to recent data
- Handles trend and seasonality

*Key Studies:*
- Taylor (2010) developed double-seasonal exponential smoothing for electricity demand
- Limitations: Less flexible than modern ML approaches

### 2.2.2 Regression-Based Methods

**Multiple Linear Regression**

Classical regression models relating energy consumption to explanatory variables:
- Temperature, humidity, economic indicators
- Calendar effects (holidays, day of week)
- Historical consumption patterns

*Key Studies:*
- Al-Hamadi & Soliman (2006) used multiple regression for long-term electric load forecasting in eastern Saudi Arabia
- Bianco et al. (2009) applied regression models to forecast electricity consumption in Italy

**Generalized Additive Models (GAM)**

Extensions allowing non-linear relationships while maintaining interpretability:
- Smooth functions of predictors
- Balance between flexibility and interpretation

## 2.3 Machine Learning Approaches to Energy Forecasting

### 2.3.1 Support Vector Machines (SVM)

SVMs have been successfully applied to energy forecasting:
- Non-linear regression through kernel functions
- Robust to overfitting in high-dimensional spaces
- Effective for short-term load forecasting

*Key Studies:*
- Mohandes (2002) applied SVM to monthly electric load forecasting in eastern Saudi Arabia
- Hong (2009) used SVM with genetic algorithm optimization for short-term load forecasting
- Chen et al. (2010) developed hybrid SVM models combining multiple kernels

### 2.3.2 Artificial Neural Networks (ANN)

Early neural network applications to energy forecasting:
- Multilayer perceptrons (MLP) for non-linear pattern recognition
- Backpropagation training
- Universal function approximation capability

*Key Studies:*
- Hippert et al. (2001) provided comprehensive review of ANN applications in short-term load forecasting
- Kalogirou (2000) applied ANN to energy systems modeling
- Limitations: Difficulty in training, prone to overfitting, limited temporal modeling

### 2.3.3 Random Forest and Decision Trees

Ensemble methods have gained popularity in energy forecasting:

**Random Forest:**
- Ensemble of decision trees with bootstrap aggregating
- Robust to overfitting
- Provides feature importance measures
- Handles non-linear relationships and interactions

*Key Studies:*
- Lahouar & Slama (2015) used Random Forest for short-term load forecasting, demonstrating superior performance over neural networks
- Dudek (2016) compared Random Forest with neural networks for short-term load forecasting
- Advantages: No extensive preprocessing required, handles missing data, provides uncertainty estimates

**Gradient Boosting Machines:**
- Sequential ensemble learning
- Corrects errors of previous models
- High predictive accuracy

### 2.3.4 XGBoost (Extreme Gradient Boosting)

Recent advances in gradient boosting have produced state-of-the-art results:
- Regularization to prevent overfitting
- Parallel processing for speed
- Handling of sparse data
- Built-in feature importance

*Key Studies:*
- Fan et al. (2018) applied XGBoost to short-term load forecasting, achieving superior accuracy compared to traditional methods
- Wang et al. (2019) used XGBoost with feature engineering for building energy prediction
- Advantages: Fast training, high accuracy, robust to outliers

## 2.4 Deep Learning for Time Series Forecasting

### 2.4.1 Recurrent Neural Networks (RNN)

RNNs introduced the ability to model sequential dependencies:
- Hidden states carry information across time steps
- Theoretical capability to capture long-term dependencies

*Limitations:*
- Vanishing/exploding gradient problems
- Difficulty learning long-term dependencies in practice

### 2.4.2 Long Short-Term Memory (LSTM)

LSTMs address RNN limitations through gating mechanisms:

**Architecture:**
- **Forget gate**: Decides what information to discard
- **Input gate**: Determines what new information to store
- **Output gate**: Controls what information to output
- **Cell state**: Carries long-term information

*Key Studies:*
- Kong et al. (2017) applied LSTM to short-term residential load forecasting, demonstrating superior performance over ARIMA and SVR
- Marino et al. (2016) compared LSTM with traditional methods for building energy prediction
- Zheng et al. (2017) developed hybrid LSTM models combining wavelet decomposition
- Advantages: Captures long-term dependencies, handles variable-length sequences, no manual feature engineering for temporal patterns

**Variants:**
- **Bidirectional LSTM**: Processes sequences in both directions
- **Stacked LSTM**: Multiple LSTM layers for hierarchical feature learning
- **Attention-based LSTM**: Focuses on relevant time steps

### 2.4.3 Gated Recurrent Units (GRU)

Simplified alternative to LSTM with fewer parameters:
- Combines forget and input gates
- Faster training with comparable performance

*Key Studies:*
- Chung et al. (2014) introduced GRU architecture
- Ozcanli et al. (2020) compared GRU with LSTM for energy forecasting

### 2.4.4 Convolutional Neural Networks (CNN)

1D CNNs for time series:
- Local pattern recognition through convolutional filters
- Parameter sharing across time
- Fast parallel computation

*Key Studies:*
- Amarasinghe et al. (2017) used CNN for energy demand forecasting
- Hybrid CNN-LSTM models combining spatial and temporal feature learning

### 2.4.5 Transformer Models

Recent attention-based architectures:
- Self-attention mechanisms
- Parallel processing of sequences
- State-of-the-art in many sequence tasks

*Key Studies:*
- Li et al. (2019) introduced Transformer for time series forecasting
- Temporal Fusion Transformer (Lim et al., 2020) specifically designed for forecasting

## 2.5 Feature Engineering for Energy Forecasting

### 2.5.1 Temporal Features

**Time-based decomposition:**
- Hour of day (capturing daily cycles)
- Day of week (weekday vs. weekend patterns)
- Month and season (annual seasonality)
- Holiday indicators

*Key Studies:*
- Amber et al. (2015) demonstrated importance of calendar variables for energy forecasting
- Cyclical encoding (sine/cosine transformations) to preserve periodicity

### 2.5.2 Lag Features

Historical consumption as predictors:
- Lag-24 hours (same hour previous day)
- Lag-168 hours (same hour previous week)
- Multiple lag values to capture various temporal dependencies

*Key Studies:*
- Khwaja et al. (2017) analyzed optimal lag selection for load forecasting
- Autocorrelation analysis for lag feature selection

### 2.5.3 Rolling Statistics

Aggregated historical patterns:
- Moving averages (smoothing short-term fluctuations)
- Rolling standard deviation (volatility measures)
- Exponentially weighted moving averages

*Applications:*
- Capture trend information
- Reduce noise in predictions
- Provide context for current consumption

### 2.5.4 Weather Features

Meteorological variables strongly influence energy consumption:
- **Temperature**: Primary driver of heating/cooling demand
- **Humidity**: Affects comfort and air conditioning load
- **Solar radiation**: Impacts cooling requirements
- **Wind speed**: Influences heating demand

*Key Studies:*
- Hong et al. (2016) Global Energy Forecasting Competition highlighted importance of weather data
- Dudek (2016) analyzed temperature-load relationship patterns

### 2.5.5 Economic and Social Features

- GDP and economic indicators
- Population density
- Electricity prices
- Special events and holidays

## 2.6 Hybrid and Ensemble Methods

### 2.6.1 Model Combination

Combining multiple models for improved accuracy:
- Simple averaging
- Weighted averaging based on validation performance
- Stacking (using meta-learner to combine base models)

*Key Studies:*
- Zhang (2003) proposed hybrid ARIMA-ANN models
- Tascikaraoglu & Uzunoglu (2014) developed ensemble forecasting framework
- Advantages: Reduces model uncertainty, leverages strengths of different approaches

### 2.6.2 Decomposition Methods

**Wavelet Transform:**
- Decomposes signal into different frequency components
- Allows modeling at multiple resolutions

**Empirical Mode Decomposition (EMD):**
- Data-driven decomposition
- Separates trend, seasonal, and noise components

*Key Studies:*
- Amjady & Keynia (2009) combined wavelet transform with neural networks
- Yu et al. (2015) used EMD with LSTM for load forecasting

## 2.7 Model Evaluation and Validation

### 2.7.1 Performance Metrics

**Common metrics in energy forecasting literature:**

1. **Mean Absolute Error (MAE)**
   - Interpretable in original units
   - Robust to outliers
   - Formula: MAE = (1/n) Σ|y_actual - y_predicted|

2. **Root Mean Squared Error (RMSE)**
   - Penalizes large errors more heavily
   - Widely used for comparison
   - Formula: RMSE = sqrt((1/n) Σ(y_actual - y_predicted)²)

3. **Mean Absolute Percentage Error (MAPE)**
   - Scale-independent
   - Interpretable as percentage error
   - Formula: MAPE = (100/n) Σ|(y_actual - y_predicted)/y_actual|
   - Limitation: Undefined for zero actual values

4. **R² Score (Coefficient of Determination)**
   - Proportion of variance explained
   - Range: 0 to 1 (higher is better)
   - Formula: R² = 1 - (SS_res / SS_tot)

*Key Studies:*
- Hong et al. (2016) established benchmarking standards for load forecasting competitions
- Hyndman & Koehler (2006) discussed appropriate error measures for forecasting

### 2.7.2 Validation Strategies

**Time Series Cross-Validation:**
- Respects temporal order
- Rolling window approach
- Expanding window approach

**Train-Validation-Test Split:**
- Chronological splitting
- Avoiding data leakage from future to past

*Key Studies:*
- Bergmeir & Benítez (2012) on cross-validation for time series
- Importance of out-of-sample testing

## 2.8 Applications in Developing Countries

### 2.8.1 Energy Forecasting in Africa

Limited but growing literature on African energy systems:
- Adom et al. (2012) forecasted energy demand in Ghana
- Suganthi & Samuel (2012) reviewed energy models for developing countries
- Challenges: Data scarcity, infrastructure limitations, rapid urbanization

### 2.8.2 Nigerian Energy Sector

**Specific studies on Nigeria:**
- Akinbami et al. (2001) modeled energy demand in Nigerian manufacturing
- Iwayemi (2008) analyzed Nigerian electricity sector reforms
- Okoro & Chikuni (2007) on power sector challenges

**Gaps in literature:**
- Limited application of modern ML/DL techniques to Nigerian energy data
- Lack of open datasets for research
- Need for context-specific forecasting models

## 2.9 Software Tools and Frameworks

### 2.9.1 Programming Languages and Libraries

**Python ecosystem:**
- **scikit-learn**: Machine learning algorithms, preprocessing
- **TensorFlow/Keras**: Deep learning frameworks
- **XGBoost**: Gradient boosting implementation
- **pandas**: Data manipulation
- **statsmodels**: Statistical modeling and time series analysis

**R ecosystem:**
- **forecast**: Comprehensive time series forecasting
- **caret**: Machine learning toolkit
- **tidyverse**: Data manipulation and visualization

### 2.9.2 Specialized Forecasting Libraries

- **Prophet** (Facebook): Automated forecasting for business time series
- **NeuralProphet**: Neural network extension of Prophet
- **PyTorch Forecasting**: Deep learning for time series
- **GluonTS** (Amazon): Probabilistic time series modeling

## 2.10 Research Gaps and Opportunities

Based on the literature review, several gaps and opportunities emerge:

### 2.10.1 Identified Gaps

1. **Limited comparative studies**: Few comprehensive comparisons of classical ML vs. deep learning for energy forecasting

2. **Feature engineering**: Lack of systematic studies on optimal feature combinations

3. **Nigerian context**: Minimal research applying modern techniques to Nigerian energy data

4. **Deployment focus**: Most studies focus on accuracy; fewer address practical deployment

5. **Uncertainty quantification**: Limited work on prediction intervals and confidence estimation

6. **Interpretability**: Trade-off between accuracy (deep learning) and interpretability (classical methods) not well addressed

### 2.10.2 Opportunities for This Research

1. **Systematic comparison**: Implement and compare multiple algorithms (Linear Regression, Random Forest, XGBoost, LSTM) on same dataset

2. **Comprehensive feature engineering**: Explore temporal features, lag variables, rolling statistics systematically

3. **Production deployment**: Create fully deployable system with API and dashboard

4. **Open-source contribution**: Provide replicable code and documentation for Nigerian researchers

5. **Educational resource**: Develop learning materials for data science education at FUOYE

## 2.11 Theoretical Framework

This research is grounded in several theoretical foundations:

### 2.11.1 Statistical Learning Theory

- Bias-variance tradeoff
- Overfitting and regularization
- Cross-validation and model selection

### 2.11.2 Time Series Analysis

- Stationarity and trend analysis
- Autocorrelation and partial autocorrelation
- Seasonal decomposition

### 2.11.3 Machine Learning Principles

- Supervised learning paradigm
- Feature representation and engineering
- Ensemble learning theory

### 2.11.4 Deep Learning Theory

- Universal approximation theorem
- Backpropagation through time
- Gradient-based optimization

## 2.12 Summary

This literature review has covered:
- Traditional statistical methods (ARIMA, exponential smoothing)
- Machine learning approaches (SVM, Random Forest, XGBoost)
- Deep learning architectures (LSTM, GRU, CNN, Transformers)
- Feature engineering strategies
- Evaluation methodologies
- Applications in developing countries
- Research gaps and opportunities

The review reveals that while energy forecasting has been extensively studied, opportunities exist for:
1. Comprehensive comparison of methods
2. Application to Nigerian context
3. Production-ready deployment
4. Open-source educational resources

The following chapters will address these opportunities through systematic implementation and evaluation of multiple forecasting models.

## References

(Note: This is a representative sample of key references. Full bibliography would include 50+ sources.)

1. Amarasinghe, K., Marino, D. L., & Manic, M. (2017). Deep neural networks for energy load forecasting. *IEEE Symposium Series on Computational Intelligence*.

2. Box, G. E., & Jenkins, G. M. (1970). *Time series analysis: Forecasting and control*. Holden-Day.

3. Chen, B. J., Chang, M. W., & Lin, C. J. (2004). Load forecasting using support vector machines. *IEEE Transactions on Power Systems*, 19(6), 1784-1792.

4. Dudek, G. (2016). Pattern-based local linear regression models for short-term load forecasting. *Electric Power Systems Research*, 130, 139-147.

5. Fan, C., Xiao, F., & Wang, S. (2014). Development of prediction models for next-day building energy consumption and peak power demand using data mining techniques. *Applied Energy*, 127, 1-10.

6. Hippert, H. S., Pedreira, C. E., & Souza, R. C. (2001). Neural networks for short-term load forecasting: A review and evaluation. *IEEE Transactions on Power Systems*, 16(1), 44-55.

7. Hong, T., Pinson, P., Fan, S., Zareipour, H., Troccoli, A., & Hyndman, R. J. (2016). Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond. *International Journal of Forecasting*, 32(3), 896-913.

8. Kong, W., Dong, Z. Y., Jia, Y., Hill, D. J., Xu, Y., & Zhang, Y. (2017). Short-term residential load forecasting based on LSTM recurrent neural network. *IEEE Transactions on Smart Grid*, 10(1), 841-851.

9. Lahouar, A., & Slama, J. B. H. (2015). Day-ahead load forecast using random forest and expert input selection. *Energy Conversion and Management*, 103, 1040-1051.

10. Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). Temporal fusion transformers for interpretable multi-horizon time series forecasting. *International Journal of Forecasting*, 37(4), 1748-1764.

11. Marino, D. L., Amarasinghe, K., & Manic, M. (2016). Building energy load forecasting using deep neural networks. *IEEE Industrial Electronics Society Conference*.

12. Taylor, J. W. (2003). Short-term electricity demand forecasting using double seasonal exponential smoothing. *Journal of the Operational Research Society*, 54(8), 799-805.

13. Wang, Z., Hong, T., & Piette, M. A. (2020). Building thermal load prediction through shallow machine learning and deep learning. *Applied Energy*, 263, 114683.

14. Yu, L., Wang, S., & Lai, K. K. (2005). A novel nonlinear ensemble forecasting model incorporating GLAR and ANN for foreign exchange rates. *Computers & Operations Research*, 32(10), 2523-2541.

15. Zheng, J., Xu, C., Zhang, Z., & Li, X. (2017). Electric load forecasting in smart grids using long-short-term-memory based recurrent neural network. *Information Sciences and Systems*, 1-6.

---

**Next Chapter: [Methodology](../thesis/methodology.md)**
