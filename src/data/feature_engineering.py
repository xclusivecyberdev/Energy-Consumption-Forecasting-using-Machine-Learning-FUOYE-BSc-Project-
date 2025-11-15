"""
Feature Engineering Module
Energy Consumption Forecasting - FUOYE BSc Project

This module creates features for energy consumption forecasting including:
- Temporal features (hour, day, month, etc.)
- Lag features
- Rolling statistics
- Cyclical encoding
"""

import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EnergyFeatureEngineer:
    """
    Feature engineering for energy consumption forecasting.

    Creates time-based features, lag features, and rolling statistics.
    """

    def __init__(self, config_path='configs/config.yaml'):
        """
        Initialize the feature engineer.

        Args:
            config_path (str): Path to configuration file
        """
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self):
        """Load configuration from YAML file."""
        config_path = Path(self.config_path)
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Configuration loaded from {config_path}")
            return config
        else:
            logger.warning(f"Config file not found. Using defaults.")
            return {}

    def create_temporal_features(self, df):
        """
        Create time-based features from timestamp index.

        Args:
            df (pd.DataFrame): Input dataframe with datetime index

        Returns:
            pd.DataFrame: Dataframe with temporal features added
        """
        logger.info("Creating temporal features...")

        df = df.copy()

        # Extract time components
        df['hour'] = df.index.hour
        df['day_of_week'] = df.index.dayofweek
        df['day_of_month'] = df.index.day
        df['day_of_year'] = df.index.dayofyear
        df['week_of_year'] = df.index.isocalendar().week
        df['month'] = df.index.month
        df['quarter'] = df.index.quarter
        df['year'] = df.index.year

        # Boolean features
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_month_start'] = df.index.is_month_start.astype(int)
        df['is_month_end'] = df.index.is_month_end.astype(int)
        df['is_quarter_start'] = df.index.is_quarter_start.astype(int)
        df['is_quarter_end'] = df.index.is_quarter_end.astype(int)

        # Season (0: Winter, 1: Spring, 2: Summer, 3: Fall)
        df['season'] = ((df['month'] % 12 + 3) // 3) % 4

        logger.info(f"Created {13} temporal features")
        return df

    def create_cyclical_features(self, df, columns=None):
        """
        Create cyclical features using sine/cosine transformation.

        This preserves the cyclical nature of time features.

        Args:
            df (pd.DataFrame): Input dataframe
            columns (dict): Dictionary mapping column names to their max values
                          e.g., {'hour': 24, 'day_of_week': 7, 'month': 12}

        Returns:
            pd.DataFrame: Dataframe with cyclical features added
        """
        logger.info("Creating cyclical features...")

        if columns is None:
            columns = {
                'hour': 24,
                'day_of_week': 7,
                'month': 12,
                'day_of_year': 365
            }

        df = df.copy()

        for col, max_val in columns.items():
            if col in df.columns:
                df[f'{col}_sin'] = np.sin(2 * np.pi * df[col] / max_val)
                df[f'{col}_cos'] = np.cos(2 * np.pi * df[col] / max_val)

        logger.info(f"Created {len(columns) * 2} cyclical features")
        return df

    def create_lag_features(self, df, target_col='energy_consumption', lags=None):
        """
        Create lag features from target variable.

        Args:
            df (pd.DataFrame): Input dataframe
            target_col (str): Name of target column
            lags (list): List of lag periods (in hours)

        Returns:
            pd.DataFrame: Dataframe with lag features added
        """
        logger.info("Creating lag features...")

        if lags is None:
            # Default lags: 1h, 24h (1 day), 168h (1 week), 720h (~1 month)
            lags = [1, 24, 168, 720]

        df = df.copy()

        for lag in lags:
            df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)

        # Remove rows with NaN values created by lagging
        initial_rows = len(df)
        df = df.dropna()
        logger.info(f"Created {len(lags)} lag features. "
                   f"Dropped {initial_rows - len(df)} rows due to NaN values.")

        return df

    def create_rolling_features(self, df, target_col='energy_consumption',
                               windows=None, statistics=None):
        """
        Create rolling window statistics features.

        Args:
            df (pd.DataFrame): Input dataframe
            target_col (str): Name of target column
            windows (list): List of window sizes (in hours)
            statistics (list): List of statistics to compute ('mean', 'std', 'min', 'max')

        Returns:
            pd.DataFrame: Dataframe with rolling features added
        """
        logger.info("Creating rolling window features...")

        if windows is None:
            windows = [6, 12, 24, 168]  # 6h, 12h, 24h, 1 week

        if statistics is None:
            statistics = ['mean', 'std', 'min', 'max']

        df = df.copy()
        feature_count = 0

        for window in windows:
            for stat in statistics:
                col_name = f'{target_col}_rolling_{window}_{stat}'

                if stat == 'mean':
                    df[col_name] = df[target_col].rolling(window=window).mean()
                elif stat == 'std':
                    df[col_name] = df[target_col].rolling(window=window).std()
                elif stat == 'min':
                    df[col_name] = df[target_col].rolling(window=window).min()
                elif stat == 'max':
                    df[col_name] = df[target_col].rolling(window=window).max()

                feature_count += 1

        # Remove rows with NaN values
        initial_rows = len(df)
        df = df.dropna()
        logger.info(f"Created {feature_count} rolling features. "
                   f"Dropped {initial_rows - len(df)} rows due to NaN values.")

        return df

    def create_difference_features(self, df, target_col='energy_consumption', periods=None):
        """
        Create differencing features to capture change over time.

        Args:
            df (pd.DataFrame): Input dataframe
            target_col (str): Name of target column
            periods (list): List of periods for differencing

        Returns:
            pd.DataFrame: Dataframe with difference features added
        """
        logger.info("Creating difference features...")

        if periods is None:
            periods = [1, 24, 168]  # 1h, 1 day, 1 week

        df = df.copy()

        for period in periods:
            df[f'{target_col}_diff_{period}'] = df[target_col].diff(period)

        initial_rows = len(df)
        df = df.dropna()
        logger.info(f"Created {len(periods)} difference features. "
                   f"Dropped {initial_rows - len(df)} rows due to NaN values.")

        return df

    def create_interaction_features(self, df, feature_pairs=None):
        """
        Create interaction features between existing features.

        Args:
            df (pd.DataFrame): Input dataframe
            feature_pairs (list): List of tuples of feature pairs to interact

        Returns:
            pd.DataFrame: Dataframe with interaction features added
        """
        logger.info("Creating interaction features...")

        if feature_pairs is None:
            # Example interactions
            feature_pairs = [
                ('hour', 'day_of_week'),
                ('temperature', 'hour'),
            ]

        df = df.copy()
        feature_count = 0

        for feat1, feat2 in feature_pairs:
            if feat1 in df.columns and feat2 in df.columns:
                df[f'{feat1}_x_{feat2}'] = df[feat1] * df[feat2]
                feature_count += 1

        logger.info(f"Created {feature_count} interaction features")
        return df

    def feature_engineering_pipeline(self, df, target_col='energy_consumption'):
        """
        Run complete feature engineering pipeline.

        Args:
            df (pd.DataFrame): Input dataframe
            target_col (str): Name of target column

        Returns:
            pd.DataFrame: Dataframe with all engineered features
        """
        logger.info("Starting feature engineering pipeline...")

        # Create temporal features
        df = self.create_temporal_features(df)

        # Create cyclical features
        df = self.create_cyclical_features(df)

        # Create lag features
        df = self.create_lag_features(df, target_col=target_col)

        # Create rolling features
        df = self.create_rolling_features(df, target_col=target_col)

        # Create difference features
        df = self.create_difference_features(df, target_col=target_col)

        # Create interaction features
        df = self.create_interaction_features(df)

        logger.info(f"Feature engineering completed! "
                   f"Final shape: {df.shape}")
        logger.info(f"Total features: {df.shape[1]}")

        return df

    def get_feature_list(self, df, exclude_target=True, target_col='energy_consumption'):
        """
        Get list of feature columns.

        Args:
            df (pd.DataFrame): Input dataframe
            exclude_target (bool): Whether to exclude target column
            target_col (str): Name of target column

        Returns:
            list: List of feature column names
        """
        features = df.columns.tolist()

        if exclude_target and target_col in features:
            features.remove(target_col)

        return features


def main():
    """Main function for standalone execution."""
    # Load processed data
    data_path = Path('data/processed/processed_data.csv')

    if not data_path.exists():
        logger.error(f"Processed data not found at {data_path}")
        logger.info("Please run preprocessor.py first!")
        return

    df = pd.read_csv(data_path, parse_dates=['timestamp'], index_col='timestamp')
    logger.info(f"Loaded data with shape: {df.shape}")

    # Initialize feature engineer
    feature_engineer = EnergyFeatureEngineer()

    # Run feature engineering pipeline
    df_features = feature_engineer.feature_engineering_pipeline(df)

    # Save features
    output_path = Path('data/processed/features.csv')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_features.to_csv(output_path)

    logger.info(f"Engineered features saved to {output_path}")
    logger.info(f"Feature columns: {df_features.columns.tolist()}")


if __name__ == "__main__":
    main()
