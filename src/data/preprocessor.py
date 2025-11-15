"""
Data Preprocessing Module
Energy Consumption Forecasting - FUOYE BSc Project

This module handles data preprocessing including:
- Loading raw data
- Handling missing values
- Outlier detection and treatment
- Data normalization/standardization
- Train-test splitting
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import yaml
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EnergyDataPreprocessor:
    """
    Preprocessor for energy consumption data.

    Handles data loading, cleaning, and transformation for energy forecasting tasks.
    """

    def __init__(self, config_path='configs/config.yaml'):
        """
        Initialize the preprocessor.

        Args:
            config_path (str): Path to configuration file
        """
        self.config_path = config_path
        self.config = self._load_config()
        self.scaler = None

    def _load_config(self):
        """Load configuration from YAML file."""
        config_path = Path(self.config_path)
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Configuration loaded from {config_path}")
            return config
        else:
            logger.warning(f"Config file not found at {config_path}. Using defaults.")
            return {}

    def load_data(self, file_path=None):
        """
        Load energy consumption data from CSV file.

        Args:
            file_path (str): Path to data file. If None, uses config path.

        Returns:
            pd.DataFrame: Loaded data
        """
        if file_path is None:
            file_path = self.config.get('data', {}).get('raw_data_path',
                                                         'data/raw/energy_data.csv')

        file_path = Path(file_path)

        if not file_path.exists():
            logger.error(f"Data file not found: {file_path}")
            raise FileNotFoundError(f"Data file not found: {file_path}")

        # Load data
        df = pd.read_csv(file_path)

        # Parse timestamp if exists
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.set_index('timestamp')

        logger.info(f"Data loaded successfully. Shape: {df.shape}")
        return df

    def handle_missing_values(self, df, method='interpolate'):
        """
        Handle missing values in the dataset.

        Args:
            df (pd.DataFrame): Input dataframe
            method (str): Method to handle missing values
                         ('interpolate', 'ffill', 'bfill', 'drop', 'mean')

        Returns:
            pd.DataFrame: Dataframe with missing values handled
        """
        missing_before = df.isnull().sum().sum()
        logger.info(f"Missing values before treatment: {missing_before}")

        if method == 'interpolate':
            df = df.interpolate(method='time', limit_direction='both')
        elif method == 'ffill':
            df = df.fillna(method='ffill')
        elif method == 'bfill':
            df = df.fillna(method='bfill')
        elif method == 'drop':
            df = df.dropna()
        elif method == 'mean':
            df = df.fillna(df.mean())
        else:
            raise ValueError(f"Unknown method: {method}")

        missing_after = df.isnull().sum().sum()
        logger.info(f"Missing values after treatment: {missing_after}")

        return df

    def remove_outliers(self, df, columns=None, method='iqr', threshold=1.5):
        """
        Detect and remove outliers from specified columns.

        Args:
            df (pd.DataFrame): Input dataframe
            columns (list): Columns to check for outliers. If None, checks all numeric.
            method (str): Method to detect outliers ('iqr', 'zscore')
            threshold (float): Threshold for outlier detection

        Returns:
            pd.DataFrame: Dataframe with outliers removed
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        rows_before = len(df)

        for col in columns:
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                df = df[z_scores < threshold]

        rows_after = len(df)
        logger.info(f"Outliers removed: {rows_before - rows_after} rows "
                   f"({(rows_before - rows_after) / rows_before * 100:.2f}%)")

        return df

    def normalize_data(self, df, columns=None, method='standard'):
        """
        Normalize/standardize numerical columns.

        Args:
            df (pd.DataFrame): Input dataframe
            columns (list): Columns to normalize. If None, normalizes all numeric.
            method (str): Normalization method ('standard', 'minmax')

        Returns:
            pd.DataFrame: Normalized dataframe
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown normalization method: {method}")

        df_scaled = df.copy()
        df_scaled[columns] = self.scaler.fit_transform(df[columns])

        logger.info(f"Data normalized using {method} scaling")
        return df_scaled

    def train_test_split_temporal(self, df, test_size=0.2, val_size=0.1):
        """
        Split data into train, validation, and test sets (temporal order preserved).

        Args:
            df (pd.DataFrame): Input dataframe
            test_size (float): Proportion of data for test set
            val_size (float): Proportion of data for validation set

        Returns:
            tuple: (train_df, val_df, test_df)
        """
        n = len(df)
        test_idx = int(n * (1 - test_size))
        val_idx = int(test_idx * (1 - val_size))

        train_df = df.iloc[:val_idx]
        val_df = df.iloc[val_idx:test_idx]
        test_df = df.iloc[test_idx:]

        logger.info(f"Data split - Train: {len(train_df)}, "
                   f"Val: {len(val_df)}, Test: {len(test_df)}")

        return train_df, val_df, test_df

    def preprocess_pipeline(self, df, remove_outliers=True, normalize=True):
        """
        Run complete preprocessing pipeline.

        Args:
            df (pd.DataFrame): Input dataframe
            remove_outliers (bool): Whether to remove outliers
            normalize (bool): Whether to normalize data

        Returns:
            pd.DataFrame: Preprocessed dataframe
        """
        logger.info("Starting preprocessing pipeline...")

        # Handle missing values
        df = self.handle_missing_values(df, method='interpolate')

        # Remove outliers if requested
        if remove_outliers:
            df = self.remove_outliers(df, method='iqr', threshold=1.5)

        # Normalize if requested
        if normalize:
            df = self.normalize_data(df, method='standard')

        logger.info("Preprocessing pipeline completed!")
        return df

    def save_processed_data(self, df, output_path=None):
        """
        Save processed data to CSV file.

        Args:
            df (pd.DataFrame): Dataframe to save
            output_path (str): Output file path
        """
        if output_path is None:
            output_path = self.config.get('data', {}).get('processed_data_path',
                                                          'data/processed/processed_data.csv')

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(output_path)
        logger.info(f"Processed data saved to {output_path}")


def main():
    """Main function for standalone execution."""
    # Initialize preprocessor
    preprocessor = EnergyDataPreprocessor()

    # Load data
    df = preprocessor.load_data()

    # Run preprocessing pipeline
    df_processed = preprocessor.preprocess_pipeline(df)

    # Save processed data
    preprocessor.save_processed_data(df_processed)

    print("Data preprocessing completed successfully!")


if __name__ == "__main__":
    main()
