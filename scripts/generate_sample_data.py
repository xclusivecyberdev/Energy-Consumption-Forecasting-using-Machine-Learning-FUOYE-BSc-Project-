"""
Sample Data Generation Script
Energy Consumption Forecasting - FUOYE BSc Project

Generates synthetic energy consumption data for demonstration and testing purposes.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import argparse


def generate_energy_data(start_date='2020-01-01', end_date='2023-12-31',
                        freq='H', output_path='data/raw/energy_data.csv'):
    """
    Generate synthetic energy consumption data.

    Args:
        start_date (str): Start date in 'YYYY-MM-DD' format
        end_date (str): End date in 'YYYY-MM-DD' format
        freq (str): Frequency ('H' for hourly, 'D' for daily)
        output_path (str): Output file path
    """
    print(f"Generating synthetic energy consumption data...")
    print(f"Period: {start_date} to {end_date}")
    print(f"Frequency: {freq}")

    # Create timestamp range
    timestamps = pd.date_range(start=start_date, end=end_date, freq=freq)
    n = len(timestamps)

    print(f"Total records: {n:,}")

    # Set random seed for reproducibility
    np.random.seed(42)

    # Generate base consumption (around 1000 kWh)
    base_consumption = 1000

    # Daily pattern (higher during day, lower at night)
    hourly_pattern = 200 * np.sin(np.arange(n) * 2 * np.pi / 24 - np.pi/2)

    # Weekly pattern (lower on weekends)
    weekly_pattern = -50 * (pd.Series(timestamps).dt.dayofweek >= 5).values

    # Annual pattern (higher in summer and winter for cooling/heating)
    annual_pattern = 100 * np.sin(np.arange(n) * 2 * np.pi / (365 * 24))

    # Trend (gradual increase over time)
    trend = np.linspace(0, 100, n)

    # Random noise
    noise = 50 * np.random.randn(n)

    # Combine all patterns
    energy_consumption = (base_consumption +
                         hourly_pattern +
                         weekly_pattern +
                         annual_pattern +
                         trend +
                         noise)

    # Ensure non-negative values
    energy_consumption = np.maximum(energy_consumption, 0)

    # Generate temperature data (correlated with energy consumption)
    # Base temperature varies seasonally
    base_temp = 25 + 5 * np.sin(np.arange(n) * 2 * np.pi / (365 * 24))
    # Daily variation
    temp_daily = 3 * np.sin(np.arange(n) * 2 * np.pi / 24)
    # Random variation
    temp_noise = 2 * np.random.randn(n)
    temperature = base_temp + temp_daily + temp_noise

    # Generate humidity data
    base_humidity = 60
    humidity_seasonal = 10 * np.cos(np.arange(n) * 2 * np.pi / (365 * 24))
    humidity_noise = 5 * np.random.randn(n)
    humidity = base_humidity + humidity_seasonal + humidity_noise
    humidity = np.clip(humidity, 0, 100)  # Keep between 0-100%

    # Generate wind speed data
    wind_speed = np.abs(5 + 3 * np.random.randn(n))
    wind_speed = np.clip(wind_speed, 0, 30)

    # Generate cloud cover data
    cloud_cover = np.abs(50 + 30 * np.random.randn(n))
    cloud_cover = np.clip(cloud_cover, 0, 100)

    # Create DataFrame
    df = pd.DataFrame({
        'timestamp': timestamps,
        'energy_consumption': energy_consumption,
        'temperature': temperature,
        'humidity': humidity,
        'wind_speed': wind_speed,
        'cloud_cover': cloud_cover
    })

    # Introduce some missing values (2% randomly)
    missing_ratio = 0.02
    missing_count = int(n * missing_ratio)
    missing_indices = np.random.choice(df.index, size=missing_count, replace=False)
    df.loc[missing_indices, 'energy_consumption'] = np.nan

    # Round values
    df['energy_consumption'] = df['energy_consumption'].round(2)
    df['temperature'] = df['temperature'].round(1)
    df['humidity'] = df['humidity'].round(1)
    df['wind_speed'] = df['wind_speed'].round(1)
    df['cloud_cover'] = df['cloud_cover'].round(1)

    # Create output directory if it doesn't exist
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save to CSV
    df.to_csv(output_path, index=False)

    print(f"\nData generation complete!")
    print(f"Output saved to: {output_path}")
    print(f"\nData summary:")
    print(f"- Total records: {len(df):,}")
    print(f"- Missing values: {df['energy_consumption'].isna().sum():,} ({missing_ratio*100:.1f}%)")
    print(f"- Energy consumption range: {df['energy_consumption'].min():.2f} - {df['energy_consumption'].max():.2f} kWh")
    print(f"- Temperature range: {df['temperature'].min():.1f} - {df['temperature'].max():.1f} °C")
    print(f"- Humidity range: {df['humidity'].min():.1f} - {df['humidity'].max():.1f} %")

    print("\nFirst 5 rows:")
    print(df.head())

    return df


def generate_holidays_data(output_path='data/external/nigerian_holidays.csv'):
    """
    Generate Nigerian holidays data.

    Args:
        output_path (str): Output file path
    """
    print("\nGenerating Nigerian holidays data...")

    # Nigerian public holidays (approximate dates)
    holidays = [
        # 2020
        ('2020-01-01', 'New Year\'s Day', 'National'),
        ('2020-04-10', 'Good Friday', 'Religious'),
        ('2020-04-13', 'Easter Monday', 'Religious'),
        ('2020-05-01', 'Workers\' Day', 'National'),
        ('2020-05-24', 'Eid al-Fitr', 'Religious'),
        ('2020-06-12', 'Democracy Day', 'National'),
        ('2020-07-31', 'Eid al-Adha', 'Religious'),
        ('2020-10-01', 'Independence Day', 'National'),
        ('2020-12-25', 'Christmas Day', 'Religious'),
        ('2020-12-26', 'Boxing Day', 'Religious'),

        # 2021
        ('2021-01-01', 'New Year\'s Day', 'National'),
        ('2021-04-02', 'Good Friday', 'Religious'),
        ('2021-04-05', 'Easter Monday', 'Religious'),
        ('2021-05-01', 'Workers\' Day', 'National'),
        ('2021-05-13', 'Eid al-Fitr', 'Religious'),
        ('2021-06-12', 'Democracy Day', 'National'),
        ('2021-07-20', 'Eid al-Adha', 'Religious'),
        ('2021-10-01', 'Independence Day', 'National'),
        ('2021-12-25', 'Christmas Day', 'Religious'),
        ('2021-12-26', 'Boxing Day', 'Religious'),

        # 2022
        ('2022-01-01', 'New Year\'s Day', 'National'),
        ('2022-04-15', 'Good Friday', 'Religious'),
        ('2022-04-18', 'Easter Monday', 'Religious'),
        ('2022-05-01', 'Workers\' Day', 'National'),
        ('2022-05-02', 'Eid al-Fitr', 'Religious'),
        ('2022-06-12', 'Democracy Day', 'National'),
        ('2022-07-09', 'Eid al-Adha', 'Religious'),
        ('2022-10-01', 'Independence Day', 'National'),
        ('2022-12-25', 'Christmas Day', 'Religious'),
        ('2022-12-26', 'Boxing Day', 'Religious'),

        # 2023
        ('2023-01-01', 'New Year\'s Day', 'National'),
        ('2023-04-07', 'Good Friday', 'Religious'),
        ('2023-04-10', 'Easter Monday', 'Religious'),
        ('2023-04-21', 'Eid al-Fitr', 'Religious'),
        ('2023-05-01', 'Workers\' Day', 'National'),
        ('2023-06-12', 'Democracy Day', 'National'),
        ('2023-06-28', 'Eid al-Adha', 'Religious'),
        ('2023-10-01', 'Independence Day', 'National'),
        ('2023-12-25', 'Christmas Day', 'Religious'),
        ('2023-12-26', 'Boxing Day', 'Religious'),
    ]

    df_holidays = pd.DataFrame(holidays, columns=['date', 'name', 'type'])
    df_holidays['date'] = pd.to_datetime(df_holidays['date'])

    # Create output directory
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save to CSV
    df_holidays.to_csv(output_path, index=False)

    print(f"Holidays data saved to: {output_path}")
    print(f"Total holidays: {len(df_holidays)}")

    return df_holidays


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Generate synthetic energy consumption data for FUOYE project'
    )
    parser.add_argument(
        '--start-date',
        type=str,
        default='2020-01-01',
        help='Start date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--end-date',
        type=str,
        default='2023-12-31',
        help='End date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--freq',
        type=str,
        default='H',
        help='Frequency (H=hourly, D=daily)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='data/raw/energy_data.csv',
        help='Output file path'
    )

    args = parser.parse_args()

    # Generate energy data
    generate_energy_data(
        start_date=args.start_date,
        end_date=args.end_date,
        freq=args.freq,
        output_path=args.output
    )

    # Generate holidays data
    generate_holidays_data()

    print("\n" + "="*60)
    print("Data generation complete!")
    print("="*60)
    print("\nYou can now proceed with data preprocessing:")
    print("  python src/data/preprocessor.py")
    print("\nOr start exploring in Jupyter:")
    print("  jupyter notebook notebooks/01_data_exploration.ipynb")


if __name__ == '__main__':
    main()
