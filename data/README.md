# Data Directory

## Overview

This directory contains all data files used in the Energy Consumption Forecasting project.

## Directory Structure

```
data/
├── raw/                # Original, unmodified data
├── processed/          # Cleaned and preprocessed data
└── external/           # External data sources (weather, holidays, etc.)
```

## Data Sources

### Energy Consumption Data

**Description:** Historical hourly energy consumption measurements

**Source:** [Specify your data source]
- Option 1: Kaggle datasets (e.g., UCI ML Repository, ENTSO-E)
- Option 2: Local utility company data
- Option 3: Simulated/synthetic data for demonstration

**Features:**
- `timestamp`: Date and time of measurement (datetime)
- `energy_consumption`: Energy consumption in kWh (float)
- `temperature`: Ambient temperature in Celsius (float)
- `humidity`: Relative humidity percentage (float)
- `wind_speed`: Wind speed in m/s (float) - optional
- `cloud_cover`: Cloud coverage percentage (float) - optional

**Time Period:** [Specify start and end dates]
**Frequency:** Hourly
**Total Records:** [Specify number of records]

### Weather Data

**Description:** Meteorological observations corresponding to energy consumption timestamps

**Source:** [Specify weather data source]
- Option 1: OpenWeatherMap API
- Option 2: NOAA Climate Data
- Option 3: Local weather station

**Features:**
- `timestamp`: Date and time
- `temperature`: Temperature in Celsius
- `humidity`: Relative humidity (%)
- `pressure`: Atmospheric pressure (hPa)
- `wind_speed`: Wind speed (m/s)
- `wind_direction`: Wind direction (degrees)
- `cloud_cover`: Cloud coverage (%)
- `precipitation`: Precipitation amount (mm)

### Holiday Calendar

**Description:** Nigerian public holidays and special events

**Source:** Nigerian government calendar

**Format:** CSV with columns:
- `date`: Holiday date
- `name`: Holiday name
- `type`: Holiday type (national, state, religious)

## Data Acquisition

### Using Synthetic Data (For Demonstration)

If you don't have access to real energy consumption data, you can generate synthetic data:

```bash
python scripts/generate_sample_data.py --start-date 2020-01-01 --end-date 2023-12-31 --output data/raw/energy_data.csv
```

### Using Real Data

#### Option 1: UCI Machine Learning Repository

Download the Individual Household Electric Power Consumption dataset:
```bash
wget https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip
unzip household_power_consumption.zip -d data/raw/
```

#### Option 2: Kaggle Datasets

1. Install Kaggle CLI: `pip install kaggle`
2. Configure API credentials
3. Download dataset:
```bash
kaggle datasets download -d robikscube/hourly-energy-consumption
unzip hourly-energy-consumption.zip -d data/raw/
```

#### Option 3: OpenWeatherMap API

For weather data:
```bash
python scripts/fetch_weather_data.py --api-key YOUR_API_KEY --location "Oye-Ekiti,NG"
```

## Data Processing Pipeline

1. **Raw Data:** Original data as received from source
2. **Cleaning:** Remove duplicates, handle missing values
3. **Preprocessing:** Normalize/standardize features
4. **Feature Engineering:** Create temporal features, lag features, rolling statistics
5. **Processed Data:** Final dataset ready for modeling

## Data Files

### raw/
- `energy_data.csv` - Original energy consumption data
- `weather_data.csv` - Weather observations
- `holidays.csv` - Holiday calendar

### processed/
- `processed_data.csv` - Cleaned data
- `features.csv` - Data with engineered features
- `train_data.csv` - Training set
- `val_data.csv` - Validation set
- `test_data.csv` - Test set

### external/
- `nigerian_holidays.csv` - Nigerian public holidays
- `economic_indicators.csv` - Optional economic data

## Data Quality

### Missing Values
- Handle using interpolation for time series
- Forward/backward fill for short gaps
- Drop records with excessive missing values

### Outliers
- Detect using IQR method or Z-score
- Investigate causes (measurement errors, special events)
- Cap or remove extreme outliers

### Data Validation
- Check timestamp continuity
- Verify value ranges
- Ensure data types are correct
- Validate relationships between features

## Privacy and Ethics

- Ensure data usage complies with privacy regulations
- Anonymize any personally identifiable information
- Cite data sources appropriately
- Respect data licenses and terms of use

## Sample Data Preview

```python
import pandas as pd

# Load data
df = pd.read_csv('data/raw/energy_data.csv', parse_dates=['timestamp'])

# Preview
print(df.head())
print(df.info())
print(df.describe())
```

Expected output:
```
            timestamp  energy_consumption  temperature  humidity
0 2020-01-01 00:00:00              1050.5         20.3      65.2
1 2020-01-01 01:00:00              1020.3         19.8      66.1
2 2020-01-01 02:00:00              1005.7         19.2      67.0
3 2020-01-01 03:00:00               995.2         18.7      68.2
4 2020-01-01 04:00:00               990.8         18.5      69.0
```

## Recommended Datasets

For academic projects, consider these publicly available datasets:

1. **UCI Household Power Consumption**
   - URL: https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption
   - Size: 2M+ records
   - Period: 2006-2010

2. **Kaggle Hourly Energy Consumption**
   - URL: https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption
   - Multiple regions (US)
   - Hourly frequency

3. **ENTSO-E Transparency Platform**
   - URL: https://transparency.entsoe.eu/
   - European electricity data
   - Requires free registration

4. **Global Energy Forecasting Competition**
   - URL: http://www.drhongtao.com/gefcom
   - Competition datasets
   - Well-documented

## Citation

If using publicly available datasets, cite appropriately:

```bibtex
@misc{uci_power_consumption,
  author = {Georges Hebrail and Alice Berard},
  title = {Individual Household Electric Power Consumption Data Set},
  year = {2012},
  publisher = {UCI Machine Learning Repository},
  url = {https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption}
}
```

## Contact

For questions about data:
- Email: [your.email@fuoye.edu.ng]
- GitHub: [your-github-username]

---

**Federal University of Technology, Oye-Ekiti (FUOYE)**
Department of Computer Science
BSc Undergraduate Thesis Project
