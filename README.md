# Predicting Power Grid Stress Events Using Weather and Electricity Demand Data

Electric power grids must continuously balance electricity supply and demand, and periods of unusually high demand can create operational stress that increases costs and reliability risk. These events are often driven by extreme temperatures, seasonal consumption patterns, and recurring temporal effects such as hour of day or day of week. From a business perspective, utilities and grid operators benefit from anticipating these stress periods so they can better allocate reserves, schedule generation, and reduce the likelihood of outages or expensive peak responses.

This project develops a model that predicts grid stress events using historical electricity demand and weather data. A grid stress event is defined as an hour in which electricity demand exceeds the 95th percentile of historical demand. Rather than treating this as a traditional forecasting problem, the project frames it as a binary classification task that predicts the probability that a given hour will fall into this high demand category.

## Architecture

The modeling approach uses a hybrid neural network architecture designed for mixed sequential and tabular data. The model has two parallel branches that are fused together for final prediction:

```
┌─────────────────────────┐     ┌───────────────────────────┐
│     RNN Branch (GRU)    │     │      FC Branch (MLP)      │
│                         │     │                           │
│  Input: 24 hours of     │     │  Input: temperature,      │
│  recent hourly demand   │     │  humidity, hour, day of   │
│                         │     │  week, month, weekend     │
│  2-layer GRU encoder    │     │                           │
│  captures temporal      │     │  Fully connected layers   │
│  dependencies that      │     │  with batch norm and      │
│  precede stress events  │     │  dropout                  │
└────────────┬────────────┘     └─────────────┬─────────────┘
             │                                │
             └──────────┬─────────────────────┘
                        │ concatenate
                        ▼
              ┌─────────────────────┐
              │    Fusion Head      │
              │                     │
              │  Dense layers with  │
              │  batch norm and     │
              │  dropout → sigmoid  │
              └─────────────────────┘
                        │
                        ▼
              P(stress event | x)
```

One branch processes short term demand history by taking a window of 24 recent hourly load values and encoding them with a stacked GRU recurrent neural network. This sequence encoder captures temporal dependencies in demand patterns that precede stress events. A second branch processes weather variables (temperature and humidity) and calendar features (cyclical encodings of hour, day of week, and month, plus a weekend indicator) using fully connected layers. The outputs of these two branches are then concatenated and passed through additional dense layers to produce a final probability that the current hour represents a grid stress event.

## Datasets

The primary dataset is the [PJM Hourly Energy Consumption dataset](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) available on Kaggle, which provides hourly electricity demand for the PJM East region from 2002 to 2018 (~145,000 hourly observations). To capture environmental drivers of electricity use, this data is merged with historical weather observations from [Open-Meteo's archive API](https://open-meteo.com/en/docs/historical-weather-api) (based on NOAA reanalysis data), including hourly temperature and relative humidity for the Philadelphia, PA area — central to the PJM East territory.

Additional features are derived from timestamps, including cyclical encodings of hour of day, day of week, and month, as well as a binary weekend indicator. These features capture predictable cyclical patterns in electricity demand while allowing the model to incorporate external drivers such as temperature extremes.

## Results

Model performance is evaluated using metrics appropriate for imbalanced classification problems. The 95th percentile stress threshold means only ~5% of hours are positive examples, so particular attention is given to recall for stress events, since failing to identify a true high demand period would reduce the operational usefulness of the model.

| Metric | Test Set |
|--------|----------|
| Precision | 0.9614 |
| Recall | 0.9285 |
| F1 Score | 0.9446 |
| ROC AUC | 0.9996 |

The model identifies 92.9% of all stress events on the held-out test set while maintaining 96.1% precision. The classification threshold is tuned on the validation set to maximize F1 score rather than using a fixed 0.5 cutoff.

## Project Structure

```
├── config.py          # Hyperparameters, paths, and constants
├── data_utils.py      # Data download, preprocessing, feature engineering, DataLoaders
├── model.py           # Hybrid neural network architecture (GRU + MLP branches)
├── train_eval.py      # Training loop, early stopping, evaluation metrics
├── visualize.py       # Plotting utilities (loss curves, ROC, PR, confusion matrix)
├── main.py            # Entry point — runs the full pipeline end to end
├── data/
│   ├── raw/           # Downloaded PJM demand and weather CSVs
│   └── processed/     # Merged and feature-engineered dataset
├── saved_models/      # Best model checkpoint
└── results/           # Generated plots and figures
```

## Usage

A Python virtual environment with all dependencies is included in the `env/` directory. To run the full pipeline:

```bash
cd HODL_Project
source env/bin/activate
python main.py
```

To set up a fresh environment instead, a `requirements.txt` is provided:

```bash
python -m venv env
source env/bin/activate
pip install -r requirements.txt
python main.py
```

The pipeline will automatically download both datasets on the first run and cache them locally. Subsequent runs load from cache.

## Requirements

- Python 3.10+
- PyTorch
- scikit-learn
- pandas, numpy
- matplotlib, seaborn
- kagglehub
- openmeteo-requests

All dependencies are pinned in `requirements.txt` and pre-installed in the included `env/` virtual environment.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
