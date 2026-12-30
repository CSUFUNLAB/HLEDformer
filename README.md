# HLEDformer
HLEDformer: Hybrid Loss-Enhanced Decomposition Transformer Framework for Multivariate Time Series Forecasting

# Prerequisites
Before proceeding, ensure Python 3.9.0 is installed. Install the required dependencies with the following command:

```
pip install -r requirements.txt
```

## Dataset Preparation

### Long-term Forecasting
Acquire datasets from [Autoformer](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy). Organize them in the `./dataset` directory as shown below:

```
dataset
├── electricity
│   └── electricity.csv
├── ETT-small
│   ├── ETTh1.csv
│   ├── ETTh2.csv
│   ├── ETTm1.csv
│   └── ETTm2.csv
├── traffic
│   └── traffic.csv
└── weather
    └── weather.csv
```

# Model Training

Training scripts are located in the `./scripts` folder. For instance, to train the HLEDformer model on the ETTh1 dataset for long-term forecasting, execute:

```
sh ./scripts/multivariate_forecasting/ETTh1.sh
```

# Post-Training:

- Trained models will be saved in `./checkpoints`.
- Numerical results are available in `.npy` format under `./results`.
- Detailed summaries of performance metrics can be found in `./results_{task_name}.txt`.