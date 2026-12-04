# Machine-Downtime-Analysis

Exploratory analysis and a classifier for machine failure, using sensor readings from three machines.

**Data:** [Machine Downtime on Kaggle](https://www.kaggle.com/datasets/uabhishek12345/machine-downtime), included here as `Machine Downtime.csv`.

- 2,500 readings, 24 November 2021 to 3 July 2022
- 12 numeric sensors, some with a few missing values
- Target `Downtime`: 1,265 `Machine_Failure`, 1,235 `No_Machine_Failure`

## Run it

```bash
pip install -r requirements.txt
jupyter notebook main_eda.ipynb
```

## Method

`main_eda.ipynb` explores the data, then trains XGBoost on two machines and tests it on the third, for each of the three machines. XGBoost handles the missing values itself.

## Results

Macro F1 on the held-out machine:

| Features | L1 | L2 | L3 |
|---|---|---|---|
| Seven sensors (original set) | 0.827 | 0.857 | 0.837 |
| Five excluded sensors | 0.992 | 0.994 | 0.994 |
| All twelve sensors | 0.993 | 0.993 | 0.995 |

The five excluded sensors are hydraulic pressure, coolant pressure, spindle speed, torque and cutting force. They carry nearly all the signal: hydraulic pressure, cutting force and torque are the most strongly correlated with failure.

## Caveats

- **Check what the readings mean before trusting a near-perfect score.** If these sensors are measured during or after a failure, the model is detecting it rather than predicting it. The data does not say.
- The split is by machine, not by time, so it does not show how well future failures are predicted.
- About half the readings are labelled as failures, which is unusual for real equipment.
- No hyperparameter tuning was done. Feature importance shows what a model used, not what causes failures.

## Changes from the earlier notebook

- The classifier was set to three classes; the data has two.
- Only one machine was held out; now each is, in turn.
- The earlier macro F1 of 0.841 used the seven sensors and the L3 machine (now 0.837).
