# Power Plant Energy Output Prediction

This project predicts hourly power plant energy production using atmospheric sensor
readings. It compares a PyTorch artificial neural network (ANN) with a scikit-learn
stacking ensemble.

The target variable is the total energy output from a combined-cycle power plant,
measured in MW. The notebook uses 9,568 observations with no missing values.

## Dataset

| Column | Description |
|---|---|
| `AT` | Ambient temperature |
| `V` | Exhaust vacuum |
| `AP` | Ambient pressure |
| `RH` | Relative humidity |
| `PE` | Produced energy (target) |

The complete dataset is stored in `powerplant_data.csv`.

## Project Overview

The notebook performs the following steps:

1. Loads and inspects the power plant dataset.
2. Separates the four input features from the `PE` target.
3. Splits the data into 80% training and 20% testing samples.
4. Standardizes features with `StandardScaler`.
5. Converts the NumPy arrays and pandas data to PyTorch tensors.
6. Trains an ANN for 100 epochs.
7. Saves the model state with the lowest validation loss.
8. Evaluates the saved ANN on the test set.
9. Trains and evaluates a stacking regressor.
10. Compares the ANN and stacking predictions visually.

## ANN Architecture

The PyTorch ANN has the following structure:

- Input layer: 4 features
- Hidden layer 1: 6 neurons with ReLU activation
- Hidden layer 2: 6 neurons with ReLU activation
- Output layer: 1 neuron
- Loss function: Mean Squared Error
- Optimizer: Adam
- Training epochs: 100
- Batch size: 32
- Validation/test data: 20% holdout set

The notebook stores the best model state as `Best_model.pt`.

## Model Comparison

The models were evaluated on the 20% test set. The ANN values below are obtained
from the saved best model.

| Model | MSE | MAE | R-squared |
|---|---:|---:|---:|
| PyTorch ANN | 18.85996 | - | 0.92819 |
| Stacking Regressor | 10.14846 | 2.27120 | 0.96453 |

The stacking ensemble outperformed the ANN, achieving a lower MSE and higher
R-squared score.

### Stacking Architecture

**Base models**

- Decision Tree Regressor, maximum depth 4
- Random Forest Regressor, 100 estimators
- Gradient Boosting Regressor

**Meta model**

- Linear Regression

The stacking regressor uses 6-fold cross-validation for generating base-model
predictions.

## Visualizations

The notebook includes:

- Training and validation loss curves across 100 epochs
- A predicted-versus-actual scatter plot for the ANN
- A combined scatter plot comparing ANN predictions, stacking predictions, and
  actual energy production
- A reference line representing perfect predictions

## Project Structure

```text
PowerPlant_ANN_Regression.ipynb  Main implementation notebook
powerplant_data.csv              Power plant dataset
Best_model.pt                    Saved ANN with the lowest validation loss
README.md                        Project documentation
```

## Requirements

- Python 3
- NumPy
- pandas
- Matplotlib
- PyTorch
- scikit-learn
- Jupyter Notebook or JupyterLab

Install the dependencies with:

```bash
pip install numpy pandas matplotlib torch scikit-learn jupyter
```

## How to Run

1. Clone or download this project.
2. Install the dependencies listed above.
3. Open `PowerPlant_ANN_Regression.ipynb` in Jupyter Notebook or JupyterLab.
4. Keep `powerplant_data.csv` in the same directory as the notebook.
5. Run all notebook cells in order.

The notebook:

- Creates `Best_model.pt` during ANN training.
- Produces the loss and model-comparison plots.
- Prints MSE, MAE, and R-squared metrics for the stacking model.

## Results

The ANN achieved a test MSE of approximately 18.86 and a test R-squared of
approximately 0.9282. The stacking regressor achieved a test MSE of approximately
10.15, a test MAE of approximately 2.27, and a test R-squared of approximately
0.9645.

These results show that combining nonlinear tree-based models and a linear meta-
learner produced better generalization than the ANN for this dataset and split.
