# Face Age, Gender & Ethnicity Recognizer (Multi-Output CNN)

## Description
A multi-task deep learning model that simultaneously predicts **age** (regression), **gender** (binary classification), and **ethnicity** (5-class classification) from a single 48×48 grayscale face image. Uses **Keras Tuner (Hyperband)** for automated hyperparameter optimisation of the CNN architecture.

## How It Works
1. Loads the UTKFace dataset — pixel values as flat arrays in a CSV (48×48 = 2,304 values per row)
2. Normalises pixel values and reshapes each row to `(48, 48, 1)`
3. Splits data into train / validation / test sets
4. Defines a `build_model(hp)` function with tunable:
   - Number of convolutional blocks (3–5)
   - Filters per block (32–256)
   - Pooling strategy (avg/max)
   - LeakyReLU alpha
   - Dense units
5. Runs **Hyperband** tuning to find optimal architecture
6. Trains the best model with 3 output heads:
   - `gender_out` — Binary cross-entropy
   - `ethnicity_out` — Categorical cross-entropy
   - `age_out` — MAE regression
7. Evaluates with confusion matrices and error analysis visualisations

## Installation
```bash
git clone https://github.com/bucks-hub/face-age-gender-ethnicity-cnn
cd face-age-gender-ethnicity-cnn
pip install -r requirements.txt
```

## Dataset
**Dataset not included** (191MB — too large for GitHub).

Download from Kaggle: [Age, Gender and Ethnicity (Face Data) CSV](https://www.kaggle.com/nipunarora8/age-gender-and-ethnicity-face-data-csv)

Place `age_gender.csv` in the project directory before running.

## Usage
```bash
jupyter notebook keras-tuner-multi-output-cnn.ipynb
```

Run cells sequentially. Keras Tuner will create a `kaggle/working/` directory for tuning results.

## Files
| File | Description |
|------|-------------|
| `keras-tuner-multi-output-cnn.ipynb` | Full pipeline: EDA → model build → Hyperband tuning → evaluation |

## Requirements
- Python 3.7+
- TensorFlow 2.4+
- keras-tuner
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- jupyter

## ⚠️ Known Issues / Notes for Users
- **Windows path in Cell 23**: `directory = '..\kaggle\working\'` — replace backslashes with forward slashes on macOS/Linux: `directory = './kaggle/working/'`
- **Missing `plot_MSE` function**: Cell 33 calls `plot_MSE()` which is not defined — this cell can be skipped or you can define your own MSE plot function
- **`!pip install -U keras-tuner`**: This inline shell command works in Jupyter/Kaggle — run `pip install keras-tuner` from your terminal instead if preferred
- The notebook was originally developed on Kaggle — adapt any `../input/...` paths to local paths

## Ethnicity Labels
| Code | Label |
|------|-------|
| 0 | White |
| 1 | Black |
| 2 | Asian |
| 3 | Indian |
| 4 | Other |

## License
MIT License
