# Air Quality Prediction

A machine learning regression project that predicts PM2.5 concentration using air quality and weather data from the Beijing Multi-Site Air Quality dataset.

## Project Overview

This project aims to develop an end-to-end machine learning regression system to predict PM2.5 concentration based on historical air quality and weather measurements.

The project covers:
- Exploratory Data Analysis (EDA)
- Data preprocessing and feature engineering
- Training and comparison of multiple regression models
- Hyperparameter tuning
- Model evaluation
- Model deployment using Docker

## Trained Model

The tuned Random Forest model (`tuned_forest.pkl`) is not included in this repository due to its large file size.

To generate the trained model locally, run:

```bash
python -c "from src.models.train import train_model; train_model()"
```

## Dataset

This project uses the [Beijing Multi-Site Air Quality Dataset](https://www.kaggle.com/datasets/sid321axn/beijing-multisite-airquality-data-set?resource=download) from Kaggle.

The dataset contains hourly air quality and meteorological measurements collected from 12 monitoring stations across Beijing.

The target variable is **PM2.5**, which represents the concentration of fine particulate matter in the air.

## Tech Stack

- **Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib
- **Machine Learning:** Scikit-learn, XGBoost
- **Model Persistence:** Joblib
- **Containerization:** Docker
- **Version Control:** Git, GitHub

## Project Structure

```text
Air-Quality-Prediction/
├── data/
│   ├── raw/
│   └── processed/

├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_experiments.ipynb

├── src/
│   ├── preprocessing/
│   └── models/


├── models/
│   ├── trained/
│   └── tuned/

├── requirements.txt
├── main.py
├── Dockerfile
└── README.md
```

## Machine Learning Workflow

1. **Exploratory Data Analysis:** Analyze the dataset, identify patterns, and investigate missing values and outliers.
2. **Preprocessing:** Handle missing values, encode categorical features, and scale numerical features.
3. **Model Training:** Train multiple regression algorithms.
4. **Model Evaluation:** Evaluate models using MAE, MSE, RMSE, and cross-validation.
5. **Hyperparameter Tuning:** Optimize the selected model using RandomizedSearchCV.
6. **Deployment:** Package the trained model and application using Docker.

## Models

The following regression algorithms are evaluated:

- Linear Regression
- SGD Regressor
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor

Random Forest is currently selected for hyperparameter tuning based on baseline evaluation results.

## Evaluation Metrics

- **MAE (Mean Absolute Error):** Measures the average absolute prediction error.
- **MSE (Mean Squared Error):** Measures the average squared prediction error.
- **RMSE (Root Mean Squared Error):** Measures prediction error in the target variable's original unit.
- **Cross-Validation:** Evaluates model performance across multiple training folds.

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/AfnanAhmed101/Air-Quality-Prediction.git
   cd Air-Quality-Prediction
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/sid321axn/beijing-multisite-airquality-data-set?resource=download).

5. Create the raw data directory:

   ```bash
   mkdir -p data/raw
   ```

6. Place the downloaded CSV files inside `data/raw/`.

**Note:** The `data/raw/` directory is not included in the repository because the dataset files are excluded by `.gitignore`.

## Usage

Run the project using the main entry point:

```bash
python main.py
```

## Docker

This project is containerized using Docker to provide a consistent and reproducible environment. The Docker image includes the application and its required Python dependencies, allowing users to run the project without manually configuring the environment.

### Docker Hub

The prebuilt Docker image is available on Docker Hub:

[onyxdevv/air-quality-prediction](https://hub.docker.com/r/onyxdevv/air-quality-prediction)

### Pull the Image

```bash
docker pull onyxdevv/air-quality-prediction:latest
```

### Run the Container

```bash
docker run --name air-quality-container onyxdevv/air-quality-prediction:latest
```

### Build Locally

Alternatively, clone the repository and build the Docker image yourself:

```bash
git clone https://github.com/AfnanAhmed101/Air-Quality-Prediction.git
cd Air-Quality-Prediction
docker build -t air-quality-prediction .
```

### Run Locally Built Image

```bash
docker run --name air-quality-container air-quality-prediction:latest
```

### Technologies Used

- Docker
- Python
- Scikit-learn
- XGBoost
- Pandas
- NumPy

## Results

Model performance results and the final selected model will be documented here after hyperparameter tuning and evaluation are completed.


## Future Improvements

- Develop a web interface using Streamlit.
- Build a prediction API using FastAPI.
- Automate testing and deployment using GitHub Actions.
- Improve model performance through further experimentation.
- Implement model monitoring and performance tracking.
