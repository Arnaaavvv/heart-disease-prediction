# 🫀 Heart Disease Predictor ⚠️

A machine learning-powered web application built with **Streamlit** that predicts a patient's risk of heart disease based on key clinical attributes. The model is trained on a dataset of real patient records spanning 9 diagnostic features.

--- 
![Streamlit App](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

## 📸 Preview

> Fill in your clinical details and get an instant heart disease risk prediction!

| Field | Options |
|---|---|
| Age | 20 – 100 |
| Sex | Male / Female |
| Chest Pain Type | Atypical Angina, Non-anginal Pain, Asymptomatic, Typical Angina |
| Resting Blood Pressure | 90 – 200 mm Hg |
| Cholesterol | 100 – 600 mg/dl |
| Resting ECG | Normal, ST-T Wave Abnormality, Left Ventricular Hypertrophy |
| Max Heart Rate | 60 – 220 bpm |
| ST Depression (Oldpeak) | 0.0 – 6.0 |
| ST Slope | Upsloping, Flat, Downsloping |

---

## 🧠 How It Works

1. User inputs clinical measurements through an interactive Streamlit form
2. Input is assembled into a DataFrame matching the training feature schema
3. The backend feeds the data into a trained **Logistic Regression** pipeline
4. A prediction is returned instantly along with confidence score, risk level, and a probability chart

### Model Details

| Property | Value |
|---|---|
| Algorithm | Logistic Regression |
| Pipeline | `ColumnTransformer` + `OneHotEncoder` + `StandardScaler` + `LogisticRegression` |
| Features | Age, Sex, ChestPainType, RestingBP, Cholesterol, RestingECG, MaxHR, Oldpeak, ST_Slope |
| Output Classes | 0 = No Disease, 1 = Heart Disease |

---

## 🗂️ Project Structure

```
heart-disease-prediction/
├── app.py                          
├── heart_model.pkl               
├── Heart_Disease.csv               
├── heart-disease-training.ipynb    
├── requirements.txt                
├── .gitignore                      
└── README.md                       
```

---

## ⚙️ Setup & Installation


### 1. Clone the repository
```bash
git clone https://github.com/Arnaaavvv/heart-disease-prediction.git
cd heart-disease-prediction
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```


### 4. Run the app
```bash
streamlit run app.py
```


---

## 🖥️ Features

- **Interactive input form** : Sliders and dropdowns for all 9 clinical features
- **Instant prediction** : Logistic Regression pipeline runs on button click and returns a result 
- **Confidence & risk level** : Displays prediction confidence percentage and a Low / Medium / High risk label based on probability thresholds
- **Probability chart** : Plotly bar chart showing the model's predicted probability for both Healthy and Disease classes
- **Age vs Heart Disease chart** : Real-world prevalence line chart (CDC / NHIS 2019–2020) showing how heart disease risk increases with age, displayed in the form alongside the input fields

---

## 📦 Dependencies

```
streamlit
pandas
numpy
scikit-learn
joblib
plotly
```

---

## ⚠️ Known Limitations

- The model is linear : Logistic Regression may underperform on patients with complex or atypical clinical profiles that follow non-linear patterns
- No cross-feature validation : The form does not prevent clinically implausible combinations (e.g. very high max heart rate with old age), which may result in unreliable predictions

---

## 🔧 Retraining the Model

If you want to retrain the model on updated data:

1. Prepare your cleaned CSV with columns: `Age`, `Sex`, `ChestPainType`, `RestingBP`, `Cholesterol`, `RestingECG`, `MaxHR`, `Oldpeak`, `ST_Slope`, `HeartDisease`
2. Run the training notebook or adapt the pipeline:
```python
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

# ... build and fit your pipeline ...

joblib.dump(pipeline, 'heart_model.pkl')
```
3. Replace `heart_model.pkl` in the project root

---

## 📁 Data

The dataset (`Heart_Disease.csv`) contains **746 patient records** with the following columns:

| Column | Type | Description |
|---|---|---|
| `Age` | int | Patient age in years |
| `Sex` | string | `M` = Male, `F` = Female |
| `ChestPainType` | string | `ATA`, `NAP`, `ASY`, or `TA` |
| `RestingBP` | int | Resting blood pressure in mm Hg |
| `Cholesterol` | int | Serum cholesterol in mg/dl |
| `RestingECG` | string | `Normal`, `ST`, or `LVH` |
| `MaxHR` | int | Maximum heart rate achieved |
| `Oldpeak` | float | ST depression induced by exercise |
| `ST_Slope` | string | `Up`, `Flat`, or `Down` |
| `HeartDisease` | int | Target: `0` = No Disease, `1` = Disease |

---


## 🌐 Data Source & Credits

The dataset used in this project was sourced from **Kaggle**:

> [Heart Failure Prediction Dataset — fedesoriano](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)



### Original Dataset Creators

| Researcher | Institution |
|---|---|
| Andras Janosi, M.D. | Hungarian Institute of Cardiology, Budapest |
| William Steinbrunn, M.D. | University Hospital, Zurich, Switzerland |
| Matthias Pfisterer, M.D. | University Hospital, Basel, Switzerland |
| Robert Detrano, M.D., Ph.D. | V.A. Medical Center, Long Beach, CA |

If you use this dataset, please credit both fedesoriano (Kaggle compiler) and the original researchers above.
