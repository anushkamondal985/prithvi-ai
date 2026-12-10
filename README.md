# 🌍 PRITHVI AI

### AI-Powered Geospatial Intelligence and Natural Disaster Management System

\<p align="center">
&#x20; \<b>Harnessing Artificial Intelligence, Machine Learning and Geospatial Technology for Disaster Risk Assessment and Environmental Monitoring.\</b>
\</p>

---

## 📌 About the Project

**PRITHVI AI** is an AI-powered geospatial intelligence and natural disaster management platform designed to analyse environmental data, monitor disaster-related events, assess geographical risk and support informed decision-making.

The platform integrates **Data Science, Machine Learning, Geographic Information Systems (GIS), satellite imagery and interactive visualisation** to provide insights into natural disasters and their potential impacts.

PRITHVI AI aims to transform complex geographical and environmental datasets into meaningful, interactive and actionable information.

## 🎯 Project Objectives

- Develop an intelligent platform for natural disaster monitoring and risk assessment.
- Analyse environmental and geographical datasets using Data Science techniques.
- Apply Machine Learning models to identify patterns and assess disaster risks.
- Visualise disaster-prone regions through interactive GIS maps.
- Explore satellite imagery and geospatial information for environmental monitoring.
- Present analytical insights through an accessible and interactive dashboard.

## 🌪️ Key Modules

### 1. Flood Monitoring and Risk Assessment

- Analyse rainfall and environmental conditions.
- Identify geographically vulnerable regions.
- Visualise flood-risk zones.
- Integrate Machine Learning-based flood-risk assessment.

### 2. Cyclone Monitoring

- Visualise cyclone-related geographical information.
- Display available cyclone tracks and meteorological observations.
- Analyse potentially affected coastal regions.

### 3. Forest Fire Monitoring

- Visualise active fire hotspots.
- Explore satellite-based fire observations.
- Analyse geographical patterns of forest fire activity.

### 4. Disaster Analytics

- Analyse historical disaster-related datasets.
- Generate statistical summaries and visualisations.
- Identify geographical and temporal patterns.
- Present analytical insights through interactive charts.

## 🧠 Technology Stack

| Category                   | Technologies                |
| -------------------------- | --------------------------- |
| Programming Language       | Python                      |
| Data Analysis              | Pandas, NumPy               |
| Machine Learning           | Scikit-learn, XGBoost       |
| Data Visualisation         | Matplotlib, Seaborn, Plotly |
| Web Application            | Streamlit                   |
| GIS & Geospatial Analysis  | GeoPandas, Folium, Shapely  |
| Satellite Image Processing | Rasterio, OpenCV            |
| Version Control            | Git, GitHub                 |

## 🗺️ Data Sources

The project will use publicly available environmental, geographical and disaster-related datasets.

- [NASA Earthdata](https://earthdata.nasa.gov/) – Satellite and environmental datasets.
- [NASA FIRMS](https://www.earthdata.nasa.gov/learn/find-data/near-real-time/firms) – Active fire and hotspot observations.
- [Copernicus Data Space](https://dataspace.copernicus.eu/) – Sentinel satellite imagery.
- [India Meteorological Department](https://www.imd.gov.in/) – Weather and cyclone-related information.
- [USGS](https://www.usgs.gov/) – Earth science and geological datasets.

*Data availability, usage permissions and source documentation will be checked for each dataset.*

## 🏗️ Project Architecture

```text
PRITHVI-AI/
│
├── app/
│   ├── app.py
│   └── pages/
│       ├── 1_Flood_Monitoring.py
│       ├── 2_Cyclone_Monitoring.py
│       ├── 3_Forest_Fire_Monitoring.py
│       └── 4_Disaster_Analytics.py
│
├── geospatial/
│   ├── maps.py
│   ├── geo_processing.py
│   └── satellite.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── src/
│   ├── data/
│   ├── models/
│   └── visualization/
│
├── models/
│
├── reports/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### Prerequisites

Make sure you have installed:

- Python 3.10 or above
- Git
- Visual Studio Code

### Step 1: Clone the Repository

```bash
git clone YOUR_REPOSITORY_LINK
```

### Step 2: Navigate to the Project Directory

```bash
cd prithvi-ai
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app/app.py
```

The application will open in your default web browser.

## 👥 Team Contributions

The project is developed collaboratively by a two-member team.

### Soumya – Data Science and Machine Learning Lead

- Disaster dataset research and collection.
- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Feature engineering.
- Machine Learning model development.
- Model evaluation and performance analysis.

### Anushka – Application Development and GIS Lead

- Streamlit application development.
- Dashboard design and implementation.
- GIS mapping and geospatial visualisation.
- Geographic data processing.
- Satellite imagery integration.
- Machine Learning model integration.
- Application testing and deployment.

## 🔬 Methodology

The project follows a structured development workflow:

1. **Data Collection:** Gather relevant environmental, geographical and historical disaster datasets.
2. **Data Preprocessing:** Clean, organise and prepare the collected datasets.
3. **Exploratory Data Analysis:** Identify patterns, relationships and trends.
4. **Geospatial Analysis:** Process geographical information and create interactive maps.
5. **Model Development:** Train and evaluate suitable Machine Learning models.
6. **Application Development:** Build an interactive dashboard using Streamlit.
7. **Model Integration:** Connect trained models with the application.
8. **Testing and Deployment:** Validate the application and make it accessible to users.

## 📊 Expected Outcomes

- An interactive disaster-monitoring dashboard.
- Geographical visualisation of disaster-related information.
- Data-driven disaster risk assessment.
- Machine Learning-based analytical insights.
- Interactive environmental and disaster analytics.
- A unified platform combining GIS and Artificial Intelligence.

## 🚧 Project Status

**Status: Under Development**

PRITHVI AI is currently being developed. Individual modules and functionalities will be implemented, tested and integrated progressively.

## 🔮 Future Scope

- Integration of additional satellite data sources.
- Real-time environmental data monitoring where supported by available feeds.
- Expansion to landslide and drought monitoring.
- Advanced deep learning-based satellite image analysis.
- Historical disaster pattern analysis.
- Geographic risk visualisation at more detailed regional scales.
- Deployment as a scalable web-based platform.

## ⚠️ Disclaimer

PRITHVI AI is an academic and research-oriented project. Its outputs are intended for analytical and informational purposes. Risk assessments and model outputs should not be treated as official disaster warnings or substitutes for information from authorised disaster management agencies.

## 📜 License

This project is developed for academic and educational purposes. Licensing and reuse terms will be specified as the project develops.

---

\<p align="center">   \<b>PRITHVI AI\</b>\<br>   Intelligent Insights. Geospatial Intelligence. Disaster Resilience. \</p>
