# OSINT Analyzer of Military Bases

An OSINT project that analyzes satellite imagery of locations listed in a CSV file. It captures views from Google Earth, uses AI models to describe visible features and detect objects, and presents the results in a Streamlit dashboard.

## How it works

1. The analysis pipeline reads location coordinates and country names from `military_bases.csv`.
2. Selenium opens Google Earth in Chrome and captures screenshots of each location.
3. Gemini analyzes each image and can select the next view by changing the zoom or moving left or right. Moondream detects and marks objects such as buildings, aircraft, vehicles, ships, and roads.
4. An OpenAI model combines the observations into a report with key findings, an assessment, and a confidence level.
5. The Streamlit dashboard displays the report, screenshots, detections, and individual analysis steps.

AI-generated observations can be inaccurate and should be independently verified.

## Technologies

- Python, Pandas, and Pillow
- Selenium and Google Earth
- PydanticAI, Google Gemini, OpenAI, and Moondream
- Streamlit

## Getting started

### Requirements

- Python and Google Chrome
- Internet access and API keys for Gemini, OpenAI, and Moondream

From the project directory, create and activate a virtual environment and install the dependencies. For example, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the project root with your API keys:

```dotenv
GEMINI_API_KEY=your_gemini_api_key
OPENAI_API_KEY=your_openai_api_key
MOONDREAM_API_KEY=your_moondream_api_key
```

Gemini is needed for the image analysis. If the OpenAI or Moondream key is missing, the corresponding report or object detection step is skipped. Keep API keys private and do not commit `.env` to a public repository.

### Run the analysis

```powershell
python base_analyzer.py
```

The script opens a visible Chrome window, processes the locations, and saves results to `data.json` and screenshot directories. By default it processes the first nine CSV rows and makes up to eight analysis passes per location; these settings can be changed in `base_analyzer.py`. Existing results are reused where possible.

The input CSV must contain `id`, `country`, `latitude`, and `longitude` columns. An example dataset is included.

### Open the dashboard

After running the analysis and generating `data.json`, start the dashboard:

```powershell
streamlit run app.py
```

Use the sidebar to filter locations and inspect their reports, analysis steps, and annotated images.

## Project files

- `base_analyzer.py` — imagery collection, AI analysis, and report generation.
- `app.py` — Streamlit dashboard.
- `military_bases.csv` — input locations.
- `requirements.txt` — Python dependencies.
- `data.json` and `screenshots_*` — generated analysis results and images.
