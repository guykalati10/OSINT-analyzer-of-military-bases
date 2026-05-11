import json
import os
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field
from pydantic_ai import Agent, BinaryContent
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from webdriver_manager.chrome import ChromeDriverManager


# Process the first 8 rows, as requested.
ROWS_TO_PROCESS = 1

# Analyst navigation settings.
ANALYST_CALLS = 8
INITIAL_ZOOM = 1500
ZOOM_IN_FACTOR = 0.8
ZOOM_OUT_FACTOR = 1.6
MIN_ZOOM = 500
MAX_ZOOM = 5000
MOVE_DELTA = 0.01

# Input and output paths.
CSV_FILE = Path("military_bases.csv")
DATA_FILE = Path("data.json")
ORIGINAL_SCREENSHOTS_DIR = Path("screenshots_original")
PROCESSED_SCREENSHOTS_DIR = Path("screenshots_processed")
MOONDREAM_SCREENSHOTS_DIR = Path("screenshots_moondream")

# Final processed image width. Height is calculated automatically.
PROCESSED_IMAGE_WIDTH = 1024

# Google Earth can keep loading 3D imagery after the HTML page is ready.
# This short pause gives the scene time to become visible before the screenshot.
GOOGLE_EARTH_EXTRA_WAIT_SECONDS = 10

# Fast Gemini model used for image analysis through PydanticAI.
GEMINI_MODEL_NAME = "gemini-2.5-flash"

# Cheap, fast OpenAI model used for the final commander report.
COMMANDER_MODEL_NAME = "openai:gpt-5-mini"

# Objects Moondream should localize in every processed screenshot.
MOONDREAM_OBJECTS_TO_CHECK = [
    "building",
    "aircraft",
    "vehicle",
    "ship",
    "road",
    "circular structure",
]

# Cache the Moondream model so it is created only once.
MOONDREAM_MODEL = None
MOONDREAM_DISABLED = False


class SatelliteAnalysisResult(BaseModel):
    """Structured output Gemini must return for one satellite image."""

    findings: list[str]
    analysis: str
    things_to_continue_analyzing: list[str]
    action: Literal["zoom-in", "zoom-out", "move-left", "move-right", "finish"]


class CommanderReport(BaseModel):
    """Structured output the commander must return after all analyst reviews."""

    summary: str
    key_findings: list[str]
    confidence_level: int = Field(ge=1, le=10)
    final_assessment: str
    recommended_next_steps: list[str]


def clean_filename_part(value):
    """Convert country names into safe filename text."""
    text = str(value).strip()
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", text)
    return text.strip("_") or "unknown"


def normalize_place_id(place_id):
    """Convert place IDs to strings so CSV and JSON comparisons are stable."""
    return str(place_id).strip()


def load_existing_data():
    """Load previous results from data.json, or return an empty list."""
    if not DATA_FILE.exists():
        return []

    try:
        with DATA_FILE.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, list):
            return data

        print("Warning: data.json does not contain a JSON list. Starting with empty data.")
        return []

    except (json.JSONDecodeError, OSError) as error:
        print(f"Warning: could not load data.json ({error}). Starting with empty data.")
        return []


def save_data(data):
    """Save all collected results to data.json."""
    with DATA_FILE.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def place_already_analyzed(data, place_id):
    """Return True if this place ID is already saved in data.json."""
    normalized_place_id = normalize_place_id(place_id)

    return any(
        normalize_place_id(item.get("place_id")) == normalized_place_id
        for item in data
        if isinstance(item, dict)
    )


def find_existing_place(data, place_id):
    """Return the saved data.json record for one place, if it exists."""
    normalized_place_id = normalize_place_id(place_id)

    for item in data:
        if not isinstance(item, dict):
            continue

        if normalize_place_id(item.get("place_id")) == normalized_place_id:
            return item

    return None


def place_has_gemini_history(place_record):
    """Check whether this saved place already has Gemini analyst history."""
    analysts = place_record.get("analysts", [])
    return isinstance(analysts, list) and len(analysts) > 0


def analyst_has_moondream(analyst_item):
    """Check whether one analyst history item already has Moondream results."""
    moondream_result = analyst_item.get("moondream")
    return isinstance(moondream_result, dict) and bool(moondream_result)


def place_has_moondream(place_record):
    """Check whether every saved analyst item already has Moondream results."""
    analysts = place_record.get("analysts", [])

    if not isinstance(analysts, list) or not analysts:
        return False

    return all(
        isinstance(analyst_item, dict) and analyst_has_moondream(analyst_item)
        for analyst_item in analysts
    )


def build_google_earth_url(latitude, longitude, zoom):
    """Build the Google Earth URL for a latitude, longitude, and zoom level."""
    return (
        f"https://earth.google.com/web/@"
        f"{latitude},{longitude},{zoom}a,35y,0h,0t,0r"
    )


def wait_for_page_to_load(driver):
    """Wait until Chrome reports that the page finished loading."""
    WebDriverWait(driver, 60).until(
        lambda browser: browser.execute_script("return document.readyState") == "complete"
    )
    time.sleep(GOOGLE_EARTH_EXTRA_WAIT_SECONDS)


def save_original_jpeg(screenshot_bytes, output_path):
    """Save the Selenium screenshot as a full-size JPEG image."""
    image = Image.open(BytesIO(screenshot_bytes)).convert("RGB")
    image.save(output_path, "JPEG", quality=95)


def save_resized_jpeg(screenshot_bytes, output_path):
    """Resize a screenshot to 1024px wide and save it as JPEG."""
    image = Image.open(BytesIO(screenshot_bytes)).convert("RGB")

    original_width, original_height = image.size
    resize_ratio = PROCESSED_IMAGE_WIDTH / original_width
    new_height = int(original_height * resize_ratio)

    resized_image = image.resize((PROCESSED_IMAGE_WIDTH, new_height), Image.LANCZOS)
    resized_image.save(output_path, "JPEG", quality=95)


def create_chrome_driver():
    """Create a regular, visible Chrome browser controlled by Selenium."""
    chrome_options = webdriver.ChromeOptions()

    # Do not add "--headless" here. The browser should be visible.
    chrome_options.add_argument("--start-maximized")

    service = Service(ChromeDriverManager().install())
    return webdriver.Chrome(service=service, options=chrome_options)


def create_satellite_analysis_agent():
    """Create a small PydanticAI agent that talks to Gemini."""
    load_dotenv()
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    if not gemini_api_key:
        print("GEMINI_API_KEY was not found in .env. Skipping Gemini analysis.")
        return None

    # PydanticAI uses google-genai under the hood through GoogleProvider.
    provider = GoogleProvider(api_key=gemini_api_key)
    model = GoogleModel(GEMINI_MODEL_NAME, provider=provider)

    return Agent(
        model,
        # This tells PydanticAI to ask Gemini for a structured object and
        # validate the response against SatelliteAnalysisResult.
        output_type=SatelliteAnalysisResult,
        system_prompt=(
            "You are an expert in understanding satellite imagery. "
            "Describe visible features carefully and avoid guessing beyond the image."
        ),
    )


def create_commander_agent():
    """Create a PydanticAI commander agent that uses OpenAI."""
    load_dotenv()
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if not openai_api_key:
        print("OPENAI_API_KEY was not found in .env. Skipping commander report.")
        return None

    # PydanticAI reads OPENAI_API_KEY from the environment for OpenAI models.
    return Agent(
        COMMANDER_MODEL_NAME,
        # This gives us a validated CommanderReport object instead of free text.
        output_type=CommanderReport,
        system_prompt=(
            "You are a commander reviewing satellite imagery analyst reports. "
            "Synthesize observations carefully and avoid unsupported conclusions."
        ),
    )


def get_moondream_model():
    """Create the native Moondream vision model, or return None if unavailable."""
    global MOONDREAM_MODEL
    global MOONDREAM_DISABLED

    if MOONDREAM_DISABLED:
        return None

    if MOONDREAM_MODEL is not None:
        return MOONDREAM_MODEL

    load_dotenv()
    moondream_api_key = os.getenv("MOONDREAM_API_KEY")

    if not moondream_api_key:
        print("Warning: MOONDREAM_API_KEY was not found in .env. Skipping Moondream.")
        MOONDREAM_DISABLED = True
        return None

    try:
        import moondream as md

        MOONDREAM_MODEL = md.vl(api_key=moondream_api_key)
        return MOONDREAM_MODEL

    except ImportError:
        print("Warning: moondream package is not installed. Skipping Moondream.")
        MOONDREAM_DISABLED = True
        return None
    except Exception as error:
        print("Warning: could not start Moondream. Skipping Moondream.")
        print(f"Error: {error}")
        MOONDREAM_DISABLED = True
        return None


def get_detection_confidence(detection):
    """Return a confidence score if Moondream included one."""
    for key in ["confidence", "score", "probability"]:
        if key in detection:
            return detection[key]

    return None


def make_detection_label(object_name, detection):
    """Build a short label for an annotated Moondream box."""
    confidence = get_detection_confidence(detection)

    if confidence is None:
        return object_name

    try:
        return f"{object_name} {float(confidence):.2f}"
    except (TypeError, ValueError):
        return f"{object_name} {confidence}"


def draw_moondream_boxes(image_path, detections_by_object):
    """Save a copy of the image with Moondream boxes and labels drawn on it."""
    image_path = Path(image_path)
    MOONDREAM_SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    annotated_path = MOONDREAM_SCREENSHOTS_DIR / f"{image_path.stem}_moondream.jpg"
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    image_width, image_height = image.size

    # Bright colors make labels easy to see on satellite imagery.
    colors = ["red", "lime", "cyan", "yellow", "magenta", "orange"]

    for object_index, object_name in enumerate(MOONDREAM_OBJECTS_TO_CHECK):
        color = colors[object_index % len(colors)]
        detections = detections_by_object.get(object_name, [])

        for detection in detections:
            try:
                x_min = float(detection["x_min"]) * image_width
                y_min = float(detection["y_min"]) * image_height
                x_max = float(detection["x_max"]) * image_width
                y_max = float(detection["y_max"]) * image_height
            except (KeyError, TypeError, ValueError):
                continue

            draw.rectangle([x_min, y_min, x_max, y_max], outline=color, width=3)

            label = make_detection_label(object_name, detection)
            text_box = draw.textbbox((x_min, y_min), label)
            padding = 3
            label_background = [
                text_box[0] - padding,
                text_box[1] - padding,
                text_box[2] + padding,
                text_box[3] + padding,
            ]
            draw.rectangle(label_background, fill=color)
            draw.text((x_min, y_min), label, fill="black")

    image.save(annotated_path, "JPEG", quality=95)
    return str(annotated_path)


def get_moondream_summary(model, image):
    """Ask Moondream for a short visual summary of the screenshot."""
    query_result = model.query(
        image,
        (
            "Briefly summarize visible satellite-image features related to "
            "buildings, aircraft, vehicles, ships, roads, and circular structures. "
            "Keep it short and avoid speculation."
        ),
    )

    return format_compact_text(query_result.get("answer", ""), 220)


def compact_moondream_result(moondream_result):
    """Keep the nested moondream dictionary small in data.json."""
    return {
        "objects_checked": moondream_result.get("objects_checked", []),
        "detections": moondream_result.get("detections", {}),
        "summary": moondream_result.get("summary", ""),
    }


def analyze_image_with_moondream(image_path):
    """Run native Moondream detection/query on one processed screenshot."""
    image_path = Path(image_path)
    model = get_moondream_model()

    if model is None:
        return None

    print("Running Moondream analysis...")

    try:
        image = Image.open(image_path).convert("RGB")
        detections_by_object = {}
        detection_counts = {}

        for object_name in MOONDREAM_OBJECTS_TO_CHECK:
            # Moondream detect returns localized objects with normalized boxes.
            detect_result = model.detect(image, object_name)
            detections = detect_result.get("objects", [])
            detections_by_object[object_name] = detections
            detection_counts[object_name] = len(detections)

        summary = get_moondream_summary(model, image)
        annotated_image = draw_moondream_boxes(image_path, detections_by_object)

        return {
            "objects_checked": MOONDREAM_OBJECTS_TO_CHECK,
            "detections": detection_counts,
            "summary": summary,
            "moondream_annotated_image": annotated_image,
        }

    except Exception as error:
        print("Warning: Moondream analysis failed. Continuing without it.")
        print(f"Error: {error}")
        return None


def format_compact_text(text, max_characters=300):
    """Keep history text short so the prompt stays compact."""
    text = str(text).strip()

    if len(text) <= max_characters:
        return text

    return text[:max_characters].rstrip() + "..."


def format_compact_list(items, max_items=3):
    """Keep history lists short by using only the first few items."""
    compact_items = [format_compact_text(item, 120) for item in items[:max_items]]
    return "; ".join(compact_items) if compact_items else "None"


def format_analyst_history(analyst_history):
    """Format previous analyst results into a compact prompt section."""
    if not analyst_history:
        return ""

    history_lines = []

    for history_item in analyst_history:
        history_lines.append(
            "Analyst {analyst_number}: findings={findings}; analysis={analysis}; "
            "continue={things_to_continue_analyzing}; action={action}".format(
                analyst_number=history_item["analyst_number"],
                findings=format_compact_list(history_item["findings"]),
                analysis=format_compact_text(history_item["analysis"]),
                things_to_continue_analyzing=format_compact_list(
                    history_item["things_to_continue_analyzing"]
                ),
                action=history_item["action"],
            )
        )

    return "\n".join(history_lines)


def format_moondream_history(analyst_history):
    """Format Moondream observations into a short commander prompt section."""
    if not analyst_history:
        return ""

    history_lines = []

    for history_item in analyst_history:
        moondream_result = history_item.get("moondream")

        if not isinstance(moondream_result, dict):
            continue

        detections = moondream_result.get("detections", {})
        detection_text_parts = []

        for object_name in MOONDREAM_OBJECTS_TO_CHECK:
            count = detections.get(object_name, 0)
            detection_text_parts.append(f"{object_name}={count}")

        history_lines.append(
            "Analyst {analyst_number} Moondream: detections=({detections}); "
            "summary={summary}".format(
                analyst_number=history_item.get("analyst_number", "?"),
                detections=", ".join(detection_text_parts),
                summary=format_compact_text(moondream_result.get("summary", ""), 180),
            )
        )

    return "\n".join(history_lines)


def build_gemini_prompt(country, analyst_history):
    """Build the per-image prompt using the country and previous analyst history."""
    prompt = (
        "You are an expert in understanding satellite imagery and you work for the US army.\n"
        f"We got intel that this area is a base/facility of the military of {country}.\n"
        "Analyze this image, try to find military devices, structures, infrastructure, "
        "runways, defensive positions, vehicles, or anything suspicious and tell me your findings.\n"
        "Only describe what is clearly visible in the current image.\n"
        "Do not rely on previous analysts as facts.\n"
        "If previous analysts mentioned something that is not visible now, "
        "say that it is not visible in this image.\n"
        "Avoid identifying specific text or equipment unless it is clearly readable/visible.\n\n"
    )

    if analyst_history:
        history_of_analysts = format_analyst_history(analyst_history)
        prompt += (
            "Here is the analysis of previous analysts about this area and their recommendations.\n"
            "You can use this data but don't use it as fact, think for yourself:\n"
            f"{history_of_analysts}\n\n"
        )

    prompt += (
        "Return exactly these structured fields:\n"
        "- findings: a list of visible findings from the image\n"
        "- analysis: a short overall explanation of what the image appears to show\n"
        "- things_to_continue_analyzing: a list of areas or objects worth checking next\n"
        "- action: choose exactly one of zoom-in, zoom-out, move-left, move-right, finish"
    )

    return prompt


def build_commander_prompt(country, analyst_history):
    """Build the final commander prompt from compact analyst history."""
    history_of_analysts = format_analyst_history(analyst_history)
    history_of_moondream = format_moondream_history(analyst_history)

    if not history_of_analysts:
        history_of_analysts = "No successful analyst history was collected."

    if not history_of_moondream:
        history_of_moondream = "No Moondream observations were collected."

    return (
        "You are a commander of military analysts reviewing satellite imagery analysis.\n"
        f"Intel suggests this may be a military facility of {country}.\n"
        "Below is the history of multiple analysts who reviewed different views of the same area.\n"
        "Each analyst may be wrong, so do not blindly trust them.\n"
        "Synthesize repeated findings, mention uncertainty, and create a final report.\n"
        "Focus only on visible structures, infrastructure, roads, terrain, and uncertainty.\n"
        "Do not provide tactical attack advice, targeting instructions, or operational military recommendations.\n\n"
        "Gemini analyst history:\n"
        f"{history_of_analysts}\n\n"
        "Compact Moondream observations:\n"
        f"{history_of_moondream}\n\n"
        "Return exactly these structured fields:\n"
        "- summary: a short report summary\n"
        "- key_findings: repeated or important visible observations\n"
        "- confidence_level: an integer from 1 to 10\n"
        "- final_assessment: your overall assessment with uncertainty\n"
        "- recommended_next_steps: non-tactical next steps for further analysis"
    )


def analyze_image_with_gemini(agent, image_path, country, analyst_history):
    """Send one processed JPEG image to Gemini and return structured output."""
    if agent is None:
        return None

    print("Sending image to Gemini...")

    try:
        prompt = build_gemini_prompt(country, analyst_history)
        image_content = BinaryContent(
            data=image_path.read_bytes(),
            media_type="image/jpeg",
        )

        # The agent receives one text prompt and one local image.
        result = agent.run_sync([prompt, image_content])
        analysis_result = result.output

        print("Gemini analysis completed")
        print_analysis_result(analysis_result)
        return analysis_result

    except Exception as error:
        print("Gemini analysis failed.")
        print(f"Error: {error}")
        return None


def generate_commander_report(commander_agent, country, analyst_history):
    """Generate and print the final commander report from analyst history."""
    if commander_agent is None:
        return None

    print("-" * 60)
    print("Generating final commander report...")

    try:
        prompt = build_commander_prompt(country, analyst_history)
        result = commander_agent.run_sync(prompt)
        commander_report = result.output

        print("Commander report completed")
        print_commander_report(commander_report)
        return commander_report

    except Exception as error:
        print("Commander report failed.")
        print(f"Error: {error}")
        return None


def print_bullet_list(items):
    """Print a list in a readable bullet format."""
    if not items:
        print("- None")
        return

    for item in items:
        print(f"- {item}")


def print_analysis_result(analysis_result):
    """Print Gemini's structured output in a beginner-friendly format."""
    print("=" * 60)
    print("Gemini structured response:")
    print("Findings:")
    print_bullet_list(analysis_result.findings)
    print("Analysis:")
    print(analysis_result.analysis)
    print("Things to continue analyzing:")
    print_bullet_list(analysis_result.things_to_continue_analyzing)
    print("Action:")
    print(analysis_result.action)
    print("=" * 60)


def print_commander_report(commander_report):
    """Print the final commander report in a clear terminal format."""
    print("=" * 60)
    print("Final Commander Report")
    print("Summary:")
    print(commander_report.summary)
    print("Key findings:")
    print_bullet_list(commander_report.key_findings)
    print("Confidence level:")
    print(commander_report.confidence_level)
    print("Final assessment:")
    print(commander_report.final_assessment)
    print("Recommended next steps:")
    print_bullet_list(commander_report.recommended_next_steps)
    print("=" * 60)


def add_to_analyst_history(
    analyst_history,
    analyst_number,
    analysis_result,
    moondream_result=None,
):
    """Save a compact record of one successful analyst response."""
    history_item = {
        "analyst_number": analyst_number,
        "findings": analysis_result.findings,
        "analysis": analysis_result.analysis,
        "things_to_continue_analyzing": analysis_result.things_to_continue_analyzing,
        "action": analysis_result.action,
    }

    if moondream_result is not None:
        history_item["moondream"] = compact_moondream_result(moondream_result)
        history_item["moondream_annotated_image"] = moondream_result.get(
            "moondream_annotated_image"
        )

    analyst_history.append(history_item)


def add_moondream_to_saved_place(place_record):
    """Run Moondream on saved screenshots and update saved analyst history."""
    analysts = place_record.get("analysts", [])
    screenshots = place_record.get("screenshots", [])

    if not isinstance(analysts, list) or not isinstance(screenshots, list):
        print("Warning: saved place is missing analysts or screenshots.")
        return False

    added_moondream = False

    for analyst_index, analyst_item in enumerate(analysts):
        if not isinstance(analyst_item, dict):
            continue

        if analyst_has_moondream(analyst_item):
            continue

        if analyst_index >= len(screenshots):
            print("Warning: no saved screenshot found for one analyst item.")
            continue

        screenshot_path = Path(screenshots[analyst_index])

        if not screenshot_path.exists():
            print(f"Warning: saved screenshot does not exist: {screenshot_path}")
            continue

        moondream_result = analyze_image_with_moondream(screenshot_path)

        if moondream_result is None:
            continue

        analyst_item["moondream"] = compact_moondream_result(moondream_result)
        analyst_item["moondream_annotated_image"] = moondream_result.get(
            "moondream_annotated_image"
        )
        added_moondream = True

    return added_moondream


def analysis_says_image_is_black(analysis_text):
    """Check only clear black-image phrases so normal dark areas do not stop the loop."""
    analysis_text = analysis_text.lower()
    black_image_phrases = [
        "completely black",
        "entirely black",
        "image is black",
        "no visible satellite imagery",
    ]

    return any(phrase in analysis_text for phrase in black_image_phrases)


def update_view_state(latitude, longitude, zoom, action):
    """Update the next Google Earth view based on Gemini's requested action."""
    if action == "zoom-in":
        if zoom <= MIN_ZOOM:
            zoom = MIN_ZOOM
            print("Minimum zoom reached. Keeping current zoom.")
        else:
            next_zoom = zoom * ZOOM_IN_FACTOR

            if next_zoom < MIN_ZOOM:
                zoom = MIN_ZOOM
                print("Minimum zoom reached. Keeping current zoom.")
            else:
                zoom = next_zoom
                print(f"Next action: zooming in to {zoom:.2f}a")
    elif action == "zoom-out":
        if zoom >= MAX_ZOOM:
            print("Maximum zoom reached. Cannot zoom out further.")
        else:
            zoom = min(zoom * ZOOM_OUT_FACTOR, MAX_ZOOM)
            print(f"Next action: zooming out to {zoom:.2f}a")
    elif action == "move-left":
        longitude -= MOVE_DELTA
        print(f"Next action: moving left to longitude {longitude}")
    elif action == "move-right":
        longitude += MOVE_DELTA
        print(f"Next action: moving right to longitude {longitude}")
    elif action == "finish":
        print("Next action: finish")

    return latitude, longitude, zoom


def main():
    """Read the CSV, save screenshots, and analyze each image with Gemini."""
    print("Starting military base screenshot analyzer...")

    ORIGINAL_SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    MOONDREAM_SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Screenshot folders are ready.")

    results_data = load_existing_data()
    print(f"Loaded {len(results_data)} existing result(s) from {DATA_FILE}.")

    print(f"Reading CSV file: {CSV_FILE}")
    bases_df = pd.read_csv(CSV_FILE)
    rows_to_process = bases_df.head(ROWS_TO_PROCESS)

    satellite_agent = create_satellite_analysis_agent()
    commander_agent = create_commander_agent()
    driver = None

    try:
        for index, row in rows_to_process.iterrows():
            place_id = normalize_place_id(row["id"])
            country = row["country"]
            current_latitude = row["latitude"]
            current_longitude = row["longitude"]
            current_zoom = INITIAL_ZOOM
            existing_place = find_existing_place(results_data, place_id)

            if existing_place and place_has_gemini_history(existing_place):
                if place_has_moondream(existing_place):
                    print("Skipping place, Moondream already exists.")
                    continue

                print("Gemini exists but Moondream missing, running Moondream only.")
                added_moondream = add_moondream_to_saved_place(existing_place)

                if added_moondream:
                    commander_report = generate_commander_report(
                        commander_agent,
                        country,
                        existing_place.get("analysts", []),
                    )
                    existing_place["commander_report"] = (
                        commander_report.model_dump() if commander_report else None
                    )
                    save_data(results_data)
                    print(f"Updated Moondream results for place {place_id}.")
                else:
                    print("Warning: no Moondream results were added for this place.")

                continue

            safe_country = clean_filename_part(country)
            processed_screenshot_paths = []

            print("-" * 60)
            print(f"Processing place {place_id} from row {index}: {country}")
            print(
                f"Starting view: latitude {current_latitude}, "
                f"longitude {current_longitude}, zoom {current_zoom}a"
            )
            analyst_history = []

            if driver is None:
                driver = create_chrome_driver()

            for analyst_index in range(ANALYST_CALLS):
                filename = f"base_{index}_{safe_country}_analyst_{analyst_index}.jpg"

                original_path = ORIGINAL_SCREENSHOTS_DIR / filename
                processed_path = PROCESSED_SCREENSHOTS_DIR / filename
                google_earth_url = build_google_earth_url(
                    current_latitude,
                    current_longitude,
                    current_zoom,
                )

                print("-" * 60)
                print(f"Analyst iteration {analyst_index + 1} of {ANALYST_CALLS}")
                print(
                    f"Current view: latitude {current_latitude}, "
                    f"longitude {current_longitude}, zoom {current_zoom}a"
                )
                print(f"Opening Google Earth URL: {google_earth_url}")

                driver.get(google_earth_url)
                wait_for_page_to_load(driver)

                print("Taking screenshot...")
                screenshot_bytes = driver.get_screenshot_as_png()

                print(f"Saving original screenshot: {original_path}")
                save_original_jpeg(screenshot_bytes, original_path)

                print(f"Saving processed screenshot: {processed_path}")
                save_resized_jpeg(screenshot_bytes, processed_path)
                processed_screenshot_paths.append(str(processed_path))

                analysis_result = analyze_image_with_gemini(
                    satellite_agent,
                    processed_path,
                    country,
                    analyst_history,
                )

                if analysis_result is None:
                    print("No Gemini result returned. Stopping analyst loop early.")
                    break

                moondream_result = analyze_image_with_moondream(processed_path)

                add_to_analyst_history(
                    analyst_history,
                    analyst_index + 1,
                    analysis_result,
                    moondream_result,
                )

                print("Analyst findings:")
                print_bullet_list(analysis_result.findings)
                print(f"Analyst action: {analysis_result.action}")

                if analysis_says_image_is_black(analysis_result.analysis):
                    print(
                        "Analysis says the image is completely black. "
                        "Stopping analyst loop early."
                    )
                    break

                if analysis_result.action == "finish":
                    print("Gemini chose finish. Stopping analyst loop early.")
                    break

                current_latitude, current_longitude, current_zoom = update_view_state(
                    current_latitude,
                    current_longitude,
                    current_zoom,
                    analysis_result.action,
                )

            print(f"Finished row {index}.")
            commander_report = generate_commander_report(
                commander_agent,
                country,
                analyst_history,
            )

            place_result = {
                "place_id": place_id,
                "country": country,
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "final_zoom": current_zoom,
                "analysts": analyst_history,
                "commander_report": (
                    commander_report.model_dump() if commander_report else None
                ),
                "screenshots": processed_screenshot_paths,
            }

            if existing_place:
                existing_place.clear()
                existing_place.update(place_result)
            else:
                results_data.append(place_result)

            save_data(results_data)
            print(f"Saved results for place {place_id} to {DATA_FILE}.")

    finally:
        if driver is not None:
            print("Closing Chrome...")
            driver.quit()

    print("Done. All requested screenshots were processed.")


if __name__ == "__main__":
    main()
