import re
import time
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from webdriver_manager.chrome import ChromeDriverManager


# Process only the first 5 rows, as requested.
ROWS_TO_PROCESS = 5

# Input and output paths.
CSV_FILE = Path("military_bases.csv")
ORIGINAL_SCREENSHOTS_DIR = Path("screenshots_original")
PROCESSED_SCREENSHOTS_DIR = Path("screenshots_processed")

# Final processed image width. Height is calculated automatically.
PROCESSED_IMAGE_WIDTH = 1024

# Google Earth can keep loading 3D imagery after the HTML page is ready.
# This short pause gives the scene time to become visible before the screenshot.
GOOGLE_EARTH_EXTRA_WAIT_SECONDS = 10


def clean_filename_part(value):
    """Convert country names into safe filename text."""
    text = str(value).strip()
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", text)
    return text.strip("_") or "unknown"


def build_google_earth_url(latitude, longitude):
    """Build the Google Earth URL for a single latitude/longitude pair."""
    return (
        f"https://earth.google.com/web/@"
        f"{latitude},{longitude},1500a,35y,0h,0t,0r"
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


def main():
    """Read the CSV, open Google Earth for each base, and save screenshots."""
    print("Starting military base screenshot analyzer...")

    ORIGINAL_SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Screenshot folders are ready.")

    print(f"Reading CSV file: {CSV_FILE}")
    bases_df = pd.read_csv(CSV_FILE)
    rows_to_process = bases_df.head(ROWS_TO_PROCESS)

    driver = create_chrome_driver()

    try:
        for index, row in rows_to_process.iterrows():
            country = row["country"]
            latitude = row["latitude"]
            longitude = row["longitude"]

            safe_country = clean_filename_part(country)
            filename = f"base_{index}_{safe_country}.jpg"

            original_path = ORIGINAL_SCREENSHOTS_DIR / filename
            processed_path = PROCESSED_SCREENSHOTS_DIR / filename
            google_earth_url = build_google_earth_url(latitude, longitude)

            print("-" * 60)
            print(f"Processing row {index}: {country}")
            print(f"Latitude: {latitude}, Longitude: {longitude}")
            print(f"Opening Google Earth URL: {google_earth_url}")

            driver.get(google_earth_url)
            wait_for_page_to_load(driver)

            print("Taking screenshot...")
            screenshot_bytes = driver.get_screenshot_as_png()

            print(f"Saving original screenshot: {original_path}")
            save_original_jpeg(screenshot_bytes, original_path)

            print(f"Saving processed screenshot: {processed_path}")
            save_resized_jpeg(screenshot_bytes, processed_path)

            print(f"Finished row {index}.")

    finally:
        print("Closing Chrome...")
        driver.quit()

    print("Done. All requested screenshots were processed.")


if __name__ == "__main__":
    main()
