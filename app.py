import json
from pathlib import Path
from statistics import mean

import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data.json"


st.set_page_config(
    page_title="Satellite Imagery Analysis Dashboard",
    layout="wide",
)


def load_data():
    """Load analysis records from data.json with friendly error handling."""
    if not DATA_PATH.exists():
        st.error("data.json was not found in the project root.")
        st.info("Run the analysis pipeline first, then start this app with: streamlit run app.py")
        st.stop()

    try:
        with DATA_PATH.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as exc:
        st.error("data.json exists, but it is not valid JSON.")
        st.caption(f"JSON error: {exc}")
        st.stop()
    except OSError as exc:
        st.error("Could not read data.json.")
        st.caption(f"File error: {exc}")
        st.stop()

    if not isinstance(data, list):
        st.error("Invalid data format: expected data.json to contain a list of analyzed places.")
        st.stop()

    return data


def as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def show_list(title, values):
    st.subheader(title)
    items = as_list(values)
    if not items:
        st.caption("No information available.")
        return

    for item in items:
        st.markdown(f"- {item}")


def image_path_exists(path_value):
    if not path_value:
        return None

    path = Path(path_value)
    if not path.is_absolute():
        path = ROOT_DIR / path

    return path if path.exists() else None


def display_image(path_value, caption):
    path = image_path_exists(path_value)
    if path:
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Image file is missing: {path_value or 'no path provided'}")


def get_commander_report(place):
    report = place.get("commander_report")
    return report if isinstance(report, dict) else {}


def confidence_value(place):
    report = get_commander_report(place)
    value = report.get("confidence_level")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def has_moondream(place):
    for analyst in as_list(place.get("analysts")):
        if isinstance(analyst, dict) and (
            analyst.get("moondream") or analyst.get("moondream_annotated_image")
        ):
            return True
    return False


def place_label(place):
    country = place.get("country", "Unknown country")
    place_id = place.get("place_id", "unknown")
    lat = place.get("latitude", "n/a")
    lon = place.get("longitude", "n/a")
    return f"{country} | ID {place_id} | {lat}, {lon}"


def apply_sidebar_filters(data):
    st.sidebar.header("Filters")

    countries = sorted({place.get("country", "Unknown") for place in data})
    selected_country = st.sidebar.selectbox("Country", ["All countries"] + countries)

    filtered = data
    if selected_country != "All countries":
        filtered = [place for place in filtered if place.get("country", "Unknown") == selected_country]

    has_confidence_data = any(confidence_value(place) is not None for place in filtered)
    if has_confidence_data:
        confidence_range = st.sidebar.slider(
            "Commander confidence",
            min_value=0,
            max_value=10,
            value=(0, 10),
            step=1,
        )
        filtered = [
            place
            for place in filtered
            if confidence_value(place) is None
            or confidence_range[0] <= confidence_value(place) <= confidence_range[1]
        ]

    if not filtered:
        st.warning("No analyzed places match the selected filters.")
        st.stop()

    selected_label = st.sidebar.selectbox(
        "Place",
        [place_label(place) for place in filtered],
    )
    selected_place = filtered[[place_label(place) for place in filtered].index(selected_label)]

    return filtered, selected_place


def display_metrics(data):
    confidence_values = [confidence_value(place) for place in data if confidence_value(place) is not None]
    analyst_count = sum(len(as_list(place.get("analysts"))) for place in data)
    places_with_moondream = sum(1 for place in data if has_moondream(place))
    average_confidence = mean(confidence_values) if confidence_values else None

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total places analyzed", len(data))
    col2.metric("Total analyst reviews", analyst_count)
    col3.metric(
        "Average commander confidence",
        f"{average_confidence:.1f}/10" if average_confidence is not None else "n/a",
    )
    col4.metric("Places with Moondream results", places_with_moondream)


def display_place_summary(place):
    report = get_commander_report(place)

    st.header("Facility Assessment")

    info_col, report_col = st.columns([1, 2])
    with info_col:
        st.subheader("Selected Place")
        st.write(f"**Country:** {place.get('country', 'n/a')}")
        st.write(f"**Place ID:** {place.get('place_id', 'n/a')}")
        st.write(f"**Latitude:** {place.get('latitude', 'n/a')}")
        st.write(f"**Longitude:** {place.get('longitude', 'n/a')}")
        st.write(f"**Final zoom:** {place.get('final_zoom', 'n/a')}")
        st.write(f"**Confidence level:** {report.get('confidence_level', 'n/a')}")

    with report_col:
        st.subheader("Commander Report Summary")
        st.write(report.get("summary", "No commander report summary available."))

    show_list("Key Findings", report.get("key_findings"))

    st.subheader("Final Assessment")
    st.write(report.get("final_assessment", "No final assessment available."))

    show_list("Recommended Next Steps", report.get("recommended_next_steps"))


def display_detection_counts(detections):
    if not isinstance(detections, dict) or not detections:
        st.caption("No Moondream detection counts available.")
        return

    cols = st.columns(min(len(detections), 4))
    for index, (label, count) in enumerate(detections.items()):
        cols[index % len(cols)].metric(label.title(), count)


def display_analyst_iteration(analyst, index, screenshot_path=None):
    analyst_number = analyst.get("analyst_number", index + 1)
    st.subheader(f"Analyst Review {analyst_number}")

    left, right = st.columns([2, 1])

    with left:
        show_list("Visible Features", analyst.get("findings"))

        st.subheader("Analysis")
        st.write(analyst.get("analysis", "No analysis available."))

        show_list("Things to Continue Analyzing", analyst.get("things_to_continue_analyzing"))
        st.write(f"**Chosen action:** {analyst.get('action', 'n/a')}")

    with right:
        screenshot_path = (
            analyst.get("screenshot")
            or analyst.get("screenshot_path")
            or analyst.get("image_path")
            or screenshot_path
        )
        if screenshot_path:
            display_image(screenshot_path, "Analyst screenshot")
        else:
            st.warning("No screenshot image path was provided for this analyst review.")

    moondream = analyst.get("moondream")
    if isinstance(moondream, dict):
        st.divider()
        st.subheader("Moondream Results")
        display_detection_counts(moondream.get("detections"))
        st.write("**Moondream summary:**")
        st.write(moondream.get("summary", "No Moondream summary available."))
    else:
        st.caption("No Moondream results available for this analyst review.")

    annotated_path = analyst.get("moondream_annotated_image")
    if annotated_path:
        display_image(annotated_path, "Moondream annotated image")
    else:
        st.warning("No Moondream annotated image path was provided.")


def display_analyst_iterations(place):
    analysts = [analyst for analyst in as_list(place.get("analysts")) if isinstance(analyst, dict)]
    screenshots = as_list(place.get("screenshots"))
    st.header("Analyst Iterations")

    if not analysts:
        st.info("No analyst iterations are available for this place.")
        return

    for index, analyst in enumerate(analysts):
        analyst_number = analyst.get("analyst_number", index + 1)
        with st.expander(f"Analyst Review {analyst_number}", expanded=index == 0):
            screenshot_path = screenshots[index] if index < len(screenshots) else None
            display_analyst_iteration(analyst, index, screenshot_path)


def main():
    st.title("Satellite Imagery Analysis Dashboard")
    st.caption("Civilian-style review of visible features and facility assessment results.")

    data = load_data()
    display_metrics(data)
    st.divider()

    _, selected_place = apply_sidebar_filters(data)
    display_place_summary(selected_place)
    st.divider()
    display_analyst_iterations(selected_place)


if __name__ == "__main__":
    main()
