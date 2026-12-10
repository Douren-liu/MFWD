from datetime import datetime


def parse_capture_time(filename):
    parts = filename.split("_")

    date_part = parts[2]
    time_part = parts[3]

    datetime_text = f"{date_part}_{time_part}"

    capture_time = datetime.strptime(
        datetime_text,
        "%YY%mM%dD_%HH%MM%SS"
    )

    return capture_time

def calculate_relative_day(capture_time, first_capture):
    time_difference = capture_time - first_capture

    relative_day = (
        time_difference.total_seconds() / 86400
    )

    return relative_day

def calculate_relative_position(
    capture_time,
    first_capture,
    last_capture,
):
    total_duration = last_capture - first_capture
    elapsed_duration = capture_time - first_capture

    relative_position = (
        elapsed_duration.total_seconds()
        / total_duration.total_seconds()
    )

    return relative_position

def assign_period(relative_position):
    if relative_position < 1 / 3:
        return "early"

    elif relative_position < 2 / 3:
        return "middle"

    else:
        return "late"

def build_metadata_records(image_files, species, tray_id):
    capture_times = [
        parse_capture_time(image_path.name)
        for image_path in image_files
    ]

    first_capture = min(capture_times)
    last_capture = max(capture_times)

    records = []

    for image_path, capture_time in zip(
        image_files,
        capture_times,
    ):
        relative_position = calculate_relative_position(
            capture_time,
            first_capture,
            last_capture,
        )

        period = assign_period(relative_position)

        record = {
            "species": species,
            "tray_id": tray_id,
            "filename": image_path.name,
            "capture_time": capture_time,
            "relative_position": relative_position,
            "period": period,
        }

        records.append(record)

    return records