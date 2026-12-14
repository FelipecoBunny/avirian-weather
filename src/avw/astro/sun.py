"""High-precision sunCheck generator using the `astral` library.

Computes sunrise, sunset, solar noon, civil dawn (-6 deg), and civil dusk (-6 deg)
for the next 10 local days in the city's fixed timezone, published as UTC Unix
epoch seconds so the phone's Swift solar implementation can be validated to
within 1 minute.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from astral import Observer
from astral.sun import sun


def compute_sun_check(
    lat_deg: float,
    lon_deg: float,
    issued_at_utc: int,
    utc_offset_seconds: int,
    num_days: int = 10,
) -> list[dict[str, str | int]]:
    """Compute 10 daily astronomical check records starting on the issue local date.

    Uses standard sea-level horizon (`elevation=0.0`) with atmospheric refraction
    (-0.833 deg for sunrise/sunset) and civil twilight depression (6.0 deg),
    matching NOAA / Apple Weather conventions.
    """
    local_tz = timezone(timedelta(seconds=utc_offset_seconds))
    start_local_date = datetime.fromtimestamp(issued_at_utc, tz=local_tz).date()
    observer = Observer(latitude=lat_deg, longitude=lon_deg, elevation=0.0)

    records: list[dict[str, str | int]] = []
    for offset in range(num_days):
        d = start_local_date + timedelta(days=offset)
        events = sun(observer, date=d, dawn_dusk_depression=6.0, tzinfo=local_tz)
        records.append(
            {
                "date": d.isoformat(),
                "civilDawn": int(round(events["dawn"].timestamp())),
                "sunrise": int(round(events["sunrise"].timestamp())),
                "solarNoon": int(round(events["noon"].timestamp())),
                "sunset": int(round(events["sunset"].timestamp())),
                "civilDusk": int(round(events["dusk"].timestamp())),
            }
        )

    return records
