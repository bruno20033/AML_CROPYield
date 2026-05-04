"""Country groupings (EU / AU / US) + helpers for resolving --country-group.

Every pipeline script accepts `--country-group {EU,AU,US,ALL}` and resolves
to the concrete lists below. Keeps the list canonical in one place.
"""
from __future__ import annotations

EU_COUNTRIES = [
    "AT", "BE", "BG", "CZ", "DE", "DK", "EE", "EL", "ES", "FI",
    "FR", "HR", "HU", "IE", "IT", "LT", "LV", "NL", "PL", "PT",
    "RO", "SE", "SI", "SK",
]
AU_COUNTRIES = ["AU"]
US_COUNTRIES = ["US"]

# Every country that has at least one crop in the consolidated scratch tree.
ALL_COUNTRIES = EU_COUNTRIES + AU_COUNTRIES + US_COUNTRIES

COUNTRY_GROUPS = {
    "EU": EU_COUNTRIES,
    "AU": AU_COUNTRIES,
    "US": US_COUNTRIES,
    "ALL": ALL_COUNTRIES,
}

# Crop coverage per region. AU has wheat only; US and EU have both.
CROPS_PER_GROUP = {
    "EU": ["maize", "wheat"],
    "AU": ["wheat"],
    "US": ["maize", "wheat"],
    "ALL": ["maize", "wheat"],
}

# All (crop, country) pairs the pipeline can produce. Subset of these will
# appear in /scratch depending on what yield data exists — fetch_data.py
# skips pairs with no source data.
ALL_DATASETS = (
    [("maize", c) for c in EU_COUNTRIES + US_COUNTRIES] +
    [("wheat", c) for c in EU_COUNTRIES + AU_COUNTRIES + US_COUNTRIES]
)


def resolve_datasets(
    country_group: str | None = None,
    countries: list[str] | None = None,
    crops: list[str] | None = None,
) -> list[str]:
    """Resolve to a list of ``<crop>_<country>`` dataset names.

    Precedence:
      1. Explicit ``countries`` list (crop filter applied if given).
      2. ``country_group`` string ("EU", "AU", "US", "ALL").
      3. Default: ALL.
    """
    if countries is None:
        group = (country_group or "ALL").upper()
        if group not in COUNTRY_GROUPS:
            raise ValueError(f"unknown country group {group!r}; choose from {list(COUNTRY_GROUPS)}")
        countries = COUNTRY_GROUPS[group]
        if crops is None:
            crops = CROPS_PER_GROUP[group]

    crops = crops or ["maize", "wheat"]
    out = []
    for crop, cc in ALL_DATASETS:
        if cc in countries and crop in crops:
            out.append(f"{crop}_{cc}")
    return sorted(out)


def classify_country(country: str) -> str:
    """Return 'EU' / 'AU' / 'US' / 'unknown' for a given ISO2 code."""
    if country in EU_COUNTRIES:
        return "EU"
    if country in AU_COUNTRIES:
        return "AU"
    if country in US_COUNTRIES:
        return "US"
    return "unknown"
