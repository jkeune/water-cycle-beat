#!/usr/bin/env python3
#
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#     "cdsapi>=0.7.7,<0.8",
#     "dask>=2026.11.0,<2027",
#     "imageio-ffmpeg>=0.6,<1",
#     "matplotlib>=3.10,<4",
#     "netCDF4>=1.7.5,<2",
#     "numpy>=2.5.5,<3",
#     "xarray>=2026.12.0,<2027",
# ]
# ///

"""Download ERA5-Land total evaporation as monthly or daily NetCDF data.

Daily data are derived from hourly ERA5-Land accumulations. Pixi creates
the environment declared above when the script is run:

    pixi run --script water_cycle_beat.py -- monthly \
        --start 1980-01 --end 2025-12

The CDS API also requires an account and a configured ~/.cdsapirc file.
"""

from __future__ import annotations

import argparse
import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cdsapi


DATASET_HOURLY = "reanalysis-era5-land"
DATASET_MONTHLY = "reanalysis-era5-land-monthly-means"
VARIABLE = "total_evaporation"
DATA_PATH = Path("/scratch/nejk/water-cycle-beat")
ACCENT_COLOR = "#0582CA"
HOURS = [f"{hour:02d}:00" for hour in range(24)]
ANIMATION_FPS = 24
ANIMATION_FRAMES_PER_MONTH = 4
ANIMATION_START_YEAR = 2020
ANIMATION_WINDOW_MONTHS = 60
ANIMATION_DOT_POSITION = 0.9
ANIMATION_OUTRO_SECONDS = 4
DOT_PULSE_HZ = 1.0


@dataclass(frozen=True, order=True)
class YearMonth:
    year: int
    month: int

    @classmethod
    def parse(cls, value: str) -> YearMonth:
        try:
            parsed = datetime.strptime(value, "%Y-%m")
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                f"{value!r} is not a valid year-month; use YYYY-MM"
            ) from error
        return cls(parsed.year, parsed.month)

    def next(self) -> YearMonth:
        if self.month == 12:
            return YearMonth(self.year + 1, 1)
        return YearMonth(self.year, self.month + 1)

    def days(self) -> list[str]:
        count = calendar.monthrange(self.year, self.month)[1]
        return [f"{day:02d}" for day in range(1, count + 1)]

    def __str__(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"


def iter_months(start: YearMonth, end: YearMonth) -> Iterator[YearMonth]:
    current = start
    while current <= end:
        yield current
        current = current.next()


def parse_area(value: str) -> tuple[float, float, float, float]:
    try:
        north, west, south, east = (float(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "area must contain four comma-separated numbers: north,west,south,east"
        ) from error

    if not (-90 <= south < north <= 90):
        raise argparse.ArgumentTypeError(
            "area latitudes must satisfy -90 <= south < north <= 90"
        )
    if not (-180 <= west < east <= 180):
        raise argparse.ArgumentTypeError(
            "area longitudes must satisfy -180 <= west < east <= 180"
        )
    return north, west, south, east


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download ERA5-Land total evaporation at monthly or daily frequency."
        ),
        epilog=(
            "Examples:\n"
            "  pixi run --script water_cycle_beat.py -- monthly "
            "--start 1980-01 --end 2025-12\n"
            "  pixi run --script water_cycle_beat.py -- monthly postprocess\n"
            "  pixi run --script water_cycle_beat.py -- monthly plot\n"
            "  pixi run --script water_cycle_beat.py -- monthly animate\n\n"
            "Daily mode downloads hourly data temporarily and sums the 24 hourly\n"
            "accumulations ending at 01:00 through 00:00 of the following day."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("frequency", choices=("monthly", "daily"))
    parser.add_argument(
        "stage",
        nargs="?",
        choices=("download", "postprocess", "plot", "animate"),
        default="download",
    )
    parser.add_argument("--start", type=YearMonth.parse, metavar="YYYY-MM")
    parser.add_argument("--end", type=YearMonth.parse, metavar="YYYY-MM")
    parser.add_argument(
        "--area",
        type=parse_area,
        default=(70.0, -180.0, 30.0, 180.0),
        metavar="N,W,S,E",
        help="bounding box (default: 70,-180,30,180)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_PATH,
        help=f"output directory (default: {DATA_PATH})",
    )
    parser.add_argument(
        "--shade-iqr",
        action="store_true",
        help="shade the spatial interquartile range when plotting",
    )
    return parser


def monthly_request(
    year: int,
    months: list[str],
    area: tuple[float, float, float, float],
) -> dict[str, object]:
    return {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": [VARIABLE],
        "year": [str(year)],
        "month": months,
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": list(area),
    }


def hourly_month_request(
    month: YearMonth,
    area: tuple[float, float, float, float],
) -> dict[str, object]:
    return {
        "variable": [VARIABLE],
        "year": str(month.year),
        "month": f"{month.month:02d}",
        "day": month.days(),
        "time": HOURS,
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": list(area),
    }


def midnight_request(
    month: YearMonth,
    area: tuple[float, float, float, float],
) -> dict[str, object]:
    return {
        "variable": [VARIABLE],
        "year": str(month.year),
        "month": f"{month.month:02d}",
        "day": ["01"],
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": list(area),
    }


def download(client: object, dataset: str, request: dict[str, object], path: Path) -> None:
    print(f"Downloading {path.name} ...", flush=True)
    client.retrieve(dataset, request).download(str(path))


def confirm_overwrite(path: Path) -> bool:
    if not path.exists():
        return True

    while True:
        answer = input(f"{path} already exists. Overwrite it? [y/N] ").strip().lower()
        if answer in {"y", "yes"}:
            return True
        if answer in {"", "n", "no"}:
            print(f"Skipping {path}")
            return False
        print("Please answer yes or no.")


def download_monthly(
    client: object,
    start: YearMonth,
    end: YearMonth,
    area: tuple[float, float, float, float],
    output_dir: Path,
) -> None:
    months_by_year: dict[int, list[str]] = {}
    for month in iter_months(start, end):
        months_by_year.setdefault(month.year, []).append(f"{month.month:02d}")

    for year, months in months_by_year.items():
        period = (
            str(year)
            if months == [f"{month:02d}" for month in range(1, 13)]
            else f"{year}-{months[0]}_{year}-{months[-1]}"
        )
        path = output_dir / f"era5_land_evaporation_monthly_{period}.nc"
        if not confirm_overwrite(path):
            continue
        download(
            client,
            DATASET_MONTHLY,
            monthly_request(year, months, area),
            path,
        )


def time_coordinate_name(dataset: object) -> str:
    for name in ("valid_time", "time"):
        if name in dataset.coords:
            return name
    raise ValueError("downloaded data have neither a 'valid_time' nor 'time' coordinate")


def collapse_expver(dataset: object) -> object:
    if "expver" not in dataset.dims:
        return dataset

    collapsed = dataset.isel(expver=0, drop=True)
    for index in range(1, dataset.sizes["expver"]):
        collapsed = collapsed.combine_first(dataset.isel(expver=index, drop=True))
    return collapsed


def coordinate_name(dataset: object, candidates: tuple[str, ...], kind: str) -> str:
    for name in candidates:
        if name in dataset.coords:
            return name
    raise ValueError(f"downloaded data have no {kind} coordinate")


def evaporation_variable_name(dataset: object) -> str:
    for name in ("e", "total_evaporation"):
        if name in dataset.data_vars:
            return name
    if len(dataset.data_vars) == 1:
        return next(iter(dataset.data_vars))
    raise ValueError(
        "cannot identify total evaporation among variables "
        f"{list(dataset.data_vars)}"
    )


def statistics_path(frequency: str, output_dir: Path) -> Path:
    return output_dir / f"era5_land_evaporation_{frequency}_nh_statistics.nc"


def downloaded_paths(frequency: str, output_dir: Path) -> list[Path]:
    statistics = statistics_path(frequency, output_dir)
    paths = sorted(output_dir.glob(f"era5_land_evaporation_{frequency}_*.nc"))
    paths = [path for path in paths if path != statistics]
    if not paths:
        raise FileNotFoundError(
            f"no downloaded {frequency} NetCDF files found in {output_dir}"
        )
    return paths


def postprocess_downloads(frequency: str, output_dir: Path) -> None:
    import numpy as np
    import xarray as xr

    output_path = statistics_path(frequency, output_dir)
    if not confirm_overwrite(output_path):
        return

    paths = downloaded_paths(frequency, output_dir)
    print(f"Postprocessing {len(paths)} {frequency} files ...", flush=True)

    with xr.open_mfdataset(paths, combine="by_coords") as opened:
        dataset = collapse_expver(opened)
        time_name = time_coordinate_name(dataset)
        latitude_name = coordinate_name(
            dataset, ("latitude", "lat"), "latitude"
        )
        longitude_name = coordinate_name(
            dataset, ("longitude", "lon"), "longitude"
        )
        variable_name = evaporation_variable_name(dataset)

        evaporation = dataset[variable_name].where(
            dataset[latitude_name] > 0,
            drop=True,
        )
        if evaporation.sizes.get(latitude_name, 0) == 0:
            raise ValueError("downloaded data contain no Northern Hemisphere pixels")

        evaporation = -1000.0 * evaporation
        latitude_weights = np.cos(np.deg2rad(evaporation[latitude_name]))
        spatial_dims = (latitude_name, longitude_name)
        weighted = evaporation.weighted(latitude_weights)

        # Exact weighted quantiles need each spatial core dimension in one chunk.
        quantile_evaporation = evaporation.chunk(
            {
                time_name: 1,
                latitude_name: -1,
                longitude_name: -1,
            }
        )
        quartiles = quantile_evaporation.weighted(latitude_weights).quantile(
            (0.25, 0.75),
            dim=spatial_dims,
        )

        q25 = quartiles.sel(quantile=0.25, drop=True)
        q75 = quartiles.sel(quantile=0.75, drop=True)
        statistics = xr.Dataset(
            {
                "mean_evaporation": weighted.mean(spatial_dims),
                "spatial_standard_deviation": weighted.std(spatial_dims),
                "spatial_q25": q25,
                "spatial_q75": q75,
                "spatial_iqr": q75 - q25,
                "land_pixel_count": evaporation.notnull().sum(spatial_dims),
            }
        ).sortby(time_name)

        for name in (
            "mean_evaporation",
            "spatial_standard_deviation",
            "spatial_q25",
            "spatial_q75",
            "spatial_iqr",
        ):
            statistics[name].attrs["units"] = "mm day-1"
        statistics.attrs.update(
            {
                "title": "Northern Hemisphere land evaporation statistics",
                "source": "ERA5-Land",
                "spatial_weighting": "cosine of latitude",
                "sign_convention": (
                    "ERA5-Land evaporation multiplied by -1000 to give "
                    "positive evaporation in mm day-1"
                ),
                "spread_note": (
                    "SD and quartiles describe spatial variability across land "
                    "pixels, not observational or model uncertainty."
                ),
            }
        )

        partial_path = output_path.with_suffix(output_path.suffix + ".part")
        statistics.to_netcdf(partial_path)
        partial_path.replace(output_path)

    print(f"Saved {output_path}")


def plot_statistics(
    frequency: str,
    output_dir: Path,
    shade_iqr: bool,
) -> None:
    import matplotlib.pyplot as plt
    import xarray as xr

    input_path = statistics_path(frequency, output_dir)
    if not input_path.exists():
        raise FileNotFoundError(
            f"{input_path} does not exist; run the postprocess stage first"
        )

    output_path = output_dir / f"era5_land_evaporation_{frequency}_nh.png"
    if not confirm_overwrite(output_path):
        return

    with xr.open_dataset(input_path) as statistics:
        time_name = time_coordinate_name(statistics)
        time = statistics[time_name].values
        mean = statistics["mean_evaporation"].values

        figure, axis = plt.subplots(figsize=(12, 6), dpi=150)
        if shade_iqr:
            axis.fill_between(
                time,
                statistics["spatial_q25"].values,
                statistics["spatial_q75"].values,
                color=ACCENT_COLOR,
                alpha=0.12,
                linewidth=0,
                label="Spatial IQR",
            )
        axis.plot(
            time,
            mean,
            color=ACCENT_COLOR,
            linewidth=1.6,
            label="NH land mean",
        )
        axis.set(
            title="The beat of Northern Hemisphere land evaporation",
            xlabel="",
            ylabel="Evaporation (mm day$^{-1}$)",
        )
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", color="#E6E6E6", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.margins(x=0)
        if shade_iqr:
            axis.legend(frameon=False)
        figure.patch.set_facecolor("white")
        axis.set_facecolor("white")
        figure.tight_layout()
        figure.savefig(output_path, facecolor="white", bbox_inches="tight")
        plt.close(figure)

    print(f"Saved {output_path}")


def animate_statistics(frequency: str, output_dir: Path) -> None:
    import imageio_ffmpeg
    import matplotlib.animation as mpl_animation
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle
    import numpy as np
    import xarray as xr

    input_path = statistics_path(frequency, output_dir)
    if not input_path.exists():
        raise FileNotFoundError(
            f"{input_path} does not exist; run the postprocess stage first"
        )

    output_path = (
        output_dir / f"era5_land_evaporation_{frequency}_nh_animation.mp4"
    )
    if not confirm_overwrite(output_path):
        return

    with xr.open_dataset(input_path) as statistics:
        time_name = time_coordinate_name(statistics)
        mean = statistics["mean_evaporation"]
        q25 = statistics["spatial_q25"]
        q75 = statistics["spatial_q75"]
        if frequency == "daily":
            mean = mean.resample({time_name: "MS"}).mean()
            q25 = q25.resample({time_name: "MS"}).mean()
            q75 = q75.resample({time_name: "MS"}).mean()
        time = mean[time_name].values
        days_in_month = mean[time_name].dt.days_in_month.values
        values = mean.values
        lower = q25.values
        upper = q75.values

    valid = np.isfinite(values) & np.isfinite(lower) & np.isfinite(upper)
    time = time[valid]
    days_in_month = days_in_month[valid]
    values = values[valid]
    lower = lower[valid]
    upper = upper[valid]
    if values.size < 2:
        raise ValueError("at least two finite monthly values are needed to animate")

    x = np.arange(values.size)
    monthly_totals = values * days_in_month
    rolling_annual_total = np.full(values.size, np.nan)
    rolling_annual_total[11:] = np.convolve(
        monthly_totals,
        np.ones(12),
        mode="valid",
    )
    years = time.astype("datetime64[Y]").astype(int) + 1970
    animation_start = int(
        np.searchsorted(
            time.astype("datetime64[M]"),
            np.datetime64(f"{ANIMATION_START_YEAR}-01"),
        )
    )
    animation_end = values.size - 1
    if animation_start > animation_end:
        raise ValueError(
            f"statistics end before the animation start year {ANIMATION_START_YEAR}"
        )

    annual_extrema: list[int] = []
    for year in np.unique(years):
        year_indices = np.flatnonzero(years == year)
        annual_extrema.extend(
            (
                int(year_indices[np.argmin(values[year_indices])]),
                int(year_indices[np.argmax(values[year_indices])]),
            )
        )
    annual_extrema_array = np.unique(annual_extrema).astype(float)

    context_start = max(0, animation_start - ANIMATION_WINDOW_MONTHS)
    detail_y_min = float(lower[context_start:].min())
    detail_y_max = float(upper[context_start:].max())
    detail_padding = max(
        (detail_y_max - detail_y_min) * 0.12,
        abs(detail_y_max) * 0.03,
        0.05,
    )
    overview_y_min = float(lower.min())
    overview_y_max = float(upper.max())
    overview_padding = max(
        (overview_y_max - overview_y_min) * 0.12,
        abs(overview_y_max) * 0.03,
        0.05,
    )

    figure = plt.figure(figsize=(12.8, 7.2), dpi=150)
    figure.patch.set_facecolor("white")
    grid = figure.add_gridspec(
        2,
        1,
        height_ratios=(1, 9),
        hspace=0.08,
        left=0.03,
        right=0.97,
        top=0.96,
        bottom=0.04,
    )
    overview_axis = figure.add_subplot(grid[0])
    detail_axis = figure.add_subplot(grid[1])
    for axis in (overview_axis, detail_axis):
        axis.set_facecolor("white")
        axis.set_axis_off()

    accent = ACCENT_COLOR
    overview_axis.fill_between(
        x,
        lower,
        upper,
        color="#EEEEEE",
        alpha=0.8,
        linewidth=0,
    )
    overview_axis.plot(
        x,
        values,
        color="#E4E4E4",
        linewidth=0.9,
        solid_capstyle="round",
    )
    overview_iqr = overview_axis.fill_between(
        x[: animation_start + 1],
        lower[: animation_start + 1],
        upper[: animation_start + 1],
        color=accent,
        alpha=0.09,
        linewidth=0,
    )
    (overview_trace,) = overview_axis.plot(
        [],
        [],
        color=accent,
        linewidth=1.1,
        solid_capstyle="round",
    )
    (overview_dot,) = overview_axis.plot(
        [],
        [],
        marker="o",
        markersize=4.5,
        markerfacecolor=accent,
        markeredgewidth=0,
        linestyle="none",
    )
    overview_axis.set_xlim(-2, values.size + 1)
    overview_axis.set_ylim(
        overview_y_min - overview_padding,
        overview_y_max + overview_padding,
    )

    annual_window_box = Rectangle(
        (animation_start - 12, 0),
        12,
        1,
        transform=detail_axis.get_xaxis_transform(),
        facecolor="#F3F3F3",
        edgecolor="none",
        zorder=0,
    )
    detail_axis.add_patch(annual_window_box)
    detail_iqr = detail_axis.fill_between(
        x[: animation_start + 1],
        lower[: animation_start + 1],
        upper[: animation_start + 1],
        color=accent,
        alpha=0.11,
        linewidth=0,
    )
    (detail_trace,) = detail_axis.plot(
        [],
        [],
        color=accent,
        linewidth=2.4,
        solid_capstyle="round",
    )
    (halo,) = detail_axis.plot(
        [],
        [],
        marker="o",
        markersize=18,
        markerfacecolor=accent,
        markeredgewidth=0,
        linestyle="none",
        zorder=2,
    )
    (detail_dot,) = detail_axis.plot(
        [],
        [],
        marker="o",
        markersize=9,
        markerfacecolor=accent,
        markeredgecolor="white",
        markeredgewidth=1.2,
        linestyle="none",
        zorder=3,
    )
    detail_axis.set_ylim(
        detail_y_min - detail_padding,
        detail_y_max + detail_padding,
    )
    annual_total_box = FancyBboxPatch(
        (0.902, 0.845),
        0.09,
        0.14,
        boxstyle="round,pad=0.004,rounding_size=0.008",
        transform=detail_axis.transAxes,
        facecolor="#F3F3F3",
        edgecolor="none",
        zorder=4,
    )
    detail_axis.add_patch(annual_total_box)
    annual_total_text = detail_axis.text(
        0.965,
        0.95,
        "",
        transform=detail_axis.transAxes,
        color=accent,
        fontsize=28,
        fontweight="bold",
        horizontalalignment="right",
        verticalalignment="top",
        zorder=5,
    )
    annual_total_unit = detail_axis.text(
        0.965,
        0.89,
        "mm yr$^{-1}$",
        transform=detail_axis.transAxes,
        color=accent,
        alpha=0.75,
        fontsize=11,
        horizontalalignment="right",
        verticalalignment="top",
        zorder=5,
    )
    question_text = detail_axis.text(
        0.5,
        0.68,
        "What is changing the beat of the water cycle?",
        transform=detail_axis.transAxes,
        color=accent,
        fontsize=26,
        fontweight="bold",
        horizontalalignment="center",
        verticalalignment="center",
        alpha=0,
        zorder=6,
    )
    share_text = detail_axis.text(
        0.5,
        0.54,
        "Share your science at EGU 2027",
        transform=detail_axis.transAxes,
        color="#3F3F3F",
        fontsize=19,
        horizontalalignment="center",
        verticalalignment="center",
        alpha=0,
        zorder=6,
    )
    session_text = detail_axis.text(
        0.5,
        0.46,
        "Submit to our session HS2.4.4",
        transform=detail_axis.transAxes,
        color=accent,
        fontsize=20,
        fontweight="bold",
        horizontalalignment="center",
        verticalalignment="center",
        alpha=0,
        zorder=6,
    )
    deadline_text = detail_axis.text(
        0.5,
        0.38,
        "Abstract deadline: 12 January 2027",
        transform=detail_axis.transAxes,
        color="#3F3F3F",
        fontsize=16,
        horizontalalignment="center",
        verticalalignment="center",
        alpha=0,
        zorder=6,
    )
    cta_texts = (question_text, share_text, session_text, deadline_text)

    def band_vertices(
        band_x: object,
        band_lower: object,
        band_upper: object,
    ) -> object:
        return np.concatenate(
            (
                np.column_stack((band_x, band_lower)),
                np.column_stack((band_x[::-1], band_upper[::-1])),
            )
        )

    def update(frame: tuple[float, int]) -> tuple[object, ...]:
        progress, animation_frame = frame
        data_index = int(np.floor(progress))
        dot_y = float(np.interp(progress, x, values))
        dot_lower = float(np.interp(progress, x, lower))
        dot_upper = float(np.interp(progress, x, upper))
        annual_total = float(np.interp(progress, x, rolling_annual_total))

        passed_x = x[: data_index + 1]
        passed_y = values[: data_index + 1]
        passed_lower = lower[: data_index + 1]
        passed_upper = upper[: data_index + 1]
        if progress > data_index:
            passed_x = np.append(passed_x, progress)
            passed_y = np.append(passed_y, dot_y)
            passed_lower = np.append(passed_lower, dot_lower)
            passed_upper = np.append(passed_upper, dot_upper)

        window_start = progress - (
            ANIMATION_WINDOW_MONTHS * ANIMATION_DOT_POSITION
        )
        window_end = window_start + ANIMATION_WINDOW_MONTHS
        detail_axis.set_xlim(window_start, window_end)
        annual_window_box.set_x(progress - 12)
        vertices = band_vertices(passed_x, passed_lower, passed_upper)
        overview_iqr.set_verts([vertices])
        detail_iqr.set_verts([vertices])
        overview_trace.set_data(passed_x, passed_y)
        detail_trace.set_data(passed_x, passed_y)
        overview_dot.set_data([progress], [dot_y])
        detail_dot.set_data([progress], [dot_y])
        halo.set_data([progress], [dot_y])
        annual_total_text.set_text(f"{annual_total:,.0f}")

        pulse = 0.5 + 0.5 * np.cos(
            2 * np.pi * DOT_PULSE_HZ * animation_frame / ANIMATION_FPS
        )
        distance_to_annual_extremum = float(
            np.min(np.abs(annual_extrema_array - progress))
        )
        annual_extremum_scale = 1 + 0.25 * np.exp(
            -0.5 * (distance_to_annual_extremum / 0.6) ** 2
        )
        overview_dot.set_alpha(0.6 + 0.4 * pulse)
        overview_dot.set_markersize(4.5 * annual_extremum_scale)
        detail_dot.set_alpha(0.7 + 0.3 * pulse)
        detail_dot.set_markersize(
            (8.5 + 2.0 * pulse) * annual_extremum_scale
        )
        halo.set_alpha(0.05 + 0.2 * pulse)
        halo.set_markersize((16 + 14 * pulse) * annual_extremum_scale)

        outro_frame = max(0, animation_frame - moving_frame_count + 1)
        question_alpha = min(1.0, outro_frame / (0.5 * ANIMATION_FPS))
        details_alpha = min(
            1.0,
            max(0.0, outro_frame - 0.75 * ANIMATION_FPS)
            / (0.5 * ANIMATION_FPS),
        )
        overview_trace.set_alpha(1 - 0.75 * question_alpha)
        detail_trace.set_alpha(1 - 0.75 * question_alpha)
        overview_iqr.set_alpha(0.09 * (1 - 0.8 * question_alpha))
        detail_iqr.set_alpha(0.11 * (1 - 0.8 * question_alpha))
        annual_window_box.set_alpha(1 - question_alpha)
        annual_total_box.set_alpha(1 - question_alpha)
        annual_total_text.set_alpha(1 - question_alpha)
        annual_total_unit.set_alpha(0.75 * (1 - question_alpha))
        question_text.set_alpha(question_alpha)
        for text in (share_text, session_text, deadline_text):
            text.set_alpha(details_alpha)

        return (
            overview_iqr,
            overview_trace,
            overview_dot,
            detail_iqr,
            detail_trace,
            detail_dot,
            halo,
            annual_total_text,
            annual_window_box,
            annual_total_box,
            annual_total_unit,
            *cta_texts,
        )

    moving_frame_count = (
        (animation_end - animation_start) * ANIMATION_FRAMES_PER_MONTH + 1
    )
    progress_frames = np.linspace(
        animation_start,
        animation_end,
        moving_frame_count,
    ).tolist()
    progress_frames.extend(
        [float(animation_end)] * (ANIMATION_OUTRO_SECONDS * ANIMATION_FPS)
    )
    frames = [
        (progress, animation_frame)
        for animation_frame, progress in enumerate(progress_frames)
    ]
    animation = mpl_animation.FuncAnimation(
        figure,
        update,
        frames=frames,
        interval=1000 / ANIMATION_FPS,
        blit=False,
    )

    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    writer = mpl_animation.FFMpegWriter(
        fps=ANIMATION_FPS,
        codec="libx264",
        bitrate=6000,
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        metadata={"title": "The beat of Northern Hemisphere land evaporation"},
    )
    print(f"Rendering {len(frames)} frames to {output_path.name} ...", flush=True)
    animation.save(output_path, writer=writer, dpi=150)
    plt.close(figure)
    print(f"Saved {output_path}")


def aggregate_hourly_month(hourly_path: Path, boundary_path: Path, output_path: Path) -> None:
    try:
        import numpy as np
        import xarray as xr
    except ImportError as error:
        raise RuntimeError(
            "daily mode requires xarray, dask, numpy, and a NetCDF backend; "
            "install the Pixi environment with: pixi install"
        ) from error

    with xr.open_dataset(hourly_path) as probe:
        time_name = time_coordinate_name(probe)

    hourly = xr.open_dataset(hourly_path, chunks={time_name: 24})
    boundary = xr.open_dataset(boundary_path, chunks={time_name: 1})
    try:
        combined = xr.concat(
            (collapse_expver(hourly), collapse_expver(boundary)),
            dim=time_name,
            data_vars="minimal",
            coords="minimal",
            compat="override",
        ).sortby(time_name)

        timestamps = combined[time_name].values
        if len(timestamps) < 25:
            raise ValueError("hourly download does not contain enough timestamps")
        differences = np.diff(timestamps).astype("timedelta64[h]")
        if not np.all(differences == np.timedelta64(1, "h")):
            raise ValueError("hourly download has missing or duplicate timestamps")

        month_start = timestamps[0].astype("datetime64[M]")
        next_month = month_start + np.timedelta64(1, "M")
        month_start_hour = month_start.astype("datetime64[h]")
        next_month_hour = next_month.astype("datetime64[h]")
        expected_count = (
            int((next_month_hour - month_start_hour) / np.timedelta64(1, "h")) + 1
        )
        if len(timestamps) != expected_count or timestamps[-1] != next_month_hour:
            raise ValueError(
                "hourly download does not span the complete month plus next midnight"
            )

        daily = combined.resample(
            {time_name: "1D"},
            closed="right",
            label="left",
        ).sum(keep_attrs=True, min_count=1)
        month_start_day = month_start.astype("datetime64[D]")
        next_month_day = next_month.astype("datetime64[D]")
        daily = daily.sel(
            {time_name: slice(month_start_day, next_month_day - np.timedelta64(1, "D"))}
        )
        daily.attrs["aggregation"] = (
            "Sum of 24 ERA5-Land hourly accumulations in (00:00, 24:00]."
        )
        daily.attrs["source_dataset"] = DATASET_HOURLY

        partial_path = output_path.with_suffix(output_path.suffix + ".part")
        daily.to_netcdf(partial_path)
        partial_path.replace(output_path)
    finally:
        hourly.close()
        boundary.close()


def download_daily(
    client: object,
    start: YearMonth,
    end: YearMonth,
    area: tuple[float, float, float, float],
    output_dir: Path,
) -> None:
    temporary_dir = output_dir / ".hourly"
    temporary_dir.mkdir(parents=True, exist_ok=True)

    for month in iter_months(start, end):
        output_path = output_dir / f"era5_land_evaporation_daily_{month}.nc"
        if not confirm_overwrite(output_path):
            continue

        hourly_path = temporary_dir / f"hourly_{month}.nc"
        boundary_path = temporary_dir / f"midnight_{month.next()}.nc"
        if not hourly_path.exists():
            download(
                client,
                DATASET_HOURLY,
                hourly_month_request(month, area),
                hourly_path,
            )
        if not boundary_path.exists():
            download(
                client,
                DATASET_HOURLY,
                midnight_request(month.next(), area),
                boundary_path,
            )

        print(f"Aggregating daily totals into {output_path.name} ...", flush=True)
        aggregate_hourly_month(hourly_path, boundary_path, output_path)
        hourly_path.unlink()
        boundary_path.unlink()

    try:
        temporary_dir.rmdir()
    except OSError:
        pass


# start main script
args = build_parser().parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

if args.stage == "download":
    if args.start is None or args.end is None:
        raise ValueError("--start and --end are required for downloading")
    if args.end < args.start:
        raise ValueError("--end must not be earlier than --start")

    client = cdsapi.Client()
    if args.frequency == "monthly":
        download_monthly(
            client,
            args.start,
            args.end,
            args.area,
            args.output_dir,
        )
    else:
        download_daily(
            client,
            args.start,
            args.end,
            args.area,
            args.output_dir,
        )
elif args.stage == "postprocess":
    postprocess_downloads(args.frequency, args.output_dir)
elif args.stage == "plot":
    plot_statistics(args.frequency, args.output_dir, args.shade_iqr)
else:
    animate_statistics(args.frequency, args.output_dir)
