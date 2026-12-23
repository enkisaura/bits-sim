#!/usr/bin/env python3

"""
Tests for bits_sim

Usage: Used from pytest
======
    python -m pytest -v
"""

import pandas as pd
import numpy as np
from bits import parse
from bits.src.utils import get_example_data_filepath, fast_parse

from bits_sim.src.main import signal_simulator

uncertainty = 15

# Parse data
raw_df = fast_parse(get_example_data_filepath("raw", rover_type="fixed")[0], parse.raw.rinex)
pvt_df = fast_parse(get_example_data_filepath("pvt", rover_type="fixed")[0], parse.pvt.rmc)
ephemeris_df = fast_parse(get_example_data_filepath("ephemeris", rover_type="fixed")[0], parse.ephemeris.rinex)

ephemeris_df = ephemeris_df[ephemeris_df["sv_id"] != "gal36"]


def test_main(verbose=False):
    sim_raw_df = signal_simulator(pvt_df, ephemeris_df=ephemeris_df)

    sim_raw_df = pd.merge_asof(sim_raw_df, raw_df[["time", "pr_m", "sv_id"]], on="time", by="sv_id",
                               tolerance=pd.Timedelta(seconds=0.5), direction="nearest", suffixes=("", "_gt"))

    sim_raw_df.dropna(subset=["pr_m_gt"], inplace=True)

    sim_raw_df["error"] = np.abs(sim_raw_df["pr_m_gt"] - sim_raw_df["pr_m"])

    for timestamp in sim_raw_df["time"]:
        mask = sim_raw_df["time"] == timestamp
        local_df = sim_raw_df[mask]

        if local_df.shape[0] < 4:
            continue

        sim_raw_df.loc[mask, "corrected_error"] = local_df["error"] - local_df["error"].iloc[0]

    report = f"Expected pseudorange accuracy: {uncertainty}m, estimated: mean {sim_raw_df["corrected_error"].mean()}m, max {sim_raw_df["corrected_error"].max()}m.\n"
    if verbose:
        print(report)

    txt = f"Baseline estimate does not meet the expected accuracy. {report}"

    assert sim_raw_df["corrected_error"].max() < uncertainty, txt


if __name__ == '__main__':
    test_main(verbose=True)