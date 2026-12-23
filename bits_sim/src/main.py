import numpy as np
import pandas as pd

import bits


def signal_simulator(pvt_df: pd.DataFrame,
                     ephemeris_df: pd.DataFrame | None = None, ephemeris_filepath: str | None = None,
                     constellation_list: list=["gal", "gps", "glo", "bei"], elevation_mask_deg:float=7.0,
                     max_iter: int=10, threshold_m: float = 1e-3) -> pd.DataFrame:
    """

    :param time: Time of simulated measurement (UTC)
    :param pvt_pd: BITS PVT dataframe, position of the receiver
    :param ephemeris_pd: BITS ephemeris dataframe
    :param ephemeris_filepath: Filepath to Rinex nav ephemeris
    :return:
    """
    ## Get ephemeris
    # Create an empty raw-like df with time and constellation informations
    empty_raw_dict = {
        "time": [pvt_df["time"].iloc[0]] * len(constellation_list),
        "gnss_id": constellation_list,
    }
    empty_raw_dict = pd.DataFrame(empty_raw_dict)

    # Get ephemeris corresponding to time/constellation
    ephemeris_df = bits.utils.get_ephemeris(empty_raw_dict, ephemeris_df, ephemeris_filepath, ignore_warnings=True)

    # Keep only the required constellations
    ephemeris_df = ephemeris_df[ephemeris_df["gnss_id"].isin(constellation_list)]


    ## Initialize raw dataframe
    raw_dict = {"time": [], "gnss_id": [], "sv_id": [], "prn_id": [],
              "pr_m": [], "corr_pr_m": [], "frequency_hz": [],
              "x_rx_m": [], "y_rx_m": [], "z_rx_m": []}

    # Add every possible SV
    raw_sv_dict = {"gnss_id": [], "sv_id": [], "prn_id": [],
                 "pr_m": [], "corr_pr_m": [], "frequency_hz": []}
    for sv_id in ephemeris_df["sv_id"].unique().tolist():
        gnss_id = sv_id[0:3]
        prn_id = int(sv_id[3:])

        raw_sv_dict["gnss_id"].append(gnss_id)
        raw_sv_dict["sv_id"].append(sv_id)
        raw_sv_dict["prn_id"].append(prn_id)
        raw_sv_dict["pr_m"].append(0.0)
        raw_sv_dict["corr_pr_m"].append(0.0)
        # Signal frequency
        if gnss_id == "gal":
            freq = bits.const.band_frequency["e1"]
        elif gnss_id == "gps":
            freq = bits.const.band_frequency["l1"]
        elif gnss_id == "glo":
            freq = bits.const.get_glo_freq(band="g1",
                                           slot=ephemeris_df.loc[ephemeris_df["sv_id"] == sv_id, "FreqNum"].iloc[0])
        elif gnss_id == "bei":
            freq = bits.const.band_frequency["b1c"]
        else:
            raise NameError(f"Unknown constellation {gnss_id}")
        raw_sv_dict["frequency_hz"].append(freq)

    # Add time/position from pvt dataframe
    meas_count = len(raw_sv_dict["sv_id"])
    for timestamp in pvt_df["time"].unique().tolist():
        time_mask = pvt_df["time"] == timestamp
        raw_dict["time"].extend([timestamp] * meas_count)
        raw_dict["gnss_id"].extend(raw_sv_dict["gnss_id"])
        raw_dict["sv_id"].extend(raw_sv_dict["sv_id"])
        raw_dict["prn_id"].extend(raw_sv_dict["prn_id"])
        raw_dict["pr_m"].extend(raw_sv_dict["pr_m"])
        raw_dict["corr_pr_m"].extend(raw_sv_dict["corr_pr_m"])
        raw_dict["frequency_hz"].extend(raw_sv_dict["frequency_hz"])
        raw_dict["x_rx_m"].extend([pvt_df.loc[time_mask, "x_rx_m"].iloc[0]] * meas_count)
        raw_dict["y_rx_m"].extend([pvt_df.loc[time_mask, "y_rx_m"].iloc[0]] * meas_count)
        raw_dict["z_rx_m"].extend([pvt_df.loc[time_mask, "z_rx_m"].iloc[0]] * meas_count)

    raw_df = pd.DataFrame(raw_dict)

    # Clean up
    raw_df = raw_df[raw_df["prn_id"] < 100] # Get rid of multiple observations of the same satellite
    raw_df.sort_values("time", inplace=True)
    raw_df.reset_index(drop=True, inplace=True)


    ## Compute range
    raw_df["old_corr_pr_m"] = 0.0
    old_raw_df = None
    for i in range(max_iter):
        # Compute SV position
        raw_df = bits.sv_model.get_sv_states(raw_df, pd_ephemeris=ephemeris_df)

        # Compute Range
        raw_df = compute_pseudorange(raw_df.copy())

        # Check convergence
        if (np.abs(raw_df["old_corr_pr_m"] - raw_df["corr_pr_m"])).max() < threshold_m:
            break

        raw_df["old_corr_pr_m"] = raw_df["corr_pr_m"]

    raw_df.drop(columns=["old_corr_pr_m"], inplace=True)


    ## Compute pseudorange
    raw_df = add_errors(raw_df=raw_df, ephemeris_df=ephemeris_df, pvt_df=pvt_df)


    ## Get rid of SV under elevation_mask_deg
    elevation_mask_rad = np.deg2rad(elevation_mask_deg)
    raw_df = raw_df[raw_df["elevation_rad"]>elevation_mask_rad]

    # Clean up
    raw_df.sort_values(by=["time", "gnss_id", "prn_id"], inplace=True)
    raw_df.reset_index(drop=True, inplace=True)

    return raw_df


def compute_pseudorange(raw_df: pd.DataFrame) -> pd.DataFrame:
    # Compute range
    raw_df["corr_pr_m"] = np.sqrt((raw_df["x_rx_m"] - raw_df["x_sv_m"])**2
                               + (raw_df["y_rx_m"] - raw_df["y_sv_m"])**2
                               + (raw_df["z_rx_m"] - raw_df["z_sv_m"])**2)
    raw_df["pr_m"] = raw_df["corr_pr_m"]

    return raw_df


def add_errors(raw_df: pd.DataFrame, ephemeris_df: pd.DataFrame, pvt_df: pd.DataFrame):
    raw_df["*range"] = raw_df["corr_pr_m"]
    raw_df["*pr_m"] = raw_df["corr_pr_m"]

    # Compute satellite clock bias
    raw_df = bits.single_point_positioning.get_clock_corrections(pd_gnss_raw=raw_df, pd_ephemeris=ephemeris_df)
    raw_df["*pr_m"] -= raw_df["clock_corr_m"].fillna(0)

    # Compute atmospheric errors
    xyz = raw_df[["x_rx_m", "y_rx_m", "z_rx_m"]]
    raw_df.drop(columns=["x_rx_m", "y_rx_m", "z_rx_m"], inplace=True) # Yeup... Just trust me on this
    raw_df = bits.single_point_positioning.get_sv_el_az(pd_gnss_raw=raw_df, pd_gnss_pvt=pvt_df)
    raw_df[["x_rx_m", "y_rx_m", "z_rx_m"]] = xyz

    raw_df = bits.single_point_positioning.get_atmospheric_corrections(pd_gnss_raw=raw_df, pd_ephemeris=ephemeris_df,
                                                                       pd_gnss_pvt=pvt_df)

    raw_df["*pr_m"] += raw_df["atm_corr_m"].fillna(0)

    # Save pr
    raw_df["corr_pr_m"] = raw_df["*range"]
    raw_df["pr_m"] = raw_df["*pr_m"]
    raw_df.drop(columns=["*range", "*pr_m"], inplace=True)

    return raw_df