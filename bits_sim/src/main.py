import numpy as np
import pandas as pd

import bits
import time


def emulate_epoch(time: np.datetime64, pvt_pd: pd.DataFrame | None,
                  ephemeris_pd: pd.DataFrame | None = None, ephemeris_filepath: str | None = None,
                  constellation_list: list=["gal", "gps", "glo", "bei"], elevation_mask_deg:float=5.0,
                  max_iter: int=10, threshold_m: float = 1e-3) -> pd.DataFrame:
    """

    :param time: Time of simulated measurement (UTC)
    :param pvt_pd: BITS PVT dataframe, position of the receiver
    :param ephemeris_pd: BITS ephemeris dataframe
    :param ephemeris_filepath: Filepath to Rinex nav ephemeris
    :return:
    """
    #TODO
    time = time.astype("datetime64[ns]")

    # Initialize raw dataframe
    gnss_raw_init_dict = {
        "time": [time]*len(constellation_list),
        "gnss_id": constellation_list,
    }
    gnss_raw_init_pd = pd.DataFrame(gnss_raw_init_dict)

    # Get ephemeris
    pd_ephemeris = bits.utils.get_ephemeris(gnss_raw_init_pd, ephemeris_pd, ephemeris_filepath, ignore_warnings=True)
    pd_ephemeris = pd_ephemeris[pd_ephemeris["gnss_id"].isin(constellation_list)]

    # Get available SV
    sv_list = pd_ephemeris["sv_id"].unique().tolist()

    # Initialize raw dataframe, again
    gnss_raw_init_dict = {"time": [], "gnss_id": [], "sv_id": [], "prn_id": [],
                          "pr_m": [], "corr_pr_m": [], "frequency_hz": [],
                          "x_rx_m": [], "y_rx_m": [], "z_rx_m": []}
    for sv in sv_list:
        gnss_id = sv[0:3]
        gnss_raw_init_dict["time"].append(time)
        gnss_raw_init_dict["gnss_id"].append(gnss_id)
        gnss_raw_init_dict["sv_id"].append(sv)
        gnss_raw_init_dict["prn_id"].append(int(sv_list[0][3:]))
        gnss_raw_init_dict["pr_m"].append(0.0)
        gnss_raw_init_dict["corr_pr_m"].append(0.0)
        gnss_raw_init_dict["x_rx_m"].append(pvt_pd.loc[pvt_pd["time"] == time, "x_rx_m"].iloc[0])
        gnss_raw_init_dict["y_rx_m"].append(pvt_pd.loc[pvt_pd["time"] == time, "y_rx_m"].iloc[0])
        gnss_raw_init_dict["z_rx_m"].append(pvt_pd.loc[pvt_pd["time"] == time, "z_rx_m"].iloc[0])
        if gnss_id == "gal":
            freq = bits.const.band_frequency["e1"]
        elif gnss_id == "gps":
            freq = bits.const.band_frequency["l1"]
        elif gnss_id == "glo":
            freq = bits.const.get_glo_freq(band="g1", slot=pd_ephemeris.loc[pd_ephemeris["sv_id"] == sv, "FreqNum"].iloc[0])
        elif gnss_id == "bei":
            freq = bits.const.band_frequency["b1c"]
        else:
            raise NameError(f"Unknown constellation {gnss_id}")
        gnss_raw_init_dict["frequency_hz"].append(freq)

    gnss_raw_init_pd = pd.DataFrame(gnss_raw_init_dict)

    # Compute first sv state estimate
    gnss_raw_init_pd = bits.sv_model.get_sv_states(gnss_raw_init_pd, pd_ephemeris=pd_ephemeris)

    # Compute pseudorange
    for i in range(max_iter):
        new_gnss_raw_init_pd = compute_pseudorange(gnss_raw_init_pd.copy())
        if (new_gnss_raw_init_pd["corr_pr_m"] - gnss_raw_init_pd["corr_pr_m"]).max() < threshold_m:
            break
        gnss_raw_init_pd = new_gnss_raw_init_pd

        # Recompute SV position
        gnss_raw_init_pd = bits.sv_model.get_sv_states(gnss_raw_init_pd, pd_ephemeris=pd_ephemeris)
    gnss_raw_init_pd = new_gnss_raw_init_pd

    # Add errors
    gnss_raw_init_pd = add_errors(raw_df=gnss_raw_init_pd, ephemeris_df=pd_ephemeris, pvt_df=pvt_pd)

    return gnss_raw_init_pd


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

if __name__ == '__main__':
    time = np.datetime64("2022-01-10T00:00:00")
    time = time.astype("datetime64[ns]")

    pvt_dict = {
        "time": [time],
        "lat": [50.62654],
        "lon": [3.06824],
        "alt": [0.0]
    }

    x, y, z = bits.convert.space.wgs_to_ecef(pvt_dict["lat"], pvt_dict["lon"], pvt_dict["alt"])

    pvt_dict["x_rx_m"] = x
    pvt_dict["y_rx_m"] = y
    pvt_dict["z_rx_m"] = z

    pvt_df = pd.DataFrame(pvt_dict)

    emulate_epoch(time, pvt_df)