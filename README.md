# Receiver simulator module for Baguette in the sky (bits-sim)

A module to compute raw measurements from positions and ephemeris.

The module depends on [Baguette in the sky](https://github.com/enkisaura/Baguette-In-The-Sky).

---
## Usage
```python
import bits
import bits_sim

# 1 Get pvt data
pvt_df = bits.utils.fast_parse(bits.utils.get_example_data_filepath("pvt", rover_type="fixed")[0], bits.parse.pvt.rmc)

# 2 Signal simulation
raw_df = bits_sim.signal_simulator(pvt_df)
```