# Receiver simulator module for Baguette in the sky (bits-sim)

A module to compute raw measurements from positions and ephemeris.

The module depends on [Baguette in the sky](https://github.com/enkisaura/Baguette-In-The-Sky).

---
## Usage
```python
from bits import parse
from bits.src.utils import get_example_data_filepath, fast_parse
from bits_sim.src.main import signal_simulator

# 1 Get pvt data
pvt_df = fast_parse(get_example_data_filepath("pvt", rover_type="fixed")[0], parse.pvt.rmc)

# 2 Signal simulation
raw_df = signal_simulator(pvt_df)
```