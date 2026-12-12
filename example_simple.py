#!/usr/bin/env python3
"""Minimal example - SINGLE-FILE RFWebLab PA client v1.2.

The whole client is the neighboring file rfweblab_pa_v1_2.py: copy that one
file next to your script (MATLAB-style: one file, one function) and run:

    python3 example_simple.py
"""
import numpy as np
from rfweblab_pa_v1_2 import rfweblab_pa_meas_v1_2


def main():
    # IQ waveform sampled at 200 MHz (signal bandwidth < 160 MHz)
    rs = np.random.RandomState(42)
    x = rs.randn(5000) + 1j * rs.randn(5000)

    # One measurement -> (y, rmsout [dBm], idc [A], vdc [V]).
    # rmsin = -22 dBm is safely within the power limits for this waveform.
    # On failure, the returned values are empty.
    y, rmsout, idc, vdc = rfweblab_pa_meas_v1_2(x, rmsin=-22)

    if len(y) == 0:
        print('Measurement failed - check power limits and server status.')
        return

    print(f"{len(y)} output samples | {rmsout:.1f} dBm | {idc:.3f} A | {vdc:.1f} V")
    return y, rmsout, idc, vdc


if __name__ == '__main__':
    main()
