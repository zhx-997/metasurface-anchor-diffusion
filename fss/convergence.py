import argparse
import csv
from pathlib import Path

import numpy as np

from .archive import DT, RESULTS
from .audit import notches, power
from .geometry import REFERENCE
from .response import spectrum


def report(work):
    cases = (("large120", "empty", 26), ("sub10", "empty", 26),
             ("boundary/empty", "empty", 26), ("extended4", "eps4", 18),
             ("boundary/eps4", "eps4", 18))
    with np.load(RESULTS/"reference.npz", allow_pickle=False) as data:
        baseline = {
            "empty": spectrum(data["empty"], data["air"], DT),
            "eps4": spectrum(data["eps4"], data["air_load"], DT),
        }
        reference = data["eps4"]
    for name, target, high in cases:
        folder = work/name
        with np.load(folder/"air.npz", allow_pickle=False) as a:
            air = a["trace"]
            if a["n"] != 120 or a["gap"] != 90 or len(air) != a["steps"].item():
                raise ValueError(f"Unexpected transverse or temporal mesh for {name}")
            pml = int(a["pml"])
            h = float(a["substrate_mm"])
            loss_ref = float(a["loss_ghz"])
        with np.load(folder/"y.npz", allow_pickle=False) as sample:
            np.testing.assert_array_equal(sample["code"], REFERENCE)
            trace = sample["trace"]
        if name == "extended4":
            np.testing.assert_array_equal(trace[:60000], reference)
        lengths = range(60000, len(air)+1, 30000) if target=="eps4" else (len(air),)
        for length in lengths:
            s = spectrum(trace[:length], air[:length], DT)
            f = s["ghz"]
            peaks = notches(f, s["s21"], high)
            if len(peaks) != 2:
                raise ValueError("Unexpected number of main notches")
            p = power(s)
            difference = abs(s["s21"] - baseline[target]["s21"])
            tail = trace[length-30000:length, 2]
            ft = abs(np.fft.rfft(tail*np.hanning(30000)))*4/30000
            freq = np.fft.rfftfreq(30000, DT)*1e-9
            mask = np.flatnonzero((freq > 48) & (freq < 50))
            k = mask[ft[mask].argmax()]
            yield dict(case=name, steps=length, substrate_mm=h, loss_ref_GHz=loss_ref,
                       pml_cells=pml, low_GHz=peaks[0,0], low_dB=peaks[0,1],
                       high_GHz=peaks[1,0], high_dB=peaks[1,1], comparison_end_GHz=high,
                       max_dS21=difference[f<=high].max(), power_max_compared=p[f<=high].max(),
                       power_max_to_32=p.max(), tail_GHz=freq[k], tail_amplitude=ft[k])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path(".work"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = list(report(args.work))
    for row in rows:
        print(row["case"], row["steps"], np.round([row[k] for k in
              ("low_GHz", "high_GHz", "max_dS21", "power_max_compared",
               "power_max_to_32", "tail_amplitude")], 7))
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
