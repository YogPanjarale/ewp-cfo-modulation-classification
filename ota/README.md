# Over-the-air captures

Scripts for the hardware results of the letter. Run them from the repository root.

**Setup.** Transmitter: Zynq-7020/AD9361 board. Receiver: Zynq-7010/AD9364 board, 2 m away. Stock antennas, USB links to
one host, Pluto-compatible firmware, reached through `pyadi-iio` (`pip install pyadi-iio`, plus libiio). 2.483 GHz,
1 MS/s, the simulation waveform (8 samples per symbol, root-raised-cosine roll-off 0.35, 128-sample frames).

**Burst** (`burst.py`). 63-symbol BPSK sync, 32-bit header (class, burst id, plan tag, CRC-8), 64-symbol QPSK pilot,
512 payload symbols of one class (31 frames), and a second copy of the pilot. The phase step between the two pilots,
about 5,000 samples apart, gives the reference offset. The transmitter repeats a train of 20 bursts (BPSK, QPSK, 8PSK,
QAM16, GFSK, four each); the letter scores the four linear classes.

**Steps**

```bash
python -m ota.capture list                                   # URIs of the two boards
python -m ota.capture probe --uri usb:TX --rx-uri usb:RX     # levels, clipping, natural offset
python -m ota.capture natural --uri usb:TX --rx-uri usb:RX --rx-trim-hz 44000 --run-id r01
python -m ota.capture sweep --uri usb:TX --rx-uri usb:RX --rx-trim-hz 44000 --run-id s01 --seed 101
python -m ota.process captures/r01                           # bursts, reference offsets, frames
python -m ota.score frames --net cnn2 --narrow <narrow best.pt> --wide <wide best.pt> \
    --runs captures/r01 ... captures/r16 --cache results/ota_natural.pt
python -m ota.score summary --cache results/ota_natural.pt   # add --per-step for a sweep (Fig. 4)
python figures/ota_sweep.py results/ota_sweep.json          # Fig. 4 from the sweep summary
```

- **probe:** set the RX gain until the signal is near -15 dBFS with no clipping. Our boards were about 44 kHz apart,
  outside the +-25 kHz bank, so the receiver LO is shifted by a fixed `--rx-trim-hz`.
- **natural:** no retuning, one buffer every 5 s for 5 min. The letter has 16 such runs.
- **sweep:** the receiver is retuned to 0, +-4, ..., +-24 kHz in shuffled order, 8 buffers per step. The letter has
  12 such runs, seeds 101-112.
- **process:** finds each burst, checks its header against the plan, measures its offset from the pilots and cuts the
  payload into frames, without correction. Output goes to `captures/<run-id>/processed/`.
- **score:** runs every method on every fifth frame of each burst, on the received frames (`real`) and on
  pilot-compensated frames with a new offset (`syn`, plus noise to 12 or 9 dB). `summary` gives medians over seeds and
  95% bootstrap intervals (runs, then bursts). Score the networks in the letter's order (cnn2 lstm adamr ffrcnet resnet
  feat gtmhtcm kef dstcn) to get its exact intervals.

Add `--sim` to `probe`, `natural` or `sweep` to try them without boards. The raw captures of the letter (about 9 GB) are
not in this repository.
