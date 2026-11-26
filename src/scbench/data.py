"""Load real overnight EEG from the Sleep-EDF database (PhysioNet) with sleep stages.

Data: Sleep Cassette study, healthy adults, scored in 30-s epochs by experts
(Kemp et al., 2000; Goldberger et al., 2000). MNE downloads the files the
first time and caches them in ~/mne_data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STAGE_MAP = {
    "Sleep stage W": "W",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",  # R&K stages 3 and 4 are merged into AASM N3
    "Sleep stage R": "REM",
}
STAGES = ["W", "N1", "N2", "N3", "REM"]
_STAGE_ID = {s: i + 1 for i, s in enumerate(STAGES)}


@dataclass
class Recording:
    subject: int
    raw: "mne.io.BaseRaw"  # noqa: F821 - single EEG channel, annotated
    channel: str


def load_recording(subject: int, channel: str = "Fpz-Cz", recording: int = 1,
                   wake_margin_min: float = 30.0) -> Recording:
    """Download (if needed) and load one night of one subject.

    Long stretches of daytime wake are cropped, keeping `wake_margin_min`
    minutes before the first and after the last sleep epoch, as is standard
    for this dataset.
    """
    import mne
    from mne.datasets.sleep_physionet.age import fetch_data

    files = fetch_data(subjects=[subject], recording=[recording], on_missing="warn", verbose=False)
    if not files:
        raise FileNotFoundError(f"Sleep-EDF has no recording {recording} for subject {subject}")
    psg_file, hyp_file = files[0]

    raw = mne.io.read_raw_edf(psg_file, stim_channel="Event marker", preload=True, verbose=False)
    matches = [ch for ch in raw.ch_names if channel in ch]
    if not matches:
        raise ValueError(f"channel {channel!r} not found; available: {raw.ch_names}")
    raw.pick([matches[0]])

    annot = mne.read_annotations(hyp_file)
    sleep = [i for i, d in enumerate(annot.description) if STAGE_MAP.get(d) not in (None, "W")]
    if sleep:
        first, last = annot.onset[sleep[0]], annot.onset[sleep[-1]] + annot.duration[sleep[-1]]
        margin = wake_margin_min * 60.0
        annot.crop(max(first - margin, 0.0), last + margin, verbose=False)
    raw.set_annotations(annot, emit_warning=False)
    return Recording(subject=subject, raw=raw, channel=matches[0])


def epochs_array(rec: Recording, l_freq: float | None = None, h_freq: float | None = None,
                 epoch_seconds: float = 30.0):
    """Filter the continuous EEG, cut it into scored epochs and return arrays.

    Returns
    -------
    data : ndarray (n_epochs, n_times), in microvolts
    stages : ndarray of str (n_epochs,)
    sfreq : float
    """
    import mne

    raw = rec.raw.copy()
    if l_freq is not None or h_freq is not None:
        raw.filter(l_freq, h_freq, picks="all", verbose=False)
    sfreq = raw.info["sfreq"]

    events, _ = mne.events_from_annotations(
        raw, event_id={d: _STAGE_ID[s] for d, s in STAGE_MAP.items()},
        chunk_duration=30.0, verbose=False)
    present = {s: i for s, i in _STAGE_ID.items() if i in set(events[:, 2])}
    ep = mne.Epochs(raw, events, event_id=present, tmin=0.0, tmax=30.0 - 1.0 / sfreq,
                    baseline=None, preload=True, picks="all", verbose=False)
    data = ep.get_data(picks="all")[:, 0, :] * 1e6  # volts -> microvolts
    id_to_stage = {i: s for s, i in _STAGE_ID.items()}
    stages = np.array([id_to_stage[i] for i in ep.events[:, 2]])

    # optional shorter epochs: split each 30-s scored epoch, keep its label
    n_sub = int(round(30.0 / epoch_seconds))
    if n_sub > 1:
        n_t = data.shape[1] // n_sub
        data = data[:, : n_t * n_sub].reshape(len(data) * n_sub, n_t)
        stages = np.repeat(stages, n_sub)
    return data, stages, sfreq
