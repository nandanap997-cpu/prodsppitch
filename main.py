"""Command-line speaker identification using pretrained voice embeddings."""

import json
from pathlib import Path
import tempfile
from typing import Any

import librosa
import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
import soundfile as sf

from pitch import (
    FRAME_LENGTH,
    HOP_LENGTH,
    MAX_PITCH_HZ,
    MIN_PITCH_HZ,
    SAMPLE_RATE,
    get_pitch,
)

PROJECT_DIR = Path(__file__).resolve().parent
ENROLL_DIR = PROJECT_DIR / "enroll"
TEST_DIR = PROJECT_DIR / "test"
DATABASE_PATH = PROJECT_DIR / "database.json"
# Keep this conservative: the available test clips include quiet and short speech.
MIN_COSINE_SIMILARITY = 0.30
AMBIGUITY_MARGIN = 0.01
EMBEDDING_WINDOW_SECONDS = 3.0
EMBEDDING_HOP_SECONDS = 1.5
MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_CACHE = Path.home() / ".cache" / "speaker_pitch_id" / "spkrec-ecapa-voxceleb"
_SPEAKER_MODEL: Any | None = None


def _speaker_name(path: Path) -> str:
    """Use the part before '__' as the speaker label for numbered samples."""
    return path.stem.split("__", maxsplit=1)[0]


def _load_speaker_model() -> Any:
    """Load the pretrained ECAPA-TDNN speaker model on first use."""
    global _SPEAKER_MODEL
    if _SPEAKER_MODEL is None:
        try:
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy
        except ImportError as error:
            raise RuntimeError(
                "The speaker model dependencies are missing. Install the "
                "requirements in the Python 3.12 environment."
            ) from error

        print("Loading speaker model; the first run downloads its model files...")
        _SPEAKER_MODEL = EncoderClassifier.from_hparams(
            source=MODEL_SOURCE,
            savedir=str(MODEL_CACHE),
            run_opts={"device": "cpu"},
            local_strategy=LocalStrategy.COPY,
        )
    return _SPEAKER_MODEL


def _extract_embeddings(path: Path, model: Any) -> np.ndarray:
    """Embed voiced overlapping windows from the entire recording."""
    import torch

    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if audio.size < SAMPLE_RATE:
        raise ValueError(f"Recording must contain at least one second of audio: {path}")

    window_length = min(
        audio.size,
        int(EMBEDDING_WINDOW_SECONDS * SAMPLE_RATE),
    )
    hop_length = int(EMBEDDING_HOP_SECONDS * SAMPLE_RATE)
    last_start = audio.size - window_length
    starts = list(range(0, last_start + 1, hop_length))
    if not starts or starts[-1] != last_start:
        starts.append(last_start)

    windows = [audio[start : start + window_length] for start in starts]
    max_rms = max(float(np.sqrt(np.mean(window**2))) for window in windows)
    if max_rms < 1e-5:
        raise ValueError(f"No speech energy was detected in the recording: {path}")

    embeddings: list[np.ndarray] = []
    for window in windows:
        rms = float(np.sqrt(np.mean(window**2)))
        if rms < max_rms * 0.02:
            continue

        waveform = torch.from_numpy(np.asarray(window, dtype=np.float32)).unsqueeze(0)
        with torch.inference_mode():
            output = model.encode_batch(waveform)
        vector = output.squeeze().detach().cpu().numpy().astype(np.float64)
        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            embeddings.append(vector / norm)

    if not embeddings:
        raise ValueError(f"No usable speech windows were found: {path}")
    return np.stack(embeddings)


def _load_database() -> list[dict[str, Any]]:
    if not DATABASE_PATH.exists():
        return []
    with DATABASE_PATH.open("r", encoding="utf-8") as database_file:
        data = json.load(database_file)
    if not isinstance(data, list):
        raise ValueError(f"Invalid speaker database format: {DATABASE_PATH}")
    return data


def enroll_speakers() -> None:
    """Extract and save features for all WAV recordings in enroll/."""
    recordings = sorted(
        path for path in ENROLL_DIR.iterdir() if path.is_file() and path.suffix.lower() == ".wav"
    )
    if not recordings:
        print(f"No WAV recordings found in {ENROLL_DIR}")
        return

    try:
        model = _load_speaker_model()
    except RuntimeError as error:
        print(error)
        return

    database: list[dict[str, Any]] = []
    for path in recordings:
        try:
            pitch_hz, _ = get_pitch(path)
            embeddings = _extract_embeddings(path, model)
        except (OSError, ValueError) as error:
            print(f"Could not enroll {path.name}: {error}")
            continue

        speaker = _speaker_name(path)
        database.append(
            {
                "speaker": speaker,
                "file": path.name,
                "pitch_hz": pitch_hz,
                "embeddings": embeddings.tolist(),
            }
        )
        print(f"Enrolled {speaker} from {path.name} (pitch: {pitch_hz:.1f} Hz)")

    if not database:
        print("No recordings could be enrolled.")
        return
    with DATABASE_PATH.open("w", encoding="utf-8") as database_file:
        json.dump(database, database_file, indent=2)
    print(f"Saved {len(database)} recording(s) to {DATABASE_PATH.name}")


def _speaker_profiles(
    database: list[dict[str, Any]],
) -> dict[str, tuple[float, np.ndarray]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for recording in database:
        speaker = recording["speaker"]
        grouped.setdefault(speaker, []).append(recording)

    profiles: dict[str, tuple[float, np.ndarray]] = {}
    for speaker, recordings in grouped.items():
        if any("embeddings" not in recording for recording in recordings):
            raise ValueError(
                "The saved database uses the old MFCC format. Choose 1 to "
                "re-enroll recordings with the pretrained speaker model."
            )
        valid_pitch = [
            float(recording["pitch_hz"])
            for recording in recordings
            if float(recording["pitch_hz"]) > 0.0
        ]
        embedding_windows = [
            np.asarray(
                recording["embeddings"],
                dtype=np.float64,
            ).reshape(-1, len(recording["embeddings"][0]))
            for recording in recordings
        ]
        templates = np.concatenate(embedding_windows, axis=0)
        centroid = np.mean(templates, axis=0)
        centroid_norm = float(np.linalg.norm(centroid))
        if centroid_norm > 0.0:
            centroid /= centroid_norm
        median_pitch = float(np.median(valid_pitch)) if valid_pitch else 0.0
        profiles[speaker] = (median_pitch, centroid.reshape(1, -1))
    return profiles


def _pyin_pitch(path: Path) -> float | None:
    """Return librosa.pyin's median voiced estimate for comparison."""
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if audio.size < FRAME_LENGTH:
        return None

    pitches, voiced_flags, _ = librosa.pyin(
        audio,
        fmin=MIN_PITCH_HZ,
        fmax=MAX_PITCH_HZ,
        sr=SAMPLE_RATE,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )
    voiced_pitches = pitches[voiced_flags & np.isfinite(pitches)]
    return float(np.median(voiced_pitches)) if voiced_pitches.size else None


def identify_speaker() -> None:
    """Identify a WAV recording stored in test/."""
    test_name = input(f"Test WAV file path (inside {TEST_DIR.name}/): ").strip()
    entered_path = Path(test_name)
    if entered_path.is_absolute():
        test_path = entered_path
    elif entered_path.parts and entered_path.parts[0].casefold() == TEST_DIR.name.casefold():
        test_path = PROJECT_DIR / entered_path
    else:
        test_path = TEST_DIR / entered_path
    test_path = test_path.resolve()
    try:
        test_path.relative_to(TEST_DIR.resolve())
    except ValueError:
        print(f"Test WAV file must be inside {TEST_DIR}")
        return
    if not test_path.is_file() or test_path.suffix.lower() != ".wav":
        print(f"Test WAV file not found: {test_path}")
        return

    _identify_recording(test_path)


def identify_live_speaker() -> None:
    """Record a short microphone sample and identify its speaker."""
    duration_input = input("Recording duration in seconds [8]: ").strip()
    try:
        duration = float(duration_input) if duration_input else 8.0
    except ValueError:
        print("Please enter a number of seconds.")
        return
    if not 1.0 <= duration <= 20.0:
        print("Recording duration must be between 1 and 20 seconds.")
        return

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_path = Path(temp_file.name)

        print(
            f"Recording for {duration:g} seconds. Speak continuously "
            "in a quiet place..."
        )
        recording = sd.rec(
            int(duration * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
        )
        sd.wait()
        sf.write(temp_path, recording, SAMPLE_RATE)
        print("Recording complete.")
        _identify_recording(temp_path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _identify_recording(test_path: Path) -> None:
    """Compare an audio recording with enrolled speaker profiles."""
    database = _load_database()
    try:
        profiles = _speaker_profiles(database)
    except ValueError as error:
        print(error)
        return
    if not profiles:
        print("No enrolled speakers. Choose Enroll first.")
        return

    test_pitch, contour = get_pitch(test_path)
    try:
        model = _load_speaker_model()
        test_embeddings = _extract_embeddings(test_path, model)
    except RuntimeError as error:
        print(error)
        return
    except (OSError, ValueError) as error:
        print(f"Could not identify recording: {error}")
        return
    comparison_pitch = _pyin_pitch(test_path)

    print(f"Detected pitch: {test_pitch:.1f} Hz")
    if comparison_pitch is None:
        print("librosa.pyin pitch: unavailable")
    else:
        print(f"librosa.pyin pitch: {comparison_pitch:.1f} Hz")

    # Average cosine similarity over all overlapping windows of the full clip.
    similarities = {
        speaker: float(np.mean(test_embeddings @ centroid.T))
        for speaker, (_, centroid) in profiles.items()
    }

    identified_speaker: str | None = None
    if similarities:
        ranked_matches = sorted(
            similarities.items(), key=lambda match: match[1], reverse=True
        )
        best_speaker, best_similarity = ranked_matches[0]
        ambiguous = (
            len(ranked_matches) > 1
            and best_similarity - ranked_matches[1][1] < AMBIGUITY_MARGIN
        )
        print(
            f"Analyzed {len(test_embeddings)} overlapping voice window(s) "
            "from the recording."
        )
        print("Closest speaker matches (higher similarity is better):")
        for speaker, similarity in ranked_matches[:3]:
            print(f"  {speaker}: cosine similarity {similarity:.3f}")
        if best_similarity >= MIN_COSINE_SIMILARITY and not ambiguous:
            print(f"Speaker: {best_speaker}")
            identified_speaker = best_speaker
        else:
            if ambiguous:
                print(
                    f"Closest matches are too similar: {best_speaker} "
                    f"({best_similarity:.3f}) and {ranked_matches[1][0]} "
                    f"({ranked_matches[1][1]:.3f})"
                )
            print("Unknown speaker")
    else:
        print("Unknown speaker")

    _plot_results(test_path, contour, test_pitch, profiles, identified_speaker)


def _plot_results(
    test_path: Path,
    contour: np.ndarray,
    test_pitch: float,
    profiles: dict[str, tuple[float, np.ndarray]],
    identified_speaker: str | None,
) -> None:
    """Plot the test pitch contour and enrolled-speaker pitch comparison."""
    figure, (contour_axis, speakers_axis) = plt.subplots(2, 1, figsize=(8, 6))
    speaker_label = identified_speaker if identified_speaker else "Unknown speaker"
    figure.text(
        0.5,
        0.98,
        f"Speaker: {speaker_label}",
        ha="center",
        va="top",
        fontsize=18,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.9},
    )
    figure.suptitle(
        f"Audio: {test_path.name}",
        y=0.92,
        fontsize=11,
    )

    # Each contour sample is spaced one hop apart; NaNs leave unvoiced frames blank.
    times = np.arange(contour.size) * HOP_LENGTH / SAMPLE_RATE
    contour_axis.plot(times, contour, linewidth=1.2)
    contour_axis.text(
        0.02,
        0.95,
        f"Speaker: {speaker_label}",
        transform=contour_axis.transAxes,
        fontsize=12,
        fontweight="bold",
        verticalalignment="top",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.85},
    )
    contour_axis.set_title(f"Pitch contour: {test_path.name}")
    contour_axis.set_xlabel("Time (seconds)")
    contour_axis.set_ylabel("Pitch (Hz)")
    contour_axis.set_ylim(MIN_PITCH_HZ, MAX_PITCH_HZ)
    contour_axis.grid(True, alpha=0.3)

    speaker_names = list(profiles)
    speaker_pitches = [profiles[speaker][0] for speaker in speaker_names]
    if speaker_names:
        speakers_axis.bar(speaker_names, speaker_pitches, color="steelblue")
        speakers_axis.tick_params(axis="x", labelrotation=35)
        for label in speakers_axis.get_xticklabels():
            label.set_horizontalalignment("right")
    if test_pitch > 0.0:
        speakers_axis.axhline(
            test_pitch, color="red", linestyle="--", label="Test pitch"
        )
        speakers_axis.legend()
    speakers_axis.set_title("Median pitch by enrolled speaker")
    speakers_axis.set_xlabel("Speaker")
    speakers_axis.set_ylabel("Pitch (Hz)")
    speakers_axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    plt.show()


def main() -> None:
    ENROLL_DIR.mkdir(exist_ok=True)
    TEST_DIR.mkdir(exist_ok=True)

    while True:
        print("\nSpeaker Pitch Identification")
        print("1. Enroll (use Name.wav, Name__2.wav for extra samples)")
        print("2. Identify")
        print("3. Live identify (microphone)")
        print("4. Exit")
        choice = input("Choose an option: ").strip()

        if choice == "1":
            enroll_speakers()
        elif choice == "2":
            identify_speaker()
        elif choice == "3":
            identify_live_speaker()
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid option. Enter 1, 2, 3, or 4.")


if __name__ == "__main__":
    main()
