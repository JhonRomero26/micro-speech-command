```audio_utils.py
import numpy as np
import tensorflow as tf
import webrtcvad

from tensorflow.lite.experimental.microfrontend.python.ops import (
    audio_microfrontend_op as frontend_op,
)
from scipy.io import wavfile

from pymicro_features import MicroFrontend


def generate_features_for_clip(
    audio_samples: np.ndarray, step_ms: int = 20, use_c: bool = True
):
    """Generates spectrogram features for the given audio data.

    Args:
        audio_samples (numpy.ndarray): The clip's audio samples.
        step_ms (int, optional): The window step size in ms. Defaults to 20.
        use_c (bool, optional): Whether to use the C implementation of the microfrontend via pymicro-features. Defaults to True.

    Raises:
        ValueError: If the provided audio data is not a 16-bit integer array.


    Returns:
        numpy.ndarray: The spectrogram features for the provided audio clip.
    """

    # Convert any float formatted audio data to an int16 array
    if audio_samples.dtype in (np.float32, np.float64):
        audio_samples = np.clip((audio_samples * 32768), -32768, 32767).astype(np.int16)

    if use_c:
        audio_samples = audio_samples.tobytes()
        micro_frontend = MicroFrontend()
        features = []
        audio_idx = 0
        num_audio_bytes = len(audio_samples)
        while audio_idx + 160 * 2 < num_audio_bytes:
            frontend_result = micro_frontend.ProcessSamples(
                audio_samples[audio_idx : audio_idx + 160 * 2]
            )
            audio_idx += frontend_result.samples_read * 2
            if frontend_result.features:
                features.append(frontend_result.features)

        return np.array(features).astype(np.float32)

    with tf.device("/cpu:0"):
        # The default settings match the TFLM preprocessor settings.
        # Preproccesor model is available from the tflite-micro repository, accessed December 2023.
        micro_frontend = frontend_op.audio_microfrontend(
            tf.convert_to_tensor(audio_samples),
            sample_rate=16000,
            window_size=30,
            window_step=step_ms,
            num_channels=40,
            upper_band_limit=7500,
            lower_band_limit=125,
            enable_pcan=True,
            min_signal_remaining=0.05,
            out_scale=1,
            out_type=tf.uint16,
        )

        spectrogram = micro_frontend.numpy()
        return spectrogram


def save_clip(audio_samples: np.ndarray, output_file: str) -> None:
    """Saves an audio clip's sample as a wave file.

    Args:
        audio_samples (numpy.ndarray): The clip's audio samples.
        output_file (str): Path to the desired output file.
    """
    if audio_samples.dtype in (np.float32, np.float64):
        audio_samples = (audio_samples * 32767).astype(np.int16)
    wavfile.write(output_file, 16000, audio_samples)


def remove_silence_webrtc(
    audio_data: np.ndarray,
    frame_duration: float = 0.030,
    sample_rate: int = 16000,
    min_start: int = 2000,
) -> np.ndarray:
    """Uses webrtc voice activity detection to remove silence from the clips

    Args:
        audio_data (numpy.ndarray): The input clip's audio samples.
        frame_duration (float): The frame_duration for webrtcvad. Defaults to 0.03.
        sample_rate (int): The audio's sample rate. Defaults to 16000.
        min_start: (int): The number of audio samples from the start of the clip to always include. Defaults to 2000.

    Returns:
        numpy.ndarray: Array with the trimmed audio clip's samples.
    """
    vad = webrtcvad.Vad(0)

    # webrtcvad expects int16 arrays as input, so convert if audio_data is a float
    float_type = audio_data.dtype in (np.float32, np.float64)
    if float_type:
        audio_data = (audio_data * 32767).astype(np.int16)

    filtered_audio = audio_data[0:min_start].tolist()

    step_size = int(sample_rate * frame_duration)

    for i in range(min_start, audio_data.shape[0] - step_size, step_size):
        vad_detected = vad.is_speech(
            audio_data[i : i + step_size].tobytes(), sample_rate
        )
        if vad_detected:
            # If voice activity is detected, add it to filtered_audio
            filtered_audio.extend(audio_data[i : i + step_size].tolist())

    # If the original audio data was a float array, convert back
    if float_type:
        trimmed_audio = np.array(filtered_audio)
        return np.array(trimmed_audio / 32767).astype(np.float32)

    return np.array(filtered_audio).astype(np.int16)
```

```augmentation.py
import audiomentations
import warnings

import numpy as np

from typing import List, Optional


class Augmentation:
    """A class that handles applying augmentations to audio clips.

    Args:
        augmentation_duration_s (float): The duration of the augmented clip in seconds.
        augmentation_probabilities (dict, optional): Dictionary that specifies each augmentation's probability of being applied. Defaults to { "SevenBandParametricEQ": 0.0, "TanhDistortion": 0.0, "PitchShift": 0.0, "BandStopFilter": 0.0, "AddColorNoise": 0.25, "AddBackgroundNoise": 0.75, "Gain": 1.0, "GainTransition": 0.25, "RIR": 0.5, }.
        impulse_paths (List[str], optional): List of directory paths that contain room impulse responses that the audio clip is reverberated with. If the list is empty, then reverberation is not applied. Defaults to [].
        background_paths (List[str], optional): List of directory paths that contain audio clips to be mixed into the audio clip. If the list is empty, then the background augmentation is not applied. Defaults to [].
        background_min_snr_db (int, optional): The minimum signal to noise ratio for mixing in background audio. Defaults to -10.
        background_max_snr_db (int, optional): The maximum signal to noise ratio for mixing in background audio. Defaults to 10.
        min_gain_db (float, optional): The minimum gain for the gain augmentation. Defaults to -45.0.
        max_gain_db (float, optional): The mmaximum gain for the gain augmentation. Defaults to 0.0.
        min_gain_transition_db (float, optional): The minimum gain for the gain transition augmentation. Defaults to -10.0.
        max_gain_transition_db (float, optional): The mmaximum gain for the gain transition augmentation. Defaults to 10.0.
        min_jitter_s (float, optional): The minimum duration in seconds that the original clip is positioned before the end of the augmented audio. Defaults to 0.0.
        max_jitter_s (float, optional): The maximum duration in seconds that the original clip is positioned before the end of the augmented audio. Defaults to 0.0.
        truncate_randomly: (bool, option): If true, the clip is truncated to the specified duration randomly. Otherwise, the start of the clip is truncated.
    """

    def __init__(
        self,
        augmentation_duration_s: Optional[float] = None,
        augmentation_probabilities: dict = {
            "SevenBandParametricEQ": 0.0,
            "TanhDistortion": 0.0,
            "PitchShift": 0.0,
            "BandStopFilter": 0.0,
            "AddColorNoise": 0.25,
            "AddBackgroundNoise": 0.75,
            "Gain": 1.0,
            "GainTransition": 0.25,
            "RIR": 0.5,
        },
        impulse_paths: List[str] = [],
        background_paths: List[str] = [],
        background_min_snr_db: int = -10,
        background_max_snr_db: int = 10,
        color_min_snr_db: int = 10,
        color_max_snr_db: int = 30,
        min_gain_db: float = -45,
        max_gain_db: float = 0,
        min_gain_transition_db: float = -10,
        max_gain_transition_db: float = 10,
        min_jitter_s: float = 0.0,
        max_jitter_s: float = 0.0,
        truncate_randomly: bool = False,
    ):
        self.truncate_randomly = truncate_randomly
        ############################################
        # Configure audio duration and positioning #
        ############################################

        self.min_jitter_samples = int(min_jitter_s * 16000)
        self.max_jitter_samples = int(max_jitter_s * 16000)

        if augmentation_duration_s is not None:
            self.augmented_samples = int(augmentation_duration_s * 16000)
        else:
            self.augmented_samples = None

        assert (
            self.min_jitter_samples <= self.max_jitter_samples
        ), "Minimum jitter must be less than or equal to maximum jitter."

        #######################
        # Setup augmentations #
        #######################

        # If either the background_paths or impulse_paths are not specified, use an identity transform instead
        def identity_transform(samples, sample_rate):
            return samples

        background_noise_augment = audiomentations.Lambda(
            transform=identity_transform, p=0.0
        )
        reverb_augment = audiomentations.Lambda(transform=identity_transform, p=0.0)

        if len(background_paths):
            background_noise_augment = audiomentations.AddBackgroundNoise(
                p=augmentation_probabilities.get("AddBackgroundNoise", 0.0),
                sounds_path=background_paths,
                min_snr_db=background_min_snr_db,
                max_snr_db=background_max_snr_db,
            )

        if len(impulse_paths) > 0:
            reverb_augment = audiomentations.ApplyImpulseResponse(
                p=augmentation_probabilities.get("RIR", 0.0),
                ir_path=impulse_paths,
            )

        # Based on openWakeWord's augmentations, accessed on February 23, 2024.
        self.augment = audiomentations.Compose(
            transforms=[
                audiomentations.SevenBandParametricEQ(
                    p=augmentation_probabilities.get("SevenBandParametricEQ", 0.0),
                    min_gain_db=-6,
                    max_gain_db=6,
                ),
                audiomentations.TanhDistortion(
                    p=augmentation_probabilities.get("TanhDistortion", 0.0),
                    min_distortion=0.0001,
                    max_distortion=0.10,
                ),
                audiomentations.PitchShift(
                    p=augmentation_probabilities.get("PitchShift", 0.0),
                    min_semitones=-3,
                    max_semitones=3,
                ),
                audiomentations.BandStopFilter(
                    p=augmentation_probabilities.get("BandStopFilter", 0.0),
                ),
                audiomentations.AddColorNoise(
                    p=augmentation_probabilities.get("AddColorNoise", 0.0),
                    min_snr_db=color_min_snr_db,
                    max_snr_db=color_max_snr_db,
                ),
                background_noise_augment,
                audiomentations.Gain(
                    p=augmentation_probabilities.get("Gain", 0.0),
                    min_gain_db=min_gain_db,
                    max_gain_db=max_gain_db,
                ),
                audiomentations.GainTransition(
                    p=augmentation_probabilities.get("GainTransition", 0.0),
                    min_gain_db=min_gain_transition_db,
                    max_gain_db=max_gain_transition_db,
                ),
                reverb_augment,
                audiomentations.Compose(
                    transforms=[
                        audiomentations.Normalize(
                            apply_to="only_too_loud_sounds", p=1.0
                        )
                    ]
                ),  # If the audio is clipped, normalize
            ],
            shuffle=False,
        )

    def add_jitter(self, input_audio: np.ndarray):
        """Pads the clip on the right by a random duration between the class's min_jitter_s and max_jitter_s paramters.

        Args:
            input_audio (numpy.ndarray): Array containing the audio clip's samples.

        Returns:
            numpy.ndarray: Array of audio samples with silence added to the end.
        """
        if self.min_jitter_samples < self.max_jitter_samples:
            jitter_samples = np.random.randint(
                self.min_jitter_samples, self.max_jitter_samples
            )
        else:
            jitter_samples = self.min_jitter_samples

        # Pad audio on the right by jitter samples
        return np.pad(input_audio, (0, jitter_samples))

    def create_fixed_size_clip(self, input_audio: np.ndarray):
        """Ensures the input audio clip has a fixced length. If the duration is too long, the start of the clip is removed. If it is too short, the start of the clip is padded with silence.

        Args:
            input_audio (numpy.ndarray): Array containing the audio clip's samples.

        Returns:
            numpy.ndarray: Array of audio samples with `augmented_duration_s` length.
        """
        if self.augmented_samples is None:
            return input_audio

        if self.augmented_samples < input_audio.shape[0]:
            # Truncate the too long audio by removing the start of the clip
            if self.truncate_randomly:
                random_start = np.random.randint(
                    0, input_audio.shape[0] - self.augmented_samples
                )
                input_audio = input_audio[
                    random_start : random_start + self.augmented_samples
                ]
            else:
                input_audio = input_audio[-self.augmented_samples :]
        else:
            # Pad with zeros at start of too short audio clip
            left_padding_samples = self.augmented_samples - input_audio.shape[0]

            input_audio = np.pad(input_audio, (left_padding_samples, 0))

        return input_audio

    def augment_clip(self, input_audio: np.ndarray):
        """Augments the input audio after adding jitter and creating a fixed size clip.

        Args:
            input_audio (numpy.ndarray): Array containing the audio clip's samples.

        Returns:
            numpy.ndarray: The augmented audio of fixed duration.
        """
        input_audio = self.add_jitter(input_audio)
        input_audio = self.create_fixed_size_clip(input_audio)

        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore"
            )  # Suppresses warning about background clip being too quiet... TODO: find better approach!
            output_audio = self.augment(input_audio, sample_rate=16000)

        return output_audio

    def augment_generator(self, audio_generator):
        """A Python generator that augments clips retrived from the input audio generator.

        Args:
            audio_generator (generator): A Python generator that yields audio clips.

        Yields:
            numpy.ndarray: The augmented audio clip's samples.
        """
        for audio in audio_generator:
            yield self.augment_clip(audio)
```

```clips.py
from typing import Optional, Union
import audio_metadata
import datasets
import math
import os
import random
import wave

import numpy as np

from pathlib import Path

from microwakeword.audio.audio_utils import remove_silence_webrtc


class Clips:
    """Class for loading audio clips from the specified directory. The clips can first be filtered by their duration using the `min_clip_duration_s` and `max_clip_duration_s` parameters. Clips are retrieved as numpy float arrays via the `get_random_clip` method or via the `audio_generator` or `random_audio_generator` generators. Before retrieval, the audio clip can trim non-voice activiity. Before retrieval, the audio clip can be repeated until it is longer than a specified minimum duration.

    Args:
        input_directory (str): Path to audio clip files.
        file_pattern (str): File glob pattern for selecting audio clip files.
        min_clip_duration_s (float | None, optional): The minimum clip duration (in seconds). Set to None to disable filtering by minimum clip duration. Defaults to None.
        max_clip_duration_s (float | None, optional): The maximum clip duration (in seconds). Set to None to disable filtering by maximum clip duration. Defaults to None.
        repeat_clip_min_duration_s (float | None, optional): If a clip is shorter than this duration, then it is repeated until it is longer than this duration. Set to None to disable repeating the clip. Defaults to None.
        remove_silence (bool, optional): Use webrtcvad to trim non-voice activity in the clip. Defaults to False.
        random_split_seed (int | None, optional): The random seed used to split the clips into different sets. Set to None to disable splitting the clips. Defaults to None.
        split_count (int | float, optional): The percentage/count of clips to be included in the testing and validation sets. Defaults to 0.1.
        trimmed_clip_duration_s: (float | None, optional): The duration of the clips to trim the end of long clips. Set to None to disable trimming. Defaults to None.
        trim_zerios: (bool, optional): If true, any leading and trailling zeros are removed. Defaults to false.
    """

    def __init__(
        self,
        input_directory: str,
        file_pattern: str,
        min_clip_duration_s: Optional[float] = None,
        max_clip_duration_s: Optional[float] = None,
        repeat_clip_min_duration_s: Optional[float] = None,
        remove_silence: bool = False,
        random_split_seed: Optional[int] = None,
        split_count: Union[int, float] = 0.1,
        trimmed_clip_duration_s: Optional[float] = None,
        trim_zeros: bool = False,
    ):
        self.trim_zeros = trim_zeros
        self.trimmed_clip_duration_s = trimmed_clip_duration_s

        if min_clip_duration_s is not None:
            self.min_clip_duration_s = min_clip_duration_s
        else:
            self.min_clip_duration_s = 0.0

        if max_clip_duration_s is not None:
            self.max_clip_duration_s = max_clip_duration_s
        else:
            self.max_clip_duration_s = math.inf

        if repeat_clip_min_duration_s is not None:
            self.repeat_clip_min_duration_s = repeat_clip_min_duration_s
        else:
            self.repeat_clip_min_duration_s = 0.0

        self.remove_silence = remove_silence

        self.remove_silence_function = remove_silence_webrtc

        paths_to_clips = [str(i) for i in Path(input_directory).glob(file_pattern)]

        if (self.min_clip_duration_s == 0) and (math.isinf(self.max_clip_duration_s)):
            # No durations specified, so do not filter by length
            filtered_paths = paths_to_clips
        else:
            # Filter audio clips by length
            if file_pattern.endswith("wav"):
                # If it is a wave file, assume all wave files have the same parameters and filter by file size.
                # Based on openWakeWord's estimate_clip_duration and filter_audio_paths in data.py, accessed March 2, 2024.
                with wave.open(paths_to_clips[0], "rb") as input_wav:
                    channels = input_wav.getnchannels()
                    sample_width = input_wav.getsampwidth()
                    sample_rate = input_wav.getframerate()
                    frames = input_wav.getnframes()

                sizes = []
                sizes.extend([os.path.getsize(i) for i in paths_to_clips])

                # Correct for the wav file header bytes. Assumes all files in the directory have same parameters.
                header_correction = (
                    os.path.getsize(paths_to_clips[0])
                    - frames * sample_width * channels
                )

                durations = []
                for size in sizes:
                    durations.append(
                        (size - header_correction)
                        / (sample_rate * sample_width * channels)
                    )

                filtered_paths = [
                    path_to_clip
                    for path_to_clip, duration in zip(paths_to_clips, durations)
                    if (self.min_clip_duration_s < duration)
                    and (duration < self.max_clip_duration_s)
                ]
            else:
                # If not a wave file, use the audio_metadata package to analyze audio file headers for the duration.
                # This is slower!
                filtered_paths = []

                if (self.min_clip_duration_s > 0) or (
                    not math.isinf(self.max_clip_duration_s)
                ):
                    for audio_file in paths_to_clips:
                        metadata = audio_metadata.load(audio_file)
                        duration = metadata["streaminfo"]["duration"]
                        if (self.min_clip_duration_s < duration) and (
                            duration < self.max_clip_duration_s
                        ):
                            filtered_paths.append(audio_file)

        # Load all filtered clips
        audio_dataset = datasets.Dataset.from_dict(
            {"audio": [str(i) for i in filtered_paths]}
        ).cast_column("audio", datasets.Audio())

        # Convert all clips to 16 kHz sampling rate when accessed
        audio_dataset = audio_dataset.cast_column(
            "audio", datasets.Audio(sampling_rate=16000)
        )

        if random_split_seed is not None:
            train_testvalid = audio_dataset.train_test_split(
                test_size=2 * split_count, seed=random_split_seed
            )
            test_valid = train_testvalid["test"].train_test_split(test_size=0.5)
            split_dataset = datasets.DatasetDict(
                {
                    "train": train_testvalid["train"],
                    "test": test_valid["test"],
                    "validation": test_valid["train"],
                }
            )
            self.split_clips = split_dataset

        self.clips = audio_dataset

    def audio_generator(self, split: Optional[str] = None, repeat: int = 1):
        """A Python generator that retrieves all loaded audio clips.

        Args:
            split (str | None, optional): Specifies which set the clips are retrieved from. If None, all clips are retrieved. Otherwise, it can be set to `train`, `test`, or `validation`. Defaults to None.
            repeat (int, optional): The number of times each audio clip will be yielded. Defaults to 1.

        Yields:
            numpy.ndarray: Array with the audio clip's samples.
        """
        if split is None:
            clip_list = self.clips
        else:
            clip_list = self.split_clips[split]
        for _ in range(repeat):
            for clip in clip_list:
                clip_audio = clip["audio"]["array"]

                if self.remove_silence:
                    clip_audio = self.remove_silence_function(clip_audio)

                if self.trim_zeros:
                    clip_audio = np.trim_zeros(clip_audio)

                if self.trimmed_clip_duration_s:
                    total_samples = int(self.trimmed_clip_duration_s * 16000)
                    clip_audio = clip_audio[:total_samples]

                clip_audio = self.repeat_clip(clip_audio)
                yield clip_audio

    def get_random_clip(self):
        """Retrieves a random audio clip.

        Returns:
            numpy.ndarray: Array with the audio clip's samples.
        """
        rand_audio_entry = random.choice(self.clips)
        clip_audio = rand_audio_entry["audio"]["array"]

        if self.remove_silence:
            clip_audio = self.remove_silence_function(clip_audio)

        if self.trim_zeros:
            clip_audio = np.trim_zeros(clip_audio)

        if self.trimmed_clip_duration_s:
            total_samples = int(self.trimmed_clip_duration_s * 16000)
            clip_audio = clip_audio[:total_samples]

        clip_audio = self.repeat_clip(clip_audio)
        return clip_audio

    def random_audio_generator(self, max_clips: int = math.inf):
        """A Python generator that retrieves random audio clips.

        Args:
            max_clips (int, optional): The total number of clips the generator will yield before the StopIteration. Defaults to math.inf.

        Yields:
            numpy.ndarray: Array with the random audio clip's samples.
        """
        while max_clips > 0:
            max_clips -= 1

            yield self.get_random_clip()

    def repeat_clip(self, audio_samples: np.array):
        """Repeats the audio clip until its duration exceeds the minimum specified in the class.

        Args:
            audio_samples numpy.ndarray: Original audio clip's samples.

        Returns:
            numpy.ndarray: Array with duration exceeding self.repeat_clip_min_duration_s.
        """
        original_clip = audio_samples
        desired_samples = int(self.repeat_clip_min_duration_s * 16000)
        while audio_samples.shape[0] < desired_samples:
            audio_samples = np.append(audio_samples, original_clip)
        return audio_samples
```

```spectograms.py
from typing import Optional
import numpy as np

from microwakeword.audio.audio_utils import generate_features_for_clip
from microwakeword.audio.augmentation import Augmentation
from microwakeword.audio.clips import Clips


class SpectrogramGeneration:
    """A class that handles generating spectrogram features for audio clips. Spectrograms can optionally be split into nonoverlapping segments for faster file loading or they can optionally be strided by dropping the last feature windows to simulate a streaming model's sequential inputs.

    Args:
        clips (Clips): Object that retrieves audio clips.
        augmenter (Augmentation | None, optional): Object that augments audio clips. If None, no augmentations are applied. Defaults to None.
        step_ms (int, optional): The window step size in ms for the spectrogram features. Defaults to 20.
        split_spectrogram_duration_s (float | None, optional): Splits generated spectrograms to yield nonoverlapping spectrograms with this duration. If None, the entire spectrogram is yielded. Defaults to None.
        slide_frames (int | None, optional): Strides the generated spectrograms to yield `slide_frames` overlapping spectrogram by removing features at the end of the spectrogram. If None, the entire spectrogram is yielded. Defaults to None.
    """

    def __init__(
        self,
        clips: Clips,
        augmenter: Optional[Augmentation] = None,
        step_ms: int = 20,
        split_spectrogram_duration_s: Optional[float] = None,
        slide_frames: Optional[int] = None,
    ):

        self.clips = clips
        self.augmenter = augmenter
        self.step_ms = step_ms
        self.split_spectrogram_duration_s = split_spectrogram_duration_s
        self.slide_frames = slide_frames

    def get_random_spectrogram(self):
        """Retrieves a random audio clip's spectrogram that is optionally augmented.

        Returns:
            numpy.ndarry: 2D spectrogram array for the random (augmented) audio clip.
        """
        clip = self.clips.get_random_clip()
        if self.augmenter is not None:
            clip = self.augmenter.augment_clip(clip)

        return generate_features_for_clip(clip, self.step_ms)

    def spectrogram_generator(self, random=False, max_clips=None, **kwargs):
        """A Python generator that retrieves (augmented) spectrograms.

        Args:
            random (bool, optional): Specifies if the source audio clips should be chosen randomly. Defaults to False.
            kwargs: Parameters to pass to the clips audio generator.

        Yields:
            numpy.ndarry: 2D spectrogram array for the random (augmented) audio clip.
        """
        if random:
            if max_clips is not None:
                clip_generator = self.clips.random_audio_generator(max_clips=max_clips)
            else:
                clip_generator = self.clips.random_audio_generator()
        else:
            clip_generator = self.clips.audio_generator(**kwargs)

        if self.augmenter is not None:
            augmented_generator = self.augmenter.augment_generator(clip_generator)
        else:
            augmented_generator = clip_generator

        for augmented_clip in augmented_generator:
            spectrogram = generate_features_for_clip(augmented_clip, self.step_ms)

            if self.split_spectrogram_duration_s is not None:
                # Splits the resulting spectrogram into non-overlapping spectrograms. The features from the first 20 feature windows are dropped.
                desired_spectrogram_length = int(
                    self.split_spectrogram_duration_s / (self.step_ms / 1000)
                )

                if spectrogram.shape[0] > desired_spectrogram_length + 20:
                    slided_spectrograms = np.lib.stride_tricks.sliding_window_view(
                        spectrogram,
                        window_shape=(desired_spectrogram_length, spectrogram.shape[1]),
                    )[20::desired_spectrogram_length, ...]

                    for i in range(slided_spectrograms.shape[0]):
                        yield np.squeeze(slided_spectrograms[i])
                else:
                    yield spectrogram
            elif self.slide_frames is not None:
                # Generates self.slide_frames spectrograms by shifting over the already generated spectrogram
                spectrogram_length = spectrogram.shape[0] - self.slide_frames + 1

                slided_spectrograms = np.lib.stride_tricks.sliding_window_view(
                    spectrogram, window_shape=(spectrogram_length, spectrogram.shape[1])
                )
                for i in range(self.slide_frames):
                    yield np.squeeze(slided_spectrograms[i])
            else:
                yield spectrogram
```

```data.py
import os
import random

import numpy as np

from absl import logging
from pathlib import Path
from mmap_ninja.ragged import RaggedMmap

from microwakeword.audio.clips import Clips
from microwakeword.audio.augmentation import Augmentation
from microwakeword.audio.spectrograms import SpectrogramGeneration


def spec_augment(
    spectrogram: np.ndarray,
    time_mask_max_size: int = 0,
    time_mask_count: int = 0,
    freq_mask_max_size: int = 0,
    freq_mask_count: int = 0,
):
    """Applies SpecAugment to the input spectrogram.
    Based on SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition by D. Park, W. Chan, Y. Zhang, C. Chiu, B. Zoph, E Cubuk, Q Le
    https://arxiv.org/pdf/1904.08779.pdf
    Implementation based on https://github.com/pyyush/SpecAugment/tree/master

    Args:
        spectrogram (numpy.ndarray): The input spectrogram.
        time_mask_max_size (int): The maximum size of time feature masks. Defaults to 0.
        time_mask_count (int): The total number of separate time masks. Defaults to 0.
        freq_mask_max_size (int): The maximum size of frequency feature masks. Defaults to 0.
        time_mask_count (int): The total number of separate feature masks. Defaults to 0.

    Returns:
        numpy.ndarray: The masked spectrogram.
    """

    time_frames = spectrogram.shape[0]
    freq_bins = spectrogram.shape[1]

    # Spectrograms yielded from a generator are read only
    augmented_spectrogram = np.copy(spectrogram)

    for i in range(time_mask_count):
        t = int(np.random.uniform(0, time_mask_max_size))
        t0 = random.randint(0, time_frames - t)
        augmented_spectrogram[t0 : t0 + t, :] = 0

    for i in range(freq_mask_count):
        f = int(np.random.uniform(0, freq_mask_max_size))
        f0 = random.randint(0, freq_bins - f)
        augmented_spectrogram[:, f0 : f0 + f] = 0

    return augmented_spectrogram


def fixed_length_spectrogram(
    spectrogram: np.ndarray,
    features_length: int,
    truncation_strategy: str = "random",
    right_cutoff: int = 0,
):
    """Returns a spectrogram with specified length. Pads with zeros at the start if too short. Removes feature windows following ``truncation_strategy`` if too long.

    Args:
        spectrogram (numpy.ndarray): The spectrogram to truncate or pad.
        features_length (int): The desired spectrogram length.
        truncation_strategy (str): How to truncate if ``spectrogram`` is longer than ``features_length`` One of:
            random: choose a random portion of the entire spectrogram - useful for long negative samples
            truncate_start: remove the start of the spectrogram
            truncate_end: remove the end of the spectrogram
            none: returns the entire spectrogram regardless of features_length


    Returns:
        numpy.ndarry: The fixed length spectrogram due to padding or truncation.
    """

    data_length = spectrogram.shape[0]
    features_offset = 0
    if data_length > features_length:
        if truncation_strategy == "random":
            features_offset = np.random.randint(0, data_length - features_length)
        elif truncation_strategy == "none":
            # return the entire spectrogram
            features_length = data_length
        elif truncation_strategy == "truncate_start":
            features_offset = data_length - features_length
        elif truncation_strategy == "truncate_end":
            features_offset = 0
        elif truncation_strategy == "fixed_right_cutoff":
            features_offset = data_length - features_length - right_cutoff
    else:
        pad_slices = features_length - data_length

        spectrogram = np.pad(
            spectrogram, ((pad_slices, 0), (0, 0)), constant_values=(0, 0)
        )
        features_offset = 0

    return spectrogram[features_offset : (features_offset + features_length)]


class MmapFeatureGenerator(object):
    """A class that handles loading spectrograms from Ragged MMaps for training or testing.

    Args:
        path (str): Input directory to the Ragged MMaps. The Ragged MMap folders should be included in the following file structure:
            training/ (spectrograms to use for training the model)
            validation/ (spectrograms used to validate the model while training)
            testing/ (spectrograms used to test the model after training)
            validation_ambient/ (spectrograms of long duration background audio clips that are split and validated while training)
            testing_ambient/ (spectrograms of long duration background audio clips to test the model after training)
        label (bool): The class each spectrogram represents; i.e., wakeword or not.
        sampling_weight (float): The sampling weight for how frequently a spectrogram from this dataset is chosen.
        penalty_weight (float): The penalizing weight for incorrect predictions for each spectrogram.
        truncation_strategy (str): How to truncate if ``spectrogram`` is too long.
        stride (int): The stride in the model's first layer.
        step (float): The window step duration (in seconds).
        fixed_right_cutoffs (list[int]): List of spectogram slices to cutoff on the right if the truncation strategy is "fixed_right_cutoff". In training mode, its randomly chosen from the list. Otherwise, it yields spectrograms with all cutoffs in the list.
    """

    def __init__(
        self,
        path: str,
        label: int,
        sampling_weight: float,
        penalty_weight: float,
        truncation_strategy: str,
        stride: int,
        step: float,
        fixed_right_cutoffs: list[int] = [0],
    ):
        self.label = float(label)
        self.sampling_weight = sampling_weight
        self.penalty_weight = penalty_weight
        self.truncation_strategy = truncation_strategy
        self.fixed_right_cutoffs = fixed_right_cutoffs

        self.stride = stride
        self.step = step

        self.stats = {}
        self.feature_sets = {}

        self.feature_sets["testing"] = []
        self.feature_sets["training"] = []
        self.feature_sets["validation"] = []
        self.feature_sets["validation_ambient"] = []
        self.feature_sets["testing_ambient"] = []

        self.loaded_features = []

        dirs = [
            "testing",
            "training",
            "validation",
            "testing_ambient",
            "validation_ambient",
        ]

        for set_index in dirs:
            duration = 0.0
            count = 0

            search_path_directory = os.path.join(path, set_index)
            search_path = [
                str(i)
                for i in Path(os.path.abspath(search_path_directory)).glob("**/*_mmap/")
            ]

            for mmap_path in search_path:
                imported_features = RaggedMmap(mmap_path)

                self.loaded_features.append(imported_features)
                feature_index = len(self.loaded_features) - 1

                for i in range(0, len(imported_features)):
                    self.feature_sets[set_index].append(
                        {
                            "loaded_feature_index": feature_index,
                            "subindex": i,
                        }
                    )

                    duration += step * imported_features[i].shape[0]
                    count += 1

            random.shuffle(self.feature_sets[set_index])

            self.stats[set_index] = {
                "spectrogram_count": count,
                "total_duration": duration,
            }

    def get_mode_duration(self, mode: str):
        """Retrieves the total duration of the spectrograms in the mode set.

        Args:
            mode (str): Specifies the set. One of "training", "validation", "testing", "validation_ambient", "testing_ambient".

        Returns:
            float: The duration in hours.
        """
        return self.stats[mode]["total_duration"]

    def get_mode_size(self, mode):
        """Retrieves the total count of the spectrograms in the mode set.

        Args:
            mode (str): Specifies the set. One of "training", "validation", "testing", "validation_ambient", "testing_ambient".

        Returns:
            int: The spectrogram count.
        """
        return self.stats[mode]["spectrogram_count"]

    def get_random_spectrogram(
        self, mode: str, features_length: int, truncation_strategy: str
    ):
        """Retrieves a random spectrogram from the specified mode with specified length after truncation.

        Args:
            mode (str): Specifies the set. One of "training", "validation", "testing", "validation_ambient", "testing_ambient".
            features_length (int): The length of the spectrogram in feature windows.
            truncation_strategy (str): How to truncate if ``spectrogram`` is too long.

        Returns:
            numpy.ndarray: A random spectrogram of specified length after truncation.
        """
        right_cutoff = 0
        if truncation_strategy == "default":
            truncation_strategy = self.truncation_strategy

        if truncation_strategy == "fixed_right_cutoff":
            right_cutoff = random.choice(self.fixed_right_cutoffs)

        feature = random.choice(self.feature_sets[mode])
        spectrogram = self.loaded_features[feature["loaded_feature_index"]][
            feature["subindex"]
        ]

        spectrogram = fixed_length_spectrogram(
            spectrogram,
            features_length,
            truncation_strategy,
            right_cutoff,
        )

        # Spectrograms with type np.uint16 haven't been scaled
        if np.issubdtype(spectrogram.dtype, np.uint16):
            spectrogram = spectrogram.astype(np.float32) * 0.0390625

        return spectrogram

    def get_feature_generator(
        self,
        mode,
        features_length,
        truncation_strategy="default",
    ):
        """A Python generator that yields spectrograms from the specified mode of specified length after truncation.

        Args:
            mode (str): Specifies the set. One of "training", "validation", "testing", "validation_ambient", "testing_ambient".
            features_length (int): The length of the spectrogram in feature windows.
            truncation_strategy (str): How to truncate if ``spectrogram`` is too long.

        Yields:
            numpy.ndarray: A random spectrogram of specified length after truncation.
        """
        if truncation_strategy == "default":
            truncation_strategy = self.truncation_strategy

        for feature in self.feature_sets[mode]:
            spectrogram = self.loaded_features[feature["loaded_feature_index"]][
                feature["subindex"]
            ]

            # Spectrograms with type np.uint16 haven't been scaled
            if np.issubdtype(spectrogram.dtype, np.uint16):
                spectrogram = spectrogram.astype(np.float32) * 0.0390625

            if truncation_strategy == "split":
                for feature_start_index in range(
                    0,
                    spectrogram.shape[0] - features_length,
                    int(1000 * self.step * self.stride),
                ):  # 10*2 features corresponds to 200 ms
                    split_spectrogram = spectrogram[
                        feature_start_index : feature_start_index + features_length
                    ]

                    yield split_spectrogram
            else:
                for cutoff in self.fixed_right_cutoffs:
                    fixed_spectrogram = fixed_length_spectrogram(
                        spectrogram,
                        features_length,
                        truncation_strategy,
                        cutoff,
                    )

                    yield fixed_spectrogram


class ClipsHandlerWrapperGenerator(object):
    """A class that handles loading spectrograms from audio files on the disk to use while training. This generates spectrograms with random augmentations applied during the training process.

    Args:
        spectrogram_generation (SpectrogramGeneration): Object that handles generating spectrograms from audio files.
        label (bool): The class each spectrogram represents; i.e., wakeword or not.
        sampling_weight (float): The sampling weight for how frequently a spectrogram from this dataset is chosen.
        penalty_weight (float): The penalizing weight for incorrect predictions for each spectrogram.
        truncation_strategy (str): How to truncate if ``spectrogram`` is too long.
    """

    def __init__(
        self,
        spectrogram_generation: SpectrogramGeneration,
        label: int,
        sampling_weight: float,
        penalty_weight: float,
        truncation_strategy: str,
    ):
        self.spectrogram_generation = spectrogram_generation
        self.label = label
        self.sampling_weight = sampling_weight
        self.penalty_weight = penalty_weight
        self.truncation_strategy = truncation_strategy

        self.augmented_generator = self.spectrogram_generation.spectrogram_generator(
            random=True
        )

    def get_mode_duration(self, mode):
        """Function to maintain compatability with the MmapFeatureGenerator class."""
        return 0.0

    def get_mode_size(self, mode):
        """Function to maintain compatability with the MmapFeatureGenerator class. This class is intended only for retrieving spectrograms for training."""
        if mode == "training":
            return len(self.spectrogram_generation.clips.clips)
        else:
            return 0

    def get_random_spectrogram(self, mode, features_length, truncation_strategy):
        """Retrieves a random spectrogram from the specified mode with specified length after truncation.

        Args:
            mode (str): Specifies the set, but is ignored for this class. It is assumed the spectrograms will be for training.
            features_length (int): The length of the spectrogram in feature windows.
            truncation_strategy (str): How to truncate if ``spectrogram`` is too long.

        Returns:
            numpy.ndarray: A random spectrogram of specified length after truncation.
        """

        if truncation_strategy == "default":
            truncation_strategy = self.truncation_strategy

        spectrogram = next(self.augmented_generator)

        spectrogram = fixed_length_spectrogram(
            spectrogram,
            features_length,
            truncation_strategy,
            right_cutoff=0,
        )

        # Spectrograms with type np.uint16 haven't been scaled
        if np.issubdtype(spectrogram.dtype, np.uint16):
            spectrogram = spectrogram.astype(np.float32) * 0.0390625

        return spectrogram

    def get_feature_generator(
        self,
        mode,
        features_length,
        truncation_strategy="default",
    ):
        """Function to maintain compatability with the MmapFeatureGenerator class."""
        for x in []:
            yield x


class FeatureHandler(object):
    """Class that handles loading spectrogram features and providing them to the training and testing functions.

    Args:
      config: dictionary containing microWakeWord training configuration
    """

    def __init__(
        self,
        config: dict,
    ):
        self.feature_providers = []

        logging.info("Loading and analyzing data sets.")

        for feature_set in config["features"]:
            if feature_set["type"] == "mmap":
                self.feature_providers.append(
                    MmapFeatureGenerator(
                        feature_set["features_dir"],
                        feature_set["label"],
                        feature_set["sampling_weight"],
                        feature_set["penalty_weight"],
                        feature_set["truncation_strategy"],
                        stride=config["stride"],
                        step=config["window_step_ms"] / 1000.0,
                        fixed_right_cutoffs=feature_set.get("fixed_right_cutoffs", [0]),
                    )
                )
            elif feature_set["type"] == "clips":
                clips_handler = Clips(**feature_set["clips_settings"])
                augmentation_applier = Augmentation(
                    **feature_set["augmentation_settings"]
                )
                spectrogram_generator = SpectrogramGeneration(
                    clips_handler,
                    augmentation_applier,
                    **feature_set["spectrogram_generation_settings"],
                )
                self.feature_providers.append(
                    ClipsHandlerWrapperGenerator(
                        spectrogram_generator,
                        feature_set["label"],
                        feature_set["sampling_weight"],
                        feature_set["penalty_weight"],
                        feature_set["truncation_strategy"],
                    )
                )
            set_modes = [
                "training",
                "validation",
                "testing",
                "validation_ambient",
                "testing_ambient",
            ]
            total_spectrograms = 0
            for set in set_modes:
                total_spectrograms += self.feature_providers[-1].get_mode_size(set)

            if total_spectrograms == 0:
                logging.warning("No spectrograms found in a configured feature set:")
                logging.warning(feature_set)

    def get_mode_duration(self, mode: str):
        """Returns the durations of all spectrogram features in the given mode.

        Args:
            mode (str): which training set to compute duration over. One of `training`, `testing`, `testing_ambient`, `validation`, or `validation_ambient`

        Returns:
            duration, in seconds, of all spectrograms in this mode
        """

        sample_duration = 0
        for provider in self.feature_providers:
            sample_duration += provider.get_mode_duration(mode)
        return sample_duration

    def get_mode_size(self, mode: str):
        """Returns the count of all spectrogram features in the given mode.

        Args:
            mode (str): which training set to count the spectrograms. One of `training`, `testing`, `testing_ambient`, `validation`, or `validation_ambient`

        Returns:
            count of spectrograms in given mode
        """
        sample_count = 0
        for provider in self.feature_providers:
            sample_count += provider.get_mode_size(mode)
        return sample_count

    def get_data(
        self,
        mode: str,
        batch_size: int,
        features_length: int,
        truncation_strategy: str = "default",
        augmentation_policy: dict = {
            "freq_mix_prob": 0.0,
            "time_mask_max_size": 0,
            "time_mask_count": 0,
            "freq_mask_max_size": 0,
            "freq_mask_count": 0,
        },
    ):
        """Gets spectrograms from the appropriate mode. Ensures spectrograms are the approriate length and optionally applies augmentation.

        Args:
            mode (str): which training set to count the spectrograms. One of `training`, `testing`, `testing_ambient`, `validation`, or `validation_ambient`
            batch_size (int): number of spectrograms in the sample for training mode
            features_length (int): the length of the spectrograms
            truncation_strategy (str): how to truncate spectrograms longer than `features_length`
            augmentation_policy (dict): dictionary that specifies augmentation settings. It has the following keys:
                freq_mix_prob: probability that FreqMix is applied
                time_mask_max_size: maximum size of time masks for SpecAugment
                time_mask_count: the total number of separate time masks applied for SpecAugment
                freq_mask_max_size: maximum size of frequency feature masks for SpecAugment
                freq_mask_count: the total number of separate feature masks applied for SpecAugment

        Returns:
            data: spectrograms in a NumPy array (or as a list if in mode is `*_ambient`)
            labels: ground truth for the spectrograms; i.e., whether a positive sample or negative sample
            weights: penalizing weight for incorrect predictions for each spectrogram
        """

        if mode == "training":
            sample_count = batch_size
        elif (mode == "validation") or (mode == "testing"):
            sample_count = self.get_mode_size(mode)

        data = []
        labels = []
        weights = []

        if mode == "training":
            random_feature_providers = random.choices(
                [
                    provider
                    for provider in self.feature_providers
                    if provider.get_mode_size("training")
                ],
                [
                    provider.sampling_weight
                    for provider in self.feature_providers
                    if provider.get_mode_size("training")
                ],
                k=sample_count,
            )

            for provider in random_feature_providers:
                spectrogram = provider.get_random_spectrogram(
                    "training", features_length, truncation_strategy
                )
                spectrogram = spec_augment(
                    spectrogram,
                    augmentation_policy["time_mask_max_size"],
                    augmentation_policy["time_mask_count"],
                    augmentation_policy["freq_mask_max_size"],
                    augmentation_policy["freq_mask_count"],
                )

                data.append(spectrogram)
                labels.append(float(provider.label))
                weights.append(float(provider.penalty_weight))
        else:
            for provider in self.feature_providers:
                generator = provider.get_feature_generator(
                    mode, features_length, truncation_strategy
                )

                for spectrogram in generator:
                    data.append(spectrogram)
                    labels.append(provider.label)
                    weights.append(provider.penalty_weight)

        if truncation_strategy != "none":
            # Spectrograms are all the same length, convert to numpy array
            data = np.array(data)
            labels = np.array(labels)
            weights = np.array(weights)

        if truncation_strategy == "none":
            # Spectrograms may be of different length
            return data, np.array(labels), np.array(weights)

        indices = np.arange(labels.shape[0])

        if mode in ("testing", "validation"):
            # Randomize the order of the data, weights, and labels
            np.random.shuffle(indices)
        

        return data[indices], labels[indices], weights[indices]
```

```inference.py
from typing import Optional
import numpy as np
import tensorflow as tf
from microwakeword.audio.audio_utils import generate_features_for_clip


class Model:
    """
    Class for loading and running tflite microwakeword models

    Args:tflm_output_quant -output_zero_point) and
        # (tflm_output_quant + (-output_zero_point))
        # can produce different results (int8 calculation)
        # return output_scale * (data.astype(np.float32) - output_zero_point)
        return 1 / output_scale * (data.astype(np.float32) - output_zero_point)

        tflite_model_path (str): Path to tflite model file.
        stride (int | None, optional): Time dimension's stride. If None, then the stride is the input tensor's time dimension. Defaults to None.
    """

    def __init__(self, tflite_model_path: str, stride: Optional[int] = None):
        # Load tflite model
        interpreter = tf.lite.Interpreter(
            model_path=tflite_model_path,
        )
        interpreter.allocate_tensors()

        self.input_details = interpreter.get_input_details()
        self.output_details = interpreter.get_output_details()

        self.is_quantized_model = self.input_details[0]["dtype"] == np.int8
        self.input_feature_slices = self.input_details[0]["shape"][1]

        if stride is None:
            self.stride = self.input_feature_slices
        else:
            self.stride = stride

        for s in range(len(self.input_details)):
            if self.is_quantized_model:
                interpreter.set_tensor(
                    self.input_details[s]["index"],
                    np.zeros(self.input_details[s]["shape"], dtype=np.int8),
                )
            else:
                interpreter.set_tensor(
                    self.input_details[s]["index"],
                    np.zeros(self.input_details[s]["shape"], dtype=np.float32),
                )

        self.model = interpreter

    def predict_clip(self, data: np.ndarray, step_ms: int = 20):
        """Run the model on a single clip of audio data

        Args:
            data (numpy.ndarray): input data for the model (16 khz, 16-bit PCM audio data)
            step_ms (int): The window step sized used for generating the spectrogram in ms. Defaults to 20.

        Returns:
            list: model predictions for the input audio data
        """

        # Get the spectrogram
        spectrogram = generate_features_for_clip(data, step_ms=step_ms)

        return self.predict_spectrogram(spectrogram)

    def predict_spectrogram(self, spectrogram: np.ndarray):
        """Run the model on a single spectrogram

        Args:
            spectrogram (numpy.ndarray): Input spectrogram.

        Returns:
            list: model predictions for the input audio data
        """

        # Spectrograms with type np.uint16 haven't been scaled
        if np.issubdtype(spectrogram.dtype, np.uint16):
            spectrogram = spectrogram.astype(np.float32) * 0.0390625
        elif np.issubdtype(spectrogram.dtype, np.float64):
            spectrogram = spectrogram.astype(np.float32)

        # Slice the input data into the required number of chunks
        chunks = []
        for last_index in range(
            self.input_feature_slices, len(spectrogram) + 1, self.stride
        ):
            chunk = spectrogram[last_index - self.input_feature_slices : last_index]
            if len(chunk) == self.input_feature_slices:
                chunks.append(chunk)

        # Get the prediction for each chunk
        predictions = []
        for chunk in chunks:
            if self.is_quantized_model and spectrogram.dtype != np.int8:
                chunk = self.quantize_input_data(chunk, self.input_details[0])

            self.model.set_tensor(
                self.input_details[0]["index"],
                np.reshape(chunk, self.input_details[0]["shape"]),
            )
            self.model.invoke()

            for output_detail in self.output_details:
                output_data = self.model.get_tensor(output_detail["index"])[0]
                if self.is_quantized_model:
                    output_data = self.dequantize_output_data(
                        output_data, output_detail
                    )
                predictions.append(output_data)

        return predictions

    def quantize_input_data(self, data: np.ndarray, input_details: dict) -> np.ndarray:
        """quantize the input data using scale and zero point

        Args:
            data (numpy.array in float): input data for the interpreter
            input_details (dict): output of get_input_details from the tflm interpreter.

        Returns:
          numpy.ndarray: quantized data as int8 dtype
        """
        # Get input quantization parameters
        data_type = input_details["dtype"]

        input_quantization_parameters = input_details["quantization_parameters"]
        input_scale, input_zero_point = (
            input_quantization_parameters["scales"][0],
            input_quantization_parameters["zero_points"][0],
        )
        # quantize the input data
        data = data / input_scale + input_zero_point
        return data.astype(data_type)

    def dequantize_output_data(
        self, data: np.ndarray, output_details: dict
    ) -> np.ndarray:
        """Dequantize the model output

        Args:
            data (numpy.ndarray): integer data to be dequantized
            output_details (dict): TFLM interpreter model output details

        Returns:
            numpy.ndarray: dequantized data as float32 dtype
        """
        output_quantization_parameters = output_details["quantization_parameters"]
        output_scale = 255.0  # assume (u)int8 quantization
        output_zero_point = output_quantization_parameters["zero_points"][0]
        # Caveat: tflm_output_quant need to be converted to float to avoid integer
        # overflow during dequantization
        # e.g., (tflm_output_quant -output_zero_point) and
        # (tflm_output_quant + (-output_zero_point))
        # can produce different results (int8 calculation)
        # return output_scale * (data.astype(np.float32) - output_zero_point)
        return 1 / output_scale * (data.astype(np.float32) - output_zero_point)
```

```mixednet.py
from microwakeword.layers import stream
from microwakeword.layers import strided_drop

import ast
import tensorflow as tf


def parse(text):
    """Parse model parameters.

    Args:
      text: string with layer parameters: '128,128' or "'relu','relu'".

    Returns:
      list of parsed parameters
    """
    if not text:
        return []
    res = ast.literal_eval(text)
    if isinstance(res, tuple):
        return res
    else:
        return [res]


def model_parameters(parser_nn):
    """MixedNet model parameters."""

    parser_nn.add_argument(
        "--pointwise_filters",
        type=str,
        default="48, 48, 48, 48",
        help="Number of filters in every MixConv block's pointwise convolution",
    )
    parser_nn.add_argument(
        "--residual_connection",
        type=str,
        default="0,0,0,0,0",
        help="Use a residual connection in each MixConv block",
    )
    parser_nn.add_argument(
        "--repeat_in_block",
        type=str,
        default="1,1,1,1",
        help="Number of repeating conv blocks inside of residual block",
    )
    parser_nn.add_argument(
        "--mixconv_kernel_sizes",
        type=str,
        default="[5], [9], [13], [21]",
        help="Kernel size lists for DepthwiseConv1D in time dim for every MixConv block",
    )
    parser_nn.add_argument(
        "--max_pool",
        type=int,
        default=0,
        help="apply max pool instead of average pool before final convolution and sigmoid activation",
    )
    parser_nn.add_argument(
        "--first_conv_filters",
        type=int,
        default=32,
        help="Number of filters on initial convolution layer. Set to 0 to disable.",
    )
    parser_nn.add_argument(
        "--first_conv_kernel_size",
        type=int,
        default="3",
        help="Temporal kernel size for the initial convolution layer.",
    )
    parser_nn.add_argument(
        "--spatial_attention",
        type=int,
        default=0,
        help="Add a spatial attention layer before the final pooling layer",
    )
    parser_nn.add_argument(
        "--pooled",
        type=int,
        default=0,
        help="Pool the temporal dimension before the final fully connected layer. Uses average pooling or max pooling depending on the max_pool argument",
    )
    parser_nn.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Striding in the time dimension of the initial convolution layer",
    )


def spectrogram_slices_dropped(flags):
    """Computes the number of spectrogram slices dropped due to valid padding.

    Args:
        flags: data/model parameters

    Returns:
        int: number of spectrogram slices dropped
    """
    spectrogram_slices_dropped = 0

    if flags.first_conv_filters > 0:
        spectrogram_slices_dropped += flags.first_conv_kernel_size - 1

    for repeat, ksize in zip(
        parse(flags.repeat_in_block),
        parse(flags.mixconv_kernel_sizes),
    ):
        spectrogram_slices_dropped += (repeat * (max(ksize) - 1)) * flags.stride

    # spectrogram_slices_dropped *= flags.stride
    return spectrogram_slices_dropped


def _split_channels(total_filters, num_groups):
    """Helper for MixConv"""
    split = [total_filters // num_groups for _ in range(num_groups)]
    split[0] += total_filters - sum(split)
    return split


def _get_shape_value(maybe_v2_shape):
    """Helper for MixConv"""
    if maybe_v2_shape is None:
        return None
    elif isinstance(maybe_v2_shape, int):
        return maybe_v2_shape
    else:
        return maybe_v2_shape.value


class ChannelSplit(tf.keras.layers.Layer):
    def __init__(self, splits, axis=-1, **kwargs):
        super().__init__(**kwargs)
        self.splits = splits
        self.axis = axis

    def call(self, inputs):
        return tf.split(inputs, self.splits, axis=self.axis)

    def compute_output_shape(self, input_shape):
        output_shapes = []
        for split in self.splits:
            new_shape = list(input_shape)
            new_shape[self.axis] = split
            output_shapes.append(tuple(new_shape))
        return output_shapes



class MixConv:
    """MixConv with mixed depthwise convolutional kernels.

    MDConv is an improved depthwise convolution that mixes multiple kernels (e.g.
    3x1, 5x1, etc). Right now, we use an naive implementation that split channels
    into multiple groups and perform different kernels for each group.

    See Mixnet paper for more details.
    """

    def __init__(self, kernel_size, **kwargs):
        """Initialize the layer.

        Most of args are the same as tf.keras.layers.DepthwiseConv2D.

        Args:
          kernel_size: An integer or a list. If it is a single integer, then it is
            same as the original tf.keras.layers.DepthwiseConv2D. If it is a list,
            then we split the channels and perform different kernel for each group.
          strides: An integer or tuple/list of 2 integers, specifying the strides of
            the convolution along the height and width.
          **kwargs: other parameters passed to the original depthwise_conv layer.
        """
        self._channel_axis = -1

        self.ring_buffer_length = max(kernel_size) - 1

        self.kernel_sizes = kernel_size

    def __call__(self, inputs):
        # We manually handle the streaming ring buffer for each layer
        #   - There is some latency overhead on the esp devices for loading each ring buffer's data
        #   - This avoids variable's holding redundant information
        #   - Reduces the necessary size of the tensor arena
        net = stream.Stream(
            cell=tf.keras.layers.Identity(),
            ring_buffer_size_in_time_dim=self.ring_buffer_length,
            use_one_step=False,
        )(inputs)

        if len(self.kernel_sizes) == 1:
            return tf.keras.layers.DepthwiseConv2D(
                (self.kernel_sizes[0], 1), strides=1, padding="valid"
            )(net)

        filters = _get_shape_value(net.shape[self._channel_axis])
        splits = _split_channels(filters, len(self.kernel_sizes))
        x_splits = ChannelSplit(splits, axis=self._channel_axis)(net)

        x_outputs = []
        for x, ks in zip(x_splits, self.kernel_sizes):
            fit = strided_drop.StridedKeep(ks)(x)
            x_outputs.append(
                tf.keras.layers.DepthwiseConv2D((ks, 1), strides=1, padding="valid")(
                    fit
                )
            )

        for i, output in enumerate(x_outputs):
            features_drop = output.shape[1] - x_outputs[-1].shape[1]
            x_outputs[i] = strided_drop.StridedDrop(features_drop)(output)

        x = tf.keras.layers.concatenate(x_outputs, axis=self._channel_axis)
        return x


class SpatialAttention:
    """Spatial Attention Layer based on CBAM: Convolutional Block Attention Module
    https://arxiv.org/pdf/1807.06521v2

    Args:
        object (_type_): _description_
    """

    def __init__(self, kernel_size, ring_buffer_size):
        self.kernel_size = kernel_size
        self.ring_buffer_size = ring_buffer_size

    def __call__(self, inputs):
        tranposed = tf.keras.ops.transpose(inputs, axes=[0, 1, 3, 2])
        channel_avg = tf.keras.layers.AveragePooling2D(
            pool_size=(1, tranposed.shape[2]), strides=(1, tranposed.shape[2])
        )(tranposed)
        channel_max = tf.keras.layers.MaxPooling2D(
            pool_size=(1, tranposed.shape[2]), strides=(1, tranposed.shape[2])
        )(tranposed)
        pooled = tf.keras.layers.Concatenate(axis=-1)([channel_avg, channel_max])

        attention = stream.Stream(
            cell=tf.keras.layers.Conv2D(
                1,
                (self.kernel_size, 1),
                strides=(1, 1),
                padding="valid",
                use_bias=False,
                activation="sigmoid",
            ),
            use_one_step=False,
        )(pooled)

        net = stream.Stream(
            cell=tf.keras.layers.Identity(),
            ring_buffer_size_in_time_dim=self.ring_buffer_size,
            use_one_step=False,
        )(inputs)
        net = net[:, -attention.shape[1] :, :, :]

        return net * attention


def model(flags, shape, batch_size, num_classes=2):
    """MixedNet model.

    It is based on the paper
    MixConv: Mixed Depthwise Convolutional Kernels
    https://arxiv.org/abs/1907.09595
    Args:
      flags: data/model parameters
      shape: shape of the input vector
      config: dictionary containing microWakeWord training configuration

    Returns:
      Keras model for training
    """

    pointwise_filters = parse(flags.pointwise_filters)
    repeat_in_block = parse(flags.repeat_in_block)
    mixconv_kernel_sizes = parse(flags.mixconv_kernel_sizes)
    residual_connections = parse(flags.residual_connection)

    for list in (
        pointwise_filters,
        repeat_in_block,
        mixconv_kernel_sizes,
        residual_connections,
    ):
        if len(pointwise_filters) != len(list):
            raise ValueError("all input lists have to be the same length")

    input_audio = tf.keras.layers.Input(
        shape=shape,
        batch_size=batch_size,
    )
    net = input_audio

    # make it [batch, time, 1, feature]
    net = tf.keras.ops.expand_dims(net, axis=2)

    # Streaming Conv2D with 'valid' padding
    if flags.first_conv_filters > 0:
        net = stream.Stream(
            cell=tf.keras.layers.Conv2D(
                flags.first_conv_filters,
                (flags.first_conv_kernel_size, 1),
                strides=(flags.stride, 1),
                padding="valid",
                use_bias=False,
            ),
            use_one_step=False,
            pad_time_dim=None,
            pad_freq_dim="valid",
        )(net)

        net = tf.keras.layers.Activation("relu")(net)

    # encoder
    for filters, repeat, ksize, res in zip(
        pointwise_filters,
        repeat_in_block,
        mixconv_kernel_sizes,
        residual_connections,
    ):
        if res:
            residual = tf.keras.layers.Conv2D(
                filters=filters, kernel_size=1, use_bias=False, padding="same"
            )(net)
            residual = tf.keras.layers.BatchNormalization()(residual)

        for _ in range(repeat):
            if max(ksize) > 1:
                net = MixConv(kernel_size=ksize)(net)
            net = tf.keras.layers.Conv2D(
                filters=filters, kernel_size=1, use_bias=False, padding="same"
            )(net)
            net = tf.keras.layers.BatchNormalization()(net)

            if res:
                residual = strided_drop.StridedDrop(residual.shape[1] - net.shape[1])(
                    residual
                )
                net = net + residual

            net = tf.keras.layers.Activation("relu")(net)

    if net.shape[1] > 1:
        if flags.spatial_attention:
            net = SpatialAttention(
                kernel_size=4,
                ring_buffer_size=net.shape[1] - 1,
            )(net)
        else:
            net = stream.Stream(
                cell=tf.keras.layers.Identity(),
                ring_buffer_size_in_time_dim=net.shape[1] - 1,
                use_one_step=False,
            )(net)

        if flags.pooled:
            # We want to use either Global Max Pooling or Global Average Pooling, but the esp-nn operator optimizations only benefit regular pooling operations

            if flags.max_pool:
                net = tf.keras.layers.MaxPooling2D(pool_size=(net.shape[1], 1))(net)
            else:
                net = tf.keras.layers.AveragePooling2D(pool_size=(net.shape[1], 1))(net)

    net = tf.keras.layers.Flatten()(net)
    net = tf.keras.layers.Dense(num_classes, activation="softmax")(net)

    return tf.keras.Model(input_audio, net)
```

```test.py
import os

import numpy as np
import tensorflow as tf
import seaborn as sns
import matplotlib.pyplot as plt
import yaml

from absl import logging
from typing import List
from microwakeword.inference import Model
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import confusion_matrix


def get_classes(config):
    label = {}
    with open(config['labels_path'], 'r') as f:
        label = yaml.safe_load(f)
        label[0] = "Sin detección"
    return label


def plot_confusion_matrix(confusion_mat, class_names):
    """
    Visualiza la matriz de confusión con nombres de clases.
    
    Args:
        confusion_mat (np.ndarray): Matriz de confusión.
        class_names (dict): Diccionario que mapea índices a nombres de clases.
    """
    # Convertir los índices a nombres de clases
    class_labels = [class_names[i] for i in range(len(class_names))]

    # Visualizar la matriz de confusión
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        confusion_mat,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=class_labels,  # Etiquetas del eje x
        yticklabels=class_labels,  # Etiquetas del eje y
    )
    plt.xlabel("Clases Predichas")
    plt.ylabel("Clases Verdaderas")
    plt.title("Matriz de Confusión")
    plt.xticks(rotation=45)  # Rotar etiquetas si son largas
    plt.yticks(rotation=0)
    plt.savefig("confusion_matrix.png")
    plt.show()


def compute_metrics_from_confusion(confusion_mat):
    """
    Calcula métricas globales (precisión, recall, etc.) desde una matriz de confusión.
    """
    true_positives = np.diag(confusion_mat)
    false_positives = np.sum(confusion_mat, axis=0) - true_positives
    false_negatives = np.sum(confusion_mat, axis=1) - true_positives

    precision = np.mean(true_positives / (true_positives + false_positives + 1e-9))
    recall = np.mean(true_positives / (true_positives + false_negatives + 1e-9))
    accuracy = np.sum(true_positives) / np.sum(confusion_mat)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
    }

def save_confusion_matrix(confusion_mat, class_names, file_path):
    """
    Guarda la matriz de confusión con nombres de clases en un archivo de texto.
    
    Args:
        confusion_mat (np.ndarray): Matriz de confusión.
        class_names (dict): Diccionario que mapea índices a nombres de clases.
        file_path (str): Ruta del archivo donde se guardará la matriz.
    """
    # Convertir los índices a nombres de clases
    class_labels = [class_names[i] for i in range(len(class_names))]

    # Crear una representación de la matriz con nombres de clases
    with open(file_path, "w") as f:
        # Escribir encabezados
        f.write("\t" + "\t".join(class_labels) + "\n")
        for i, row in enumerate(confusion_mat):
            f.write(f"{class_labels[i]}\t" + "\t".join(map(str, row)) + "\n")


def compute_metrics_multiclass(confusion_mat):
    """
    Calcula métricas globales y por clase a partir de una matriz de confusión multiclase.
    
    Args:
        confusion_mat (np.ndarray): Matriz de confusión de tamaño (num_classes x num_classes).
    
    Returns:
        dict: Diccionario con métricas globales y por clase.
    """
    num_classes = confusion_mat.shape[0]
    true_positives = np.diag(confusion_mat)  # Diagonal contiene los verdaderos positivos
    false_positives = np.sum(confusion_mat, axis=0) - true_positives  # Suma por columnas
    false_negatives = np.sum(confusion_mat, axis=1) - true_positives  # Suma por filas
    true_negatives = np.sum(confusion_mat) - (true_positives + false_positives + false_negatives)

    # Métricas por clase
    precision_per_class = true_positives / (true_positives + false_positives + 1e-9)
    recall_per_class = true_positives / (true_positives + false_negatives + 1e-9)
    f1_score_per_class = (
        2 * precision_per_class * recall_per_class / (precision_per_class + recall_per_class + 1e-9)
    )

    # Métricas globales
    accuracy = np.sum(true_positives) / np.sum(confusion_mat)
    precision_macro = np.mean(precision_per_class)
    recall_macro = np.mean(recall_per_class)
    f1_score_macro = np.mean(f1_score_per_class)

    return {
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_score_macro": f1_score_macro,
        "precision_per_class": precision_per_class,
        "recall_per_class": recall_per_class,
        "f1_score_per_class": f1_score_per_class,
    }

def compute_metrics(true_positives, true_negatives, false_positives, false_negatives):
    """Utility function to compute various metrics.

    Arguments:
        true_positives: Count of samples correctly predicted as positive
        true_negatives: Count of samples correctly predicted as negative
        false_positives: Count of samples incorrectly predicted as positive
        false_negatives: Count of samples incorrectly predicted as negative

    Returns:
        metric dictionary with keys for `accuracy`, `recall`, `precision`, `false_positive_rate`, `false_negative_rate`, and `count`
    """

    accuracy = float("nan")
    false_positive_rate = float("nan")
    false_negative_rate = float("nan")
    recall = float("nan")
    precision = float("nan")

    count = true_positives + true_negatives + false_positives + false_negatives

    if true_positives + true_negatives + false_positives + false_negatives > 0:
        accuracy = (true_positives + true_negatives) / count

    if false_positives + true_negatives > 0:
        false_positive_rate = false_positives / (false_positives + true_negatives)

    if true_positives + false_negatives > 0:
        false_negative_rate = false_negatives / (true_positives + false_negatives)
        recall = true_positives / (true_positives + false_negatives)

    if (true_positives + false_positives) > 0:
        precision = true_positives / (true_positives + false_positives)

    return {
        "accuracy": accuracy,
        "recall": recall,
        "precision": precision,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "count": count,
    }


def metrics_to_string(metrics):
    """Utility function to return a string that describes various metrics.

    Arguments:
        metrics: metric dictionary with keys for `accuracy`, `recall`, `precision`, `false_positive_rate`, `false_negative_rate`, and `count`

    Returns:
        string describing the given metrics
    """

    return "accuracy = {accuracy:.4%}; recall = {recall:.4%}; precision = {precision:.4%}; fpr = {fpr:.4%}; fnr = {fnr:.4%}; (N={count})".format(
        accuracy=metrics["accuracy"],
        recall=metrics["recall"],
        precision=metrics["precision"],
        fpr=metrics["false_positive_rate"],
        fnr=metrics["false_negative_rate"],
        count=metrics["count"],
    )


def compute_false_accepts_per_hour(
    streaming_probabilities_list: List[np.ndarray],
    cutoffs: np.array,
    ignore_slices_after_accept: int = 75,
    stride: int = 1,
    step_s: float = 0.02,
):
    """Computes the false accept per hour rates at various cutoffs given a list of streaming probabilities.

    Args:
        streaming_probabilities_list (List[numpy.ndarray]): A list containing streaming probabilities from negative audio clips
        cutoffs (numpy.array): An array of cutoffs/thresholds to test the false accpet rate at.
        ignore_slices_after_accept (int, optional): The number of probabililities slices to ignore after a false accept. Defaults to 75.
        stride (int, optional): The stride of the input layer. Defaults to 1.
        step_s (float, optional): The duration between each probabilitiy in seconds. Defaults to 0.02.

    Returns:
        numpy.ndarray: The false accepts per hour corresponding to thresholds in `cutoffs`.
    """
    cutoffs_count = cutoffs.shape[0]

    false_accepts_at_cutoffs = np.zeros(cutoffs_count)
    probabilities_duration_h = 0

    for track_probabilities in streaming_probabilities_list:
        probabilities_duration_h += len(track_probabilities) * stride * step_s / 3600.0

        cooldown_at_cutoffs = np.ones(cutoffs_count) * ignore_slices_after_accept

        for wakeword_probability in track_probabilities:
            # Decrease the cooldown cutoff by 1 with a minimum value of 0
            cooldown_at_cutoffs = np.maximum(
                cooldown_at_cutoffs - 1, np.zeros(cutoffs_count)
            )
            detection_boolean = (
                wakeword_probability > cutoffs
            )  # a list of detection states at each cutoff

            for index in range(cutoffs_count):
                if cooldown_at_cutoffs[index] == 0 and detection_boolean[index]:
                    false_accepts_at_cutoffs[index] += 1
                    cooldown_at_cutoffs[index] = ignore_slices_after_accept

    return false_accepts_at_cutoffs / probabilities_duration_h


def generate_roc_curve(
    false_accepts_per_hour: np.ndarray,
    false_rejections: np.ndarray,
    # positive_samples_probabilities: np.ndarray,
    cutoffs: np.ndarray,
    max_faph: float = 2.0,
):
    """Generates the coordinates for an ROC curve plotting false accepts per hour vs false rejections. Computes the false rejection rate at the specifiied cutoffs.

    Args:
        false_accepts_per_hour (numpy.ndarray): False accepts per hour rates for each threshold in `cutoffs`.
        false_rejections (numpy.ndarray): False rejection rates for each threshold in `cutoffs`.
        cutoffs (numpy.ndarray): Thresholds used for `false_ccepts_per_hour`
        max_faph (float, optional): The maximum false accept per hour rate to include in curve's coordinates. Defaults to 2.0.

    Returns:
        (numpy.ndarray, numpy.ndarray, numpy.ndarray): (false accept per hour coordinates, false rejection rate coordinates, cutoffs for each coordinate)
    """

    if false_accepts_per_hour[0] > max_faph:
        # Use linear interpolation to estimate false negative rate at max_faph

        # Increase the index until we find a faph less than max_faph
        index_of_first_viable = 1
        while false_accepts_per_hour[index_of_first_viable] > max_faph:
            index_of_first_viable += 1

        x0 = false_accepts_per_hour[index_of_first_viable - 1]
        y0 = false_rejections[index_of_first_viable - 1]
        x1 = false_accepts_per_hour[index_of_first_viable]
        y1 = false_rejections[index_of_first_viable - 1]

        fnr_at_max_faph = (y0 * (x1 - 2.0) + y1 * (2.0 - x0)) / (x1 - x0)
        cutoff_at_max_faph = (
            cutoffs[index_of_first_viable] + cutoffs[index_of_first_viable - 1]
        ) / 2.0
    else:
        # Smallest faph is less than max_faph, so assume the false negative rate is constant
        index_of_first_viable = 0
        fnr_at_max_faph = false_rejections[index_of_first_viable]
        cutoff_at_max_faph = cutoffs[index_of_first_viable]

    horizontal_coordinates = [max_faph]
    vertical_coordinates = [fnr_at_max_faph]
    cutoffs_at_coordinate = [cutoff_at_max_faph]

    for index in range(index_of_first_viable, len(false_rejections)):
        if false_accepts_per_hour[index] != horizontal_coordinates[-1]:
            # Only add a point if it is a new faph
            # This ensures if a faph rate is repeated, we use the small false negative rate
            horizontal_coordinates.append(false_accepts_per_hour[index])
            vertical_coordinates.append(false_rejections[index])
            cutoffs_at_coordinate.append(cutoffs[index])

    if horizontal_coordinates[-1] > 0:
        # If there isn't a cutoff with 0 faph, then add a coordinate at (0,1)
        horizontal_coordinates.append(0.0)
        vertical_coordinates.append(1.0)
        cutoffs_at_coordinate.append(0.0)

    # The points on the curve are listed in descending order, flip them before returning
    horizontal_coordinates = np.flip(horizontal_coordinates)
    vertical_coordinates = np.flip(vertical_coordinates)
    cutoffs_at_coordinate = np.flip(cutoffs_at_coordinate)
    return horizontal_coordinates, vertical_coordinates, cutoffs_at_coordinate


import librosa
import numpy as np

def mel_to_audio(mel_spectrogram, sr=16000, n_fft=512, step_ms=10, n_mels=40):
    """
    Convierte un espectrograma Mel en una señal de audio.
    
    Args:
        mel_spectrogram (np.ndarray): Espectrograma Mel (shape: [tiempo, n_mels] o [n_mels, tiempo]).
        sr (int): Tasa de muestreo del audio original.
        n_fft (int): Tamaño de la ventana FFT.
        step_ms (int): Desplazamiento entre ventanas consecutivas (en milisegundos).
        n_mels (int): Número de bandas Mel.
    
    Returns:
        np.ndarray: Señal de audio reconstruida.
    """
    # Calcular hop_length a partir de step_ms
    # hop_length = int(step_ms * sr / 1000)
    hop_length = mel_spectrogram.shape[0]

    if mel_spectrogram.shape[1] == n_mels:  # Si la segunda dimensión es n_mels
        mel_spectrogram = mel_spectrogram.T  # Transponer el tensor
    print("Forma del espectrograma Mel ajustado:", mel_spectrogram.shape)

    # Crear la matriz de filtro Mel inversa
    mel_basis = librosa.filters.mel(
        sr=sr,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=125,  # Límite inferior de frecuencia
        fmax=7500,  # Límite superior de frecuencia
    )
    mel_inverse = np.linalg.pinv(mel_basis)

    # Convertir características Mel a espectrograma de magnitud
    magnitude_spectrogram = np.dot(mel_inverse, mel_spectrogram)

    # Aplicar Griffin-Lim para reconstruir la fase
    audio_signal = librosa.griffinlim(
        magnitude_spectrogram,
        n_iter=10,  # Número de iteraciones para Griffin-Lim
        hop_length=hop_length,
        win_length=n_fft
    )

    return audio_signal


def tf_model_accuracy(
    config,
    folder,
    audio_processor,
    data_set="testing",
    accuracy_name="tf_model_accuracy.txt",
):
    # Obtener datos de prueba
    test_fingerprints, test_ground_truth, _ = audio_processor.get_data(
        data_set,
        batch_size=config["batch_size"],
        features_length=config["spectrogram_length"],
        truncation_strategy="truncate_start",
    )

    class_names = get_classes(config)

    with tf.device("/cpu:0"):
        # Cargar el modelo TensorFlow guardado
        model = tf.saved_model.load(os.path.join(config["train_dir"], folder))
        inference_batch_size = 1

        infer = model.signatures["serving_default"]

        # Listas para almacenar etiquetas verdaderas y predicciones
        y_true = []
        y_pred = []


        for i in range(0, len(test_fingerprints)):
            spectrogram_features = test_fingerprints[i : i + inference_batch_size]  # Tomar una muestra
            spectrogram_tensor = tf.convert_to_tensor(spectrogram_features, dtype=tf.float32)
            sample_ground_truth = int(test_ground_truth[i])


            result = infer(spectrogram_tensor)
            probabilities = result['output_0'].numpy()[0]  # Probabilidades para cada clase
            predicted_class = np.argmax(probabilities)  # Clase con mayor probabilidad
            
            # Almacenar etiquetas verdaderas y predicciones
            y_true.append(sample_ground_truth)
            y_pred.append(predicted_class)

            # Registro intermedio (opcional)
            if i % 1000 == 0 and i:
                logging.info(f"Procesando muestra {i} de {len(test_fingerprints)}")
    

    # Calcular la matriz de confusión
    confusion_mat = confusion_matrix(y_true, y_pred)

    # Visualizar la matriz de confusión
    plot_confusion_matrix(confusion_mat, class_names)


    # Guardar resultados
    metrics_string = compute_metrics_from_confusion(confusion_mat)
    logging.info("Final TensorFlow model on the " + data_set + " set: " + metrics_string)
    path = os.path.join(config["train_dir"], folder)
    with open(os.path.join(path, accuracy_name), "wt") as fd:
        fd.write(metrics_string + "\n")
        fd.write("Matriz de confusión:\n")
        np.savetxt(fd, confusion_mat, fmt="%d")

    return compute_metrics_from_confusion(confusion_mat)


def tflite_streaming_model_roc(
    config,
    folder,
    audio_processor,
    data_set="testing",
    ambient_set="testing_ambient",
    tflite_model_name="stream_state_internal.tflite",
    accuracy_name="tflite_streaming_roc.txt",
    sliding_window_length=5,
    ignore_slices_after_accept=25,
):
    """Function to test a tflite model false accepts per hour and false rejection rates.

    Model can be streaming or nonstreaming. Nonstreaming models are strided by 1 spectrogram feature in the time dimension.

    Args:
        config (dict): dictionary containing microWakeWord training configuration
        folder (str): folder containing the TFLite model
        audio_processor (FeatureHandler): microWakeWord FeatureHandler object for retrieving spectrograms
        data_set (str, optional): Dataset for testing recall. Defaults to "testing".
        ambient_set (str, optional): Dataset for testing false accepts per hour. Defaults to "testing_ambient".
        tflite_model_name (str, optional): filename of the TFLite model. Defaults to "stream_state_internal.tflite".
        accuracy_name (str, optional): filename to save metrics at various cutoffs. Defaults to "tflite_streaming_roc.txt".
        sliding_window_length (int, optional): the length of the sliding window for computing average probabilities. Defaults to 1.

    Returns:
        float: The Area under the false accept per hour vs. false rejection curve.
    """
    stride = config["stride"]
    model = Model(
        os.path.join(config["train_dir"], folder, tflite_model_name), stride=stride
    )

    test_ambient_fingerprints, _, _ = audio_processor.get_data(
        ambient_set,
        batch_size=config["batch_size"],
        features_length=config["spectrogram_length"],
        truncation_strategy="none",
    )

    logging.info("Testing the " + ambient_set + " set.")
    ambient_streaming_probabilities = []
    for spectrogram_track in test_ambient_fingerprints:
        streaming_probabilities = model.predict_spectrogram(spectrogram_track)
        sliding_window_probabilities = sliding_window_view(
            streaming_probabilities, sliding_window_length
        )
        moving_average = sliding_window_probabilities.mean(axis=-1)
        ambient_streaming_probabilities.append(moving_average)

    cutoffs = np.arange(0, 1.01, 0.01)
    # ignore_slices_after_accept = 25

    faph = compute_false_accepts_per_hour(
        ambient_streaming_probabilities,
        cutoffs,
        ignore_slices_after_accept,
        stride=config["stride"],
        step_s=config["window_step_ms"] / 1000,
    )

    test_fingerprints, test_ground_truth, _ = audio_processor.get_data(
        data_set,
        batch_size=config["batch_size"],
        features_length=config["spectrogram_length"],
        truncation_strategy="none",
    )

    logging.info("Testing the " + data_set + " set.")

    positive_sample_streaming_probabilities = []
    for i in range(len(test_fingerprints)):
        if test_ground_truth[i]:
            # Only test positive samples
            streaming_probabilities = model.predict_spectrogram(test_fingerprints[i])
            sliding_window_probabilities = sliding_window_view(
                streaming_probabilities[ignore_slices_after_accept:],
                sliding_window_length,
            )
            moving_average = sliding_window_probabilities.mean(axis=-1)
            positive_sample_streaming_probabilities.append(np.max(moving_average))

    # Compute the false negative rates at each cutoff
    false_negative_rate_at_cutoffs = []
    for cutoff in cutoffs:
        true_accepts = sum(i > cutoff for i in positive_sample_streaming_probabilities)
        false_negative_rate_at_cutoffs.append(
            1 - true_accepts / len(positive_sample_streaming_probabilities)
        )

    x_coordinates, y_coordinates, cutoffs_at_points = generate_roc_curve(
        false_accepts_per_hour=faph,
        false_rejections=false_negative_rate_at_cutoffs,
        cutoffs=cutoffs,
    )

    path = os.path.join(config["train_dir"], folder)
    with open(os.path.join(path, accuracy_name), "wt") as fd:
        auc = np.trapz(y_coordinates, x_coordinates)
        auc_string = "AUC {:.5f}".format(auc)
        logging.info(auc_string)
        fd.write(auc_string + "\n")

        for i in range(0, x_coordinates.shape[0]):
            cutoff_string = "Cutoff {:.2f}: frr={:.4f}; faph={:.3f}".format(
                cutoffs_at_points[i], y_coordinates[i], x_coordinates[i]
            )
            logging.info(cutoff_string)
            fd.write(cutoff_string + "\n")

    return auc


def tflite_model_accuracy(
    config,
    folder,
    audio_processor,
    data_set="testing",
    tflite_model_name="stream_state_internal.tflite",
    accuracy_name="tflite_model_accuracy.txt",
):
    # Cargar el modelo TFLite
    model = Model(os.path.join(config["train_dir"], folder, tflite_model_name))

    # Determinar la estrategia de truncamiento
    truncation_strategy = "truncate_start"
    if data_set.endswith("ambient"):
        truncation_strategy = "none"

    # Obtener datos de prueba
    test_fingerprints, test_ground_truth, _ = audio_processor.get_data(
        data_set,
        batch_size=config["batch_size"],
        features_length=config["spectrogram_length"],
        truncation_strategy=truncation_strategy,
    )

    logging.info(f"Testing TFLite model on the {data_set} set")

    # Listas para almacenar etiquetas verdaderas y predicciones
    y_true = []
    y_pred = []
    class_names = get_classes(config)

    for i in range(len(test_fingerprints)):
        spectrogram = test_fingerprints[i].astype(np.float32)
        probabilities = model.predict_spectrogram(spectrogram)
        print("Holaaaaaaaaaaaa")
        predicted_class = np.argmax(probabilities[-1])  # Clase con mayor probabilidad
        print(f"Clase predicha para la muestra {i}: {predicted_class}")

        # Almacenar etiquetas verdaderas y predicciones
        true_class = int(test_ground_truth[i])  # Convertir a entero si es necesario
        y_true.append(true_class)
        y_pred.append(predicted_class)

        # Registro intermedio (opcional)
        if i % 1000 == 0 and i:
            logging.info(f"Procesando muestra {i} de {len(test_fingerprints)}")

    # Calcular la matriz de confusión
    confusion_mat = confusion_matrix(y_true, y_pred)
    print("Matriz de confusión:\n", confusion_mat)

    class_names = get_classes(config)
    plot_confusion_matrix(confusion_mat, class_names)

    # Calcular métricas globales y por clase
    metrics = compute_metrics_multiclass(confusion_mat)

    # Guardar resultados
    metrics_string = (
        f"Accuracy: {metrics['accuracy']:.4f}\n"
        f"Precisión macro: {metrics['precision_macro']:.4f}\n"
        f"Recall macro: {metrics['recall_macro']:.4f}\n"
        f"F1-score macro: {metrics['f1_score_macro']:.4f}"
    )
    logging.info(f"Final TFLite model on the {data_set} set:\n{metrics_string}")
    path = os.path.join(config["train_dir"], folder)
    with open(os.path.join(path, accuracy_name), "wt") as fd:
        fd.write(metrics_string + "\n")
        fd.write("Matriz de confusión:\n")
        np.savetxt(fd, confusion_mat, fmt="%d")

    return metrics
```

```train.py
```

```utils.py
```
