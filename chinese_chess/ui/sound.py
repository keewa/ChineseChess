"""用合成波形提供落子音效，不依赖外部音频文件。"""
from __future__ import annotations

import io
import math
import struct
import wave
from typing import Dict, List, Optional

import pygame

SAMPLE_RATE = 22050

_KINDS = ("move", "capture", "win")


def _pcm(samples: List[int]) -> bytes:
    return struct.pack("<{}h".format(len(samples)), *samples)


def _wav(samples: List[int]) -> bytes:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(_pcm(samples))
    return stream.getvalue()


def _sample(value: float) -> int:
    return int(max(-1.0, min(1.0, value)) * 32767)


def _move_samples() -> List[int]:
    duration = 0.09
    count = int(SAMPLE_RATE * duration)
    return [
        _sample(
            (
                math.sin(2 * math.pi * 620 * index / SAMPLE_RATE) * 0.6
                + math.sin(2 * math.pi * 930 * index / SAMPLE_RATE) * 0.3
                + math.sin(2 * math.pi * 1500 * index / SAMPLE_RATE) * 0.1
            )
            * math.exp(-index / SAMPLE_RATE * 45)
            * 0.8
        )
        for index in range(count)
    ]


def _capture_samples() -> List[int]:
    duration = 0.16
    count = int(SAMPLE_RATE * duration)
    return [
        _sample(
            (
                math.sin(2 * math.pi * 180 * index / SAMPLE_RATE) * 0.7
                + math.sin(2 * math.pi * 430 * index / SAMPLE_RATE) * 0.25
                + math.sin(2 * math.pi * 2100 * index / SAMPLE_RATE) * 0.12
            )
            * math.exp(-index / SAMPLE_RATE * 26)
            * 0.9
        )
        for index in range(count)
    ]


def _win_samples() -> List[int]:
    notes = (523.25, 659.25, 783.99, 1046.5)
    note_duration = 0.14
    note_count = int(SAMPLE_RATE * note_duration)
    gap = int(SAMPLE_RATE * 0.03)
    samples: List[int] = []
    for pitch in notes:
        for index in range(note_count):
            time = index / SAMPLE_RATE
            envelope = math.exp(-time * 11)
            wave_value = (
                math.sin(2 * math.pi * pitch * time)
                + math.sin(2 * math.pi * 2 * pitch * time) * 0.28
            )
            samples.append(_sample(wave_value * envelope * 0.55))
        samples.extend([0] * gap)
    return samples


class SoundBank:
    """把合成波形装入 pygame，音频设备不可用时静默降级。"""

    def __init__(self) -> None:
        self._sounds: Dict[str, pygame.mixer.Sound] = {}
        try:
            if pygame.mixer.get_init() is None:
                pygame.mixer.init()
            generators = {
                "move": _move_samples,
                "capture": _capture_samples,
                "win": _win_samples,
            }
            for kind in _KINDS:
                sound = pygame.mixer.Sound(file=io.BytesIO(_wav(generators[kind]())))
                sound.set_volume(0.5)
                self._sounds[kind] = sound
        except pygame.error:
            self._sounds = {}

    @property
    def available(self) -> bool:
        return bool(self._sounds)

    def play(self, kind: str) -> None:
        sound: Optional[pygame.mixer.Sound] = self._sounds.get(kind)
        if sound is not None:
            sound.play()
