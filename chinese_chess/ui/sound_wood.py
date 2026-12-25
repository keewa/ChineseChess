"""另一套落子音效：木质敲击质感，与 sound.py 并存供听感对比。"""
from __future__ import annotations

import io
import math
import struct
import wave
from typing import Dict, List, Optional, Sequence, Tuple

import pygame

SAMPLE_RATE = 22050
_NOISE_SEED = 20261214


def _sample(value: float) -> int:
    return int(max(-1.0, min(1.0, value)) * 32767)


def _wav(samples: List[int]) -> bytes:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(struct.pack("<{}h".format(len(samples)), *samples))
    return stream.getvalue()


def _wood_samples(
    duration: float,
    resonances: Sequence[Tuple[int, float]],
    transient_decay: float,
    body_decay: float,
    resonance_decay: float,
    noise_cutoff: float,
    gain: float,
    seed: int,
    second_strike: bool = False,
) -> List[int]:
    count = int(SAMPLE_RATE * duration)
    state = seed
    raw: List[float] = []
    for _ in range(count):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        raw.append(state / 0x3FFFFFFF - 1.0)

    filtered: List[float] = []
    previous = 0.0
    for value in raw:
        previous += noise_cutoff * (value - previous)
        filtered.append(previous)

    samples: List[int] = []
    for index in range(count):
        time = index / SAMPLE_RATE
        transient = raw[index] * math.exp(-time / transient_decay) * 0.6
        body = filtered[index] * math.exp(-time / body_decay) * 0.5
        tone = sum(
            amplitude * math.sin(2 * math.pi * frequency * time)
            for frequency, amplitude in resonances
        )
        resonance = tone * math.exp(-time / resonance_decay) * 0.45

        if second_strike:
            offset = time - 0.011
            if offset >= 0:
                transient += raw[index] * math.exp(-offset / 0.0014) * 0.28
                body += filtered[index] * math.exp(-offset / 0.006) * 0.2

        samples.append(_sample((transient + body + resonance) * gain))
    return samples


def _move_samples() -> List[int]:
    return _wood_samples(
        duration=0.13,
        resonances=((330, 1.0), (560, 0.45), (910, 0.2)),
        transient_decay=0.0018,
        body_decay=0.010,
        resonance_decay=0.028,
        noise_cutoff=0.35,
        gain=0.85,
        seed=_NOISE_SEED,
    )


def _capture_samples() -> List[int]:
    return _wood_samples(
        duration=0.20,
        resonances=((210, 1.0), (380, 0.5), (680, 0.25)),
        transient_decay=0.0022,
        body_decay=0.016,
        resonance_decay=0.040,
        noise_cutoff=0.28,
        gain=1.0,
        seed=_NOISE_SEED + 3,
        second_strike=True,
    )


def _win_samples() -> List[int]:
    strike = _wood_samples(
        duration=0.09,
        resonances=((300, 1.0), (520, 0.4), (870, 0.18)),
        transient_decay=0.0016,
        body_decay=0.008,
        resonance_decay=0.022,
        noise_cutoff=0.32,
        gain=0.7,
        seed=_NOISE_SEED + 7,
    )
    gap = [0] * int(SAMPLE_RATE * 0.11)
    samples: List[int] = []
    for _ in range(3):
        samples.extend(strike)
        samples.extend(gap)
    return samples


class SoundBank:
    """把木质敲击波形装入 pygame，行为与 sound.SoundBank 一致。"""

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
            for kind, generate in generators.items():
                sound = pygame.mixer.Sound(file=io.BytesIO(_wav(generate())))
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
