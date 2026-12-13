"""Reproducible synthetic training corpus.

The corpus is generated procedurally from templates and word lists defined in
this file, driven by a seeded ``random.Random``. Given the same
``GENERATOR_VERSION``, seed and document count, the output is byte-identical
on every platform (no hash-order or locale dependence).

Two document kinds are produced:

* short narratives ("stories") about characters, places and objects;
* chat transcripts using the role markers ``<|user|>`` / ``<|assistant|>``,
  answering simple questions from a small fact table (colours, counts,
  arithmetic, opposites, simple recall), so the model learns the chat format
  the gateway will send it.

Limitations (deliberate): low lexical diversity, template structure, no world
knowledge beyond the tables below. The model trained on this corpus is a
workload for the orchestration platform, not a useful assistant.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

GENERATOR_VERSION = "1.0.0"

BOS = "<|bos|>"
EOS = "<|eos|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"

NAMES = [
    "Pip", "Mara", "Tobin", "Lena", "Oskar", "Juno", "Felix", "Nia", "Rowan", "Ivy",
    "Bram", "Cleo", "Dax", "Esme", "Hugo", "Iris", "Kai", "Luca", "Mila", "Otto",
]
ANIMALS = [
    "fox", "rabbit", "owl", "bear", "otter", "cat", "dog", "mouse", "deer", "hedgehog",
    "badger", "duck", "frog", "squirrel", "wolf", "goat",
]
PLACES = [
    "the river", "the old forest", "a quiet village", "the hill", "the harbor", "the garden",
    "the market", "the library", "the mountain", "the meadow", "the bakery", "the station",
]
OBJECTS = [
    "a red kite", "a small lantern", "a blue box", "an old map", "a wooden boat", "a silver key",
    "a warm scarf", "a basket of apples", "a paper star", "a green umbrella", "a tiny bell",
    "a book of songs",
]
ADJECTIVES = [
    "brave", "curious", "gentle", "clever", "sleepy", "cheerful", "shy", "patient", "busy", "kind",
]
FEELINGS = ["happy", "tired", "proud", "calm", "excited", "hungry", "surprised", "grateful"]
TIMES = ["one morning", "in the evening", "after the rain", "on a cold day", "at noon", "one spring day"]
WEATHER = ["sunny", "rainy", "windy", "foggy", "snowy", "cloudy"]
ACTIONS = [
    "looked for", "found", "carried", "shared", "fixed", "painted", "lost", "gave away", "hid", "cleaned",
]

COLOR_FACTS = {
    "the sky": "blue", "grass": "green", "snow": "white", "a lemon": "yellow", "coal": "black",
    "a tomato": "red", "an orange": "orange", "a plum": "purple", "chocolate": "brown",
    "the sea": "blue", "a cloud": "white", "a leaf": "green",
}
OPPOSITES = {
    "hot": "cold", "big": "small", "fast": "slow", "up": "down", "day": "night", "happy": "sad",
    "open": "closed", "light": "dark", "early": "late", "full": "empty", "old": "new", "wet": "dry",
}
NUMBER_WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty",
]
GREETINGS_USER = ["Hello!", "Hi there.", "Good morning.", "Hey!", "Hello, how are you?"]
GREETINGS_ASSISTANT = [
    "Hello! How can I help you today?",
    "Hi! What would you like to talk about?",
    "Good to see you. Ask me anything simple.",
    "Hello! I am a tiny model, but I will try to help.",
]


def _story(rng: random.Random) -> str:
    name = rng.choice(NAMES)
    animal = rng.choice(ANIMALS)
    adj = rng.choice(ADJECTIVES)
    place = rng.choice(PLACES)
    place2 = rng.choice([p for p in PLACES if p != place])
    obj = rng.choice(OBJECTS)
    friend = rng.choice([n for n in NAMES if n != name])
    friend_animal = rng.choice(ANIMALS)
    feeling = rng.choice(FEELINGS)
    time = rng.choice(TIMES)
    weather = rng.choice(WEATHER)
    action = rng.choice(ACTIONS)
    sentences = [
        f"Once upon a time, there was a {adj} {animal} named {name} who lived near {place}.",
        f"{time.capitalize()}, the weather was {weather}, and {name} {action} {obj}.",
        f"{name} walked to {place2} to find {friend}, a {friend_animal}.",
        rng.choice([
            f"{friend} said, \"What a surprise! Let us go together.\"",
            f"{friend} smiled and asked, \"Where did you get {obj}?\"",
            f"\"I need your help,\" said {name} to {friend}.",
        ]),
        rng.choice([
            f"Together they walked back to {place} before it got dark.",
            f"They sat by {place2} and talked for a long time.",
            f"They decided to share {obj} with everyone in the village.",
        ]),
        f"At the end of the day, {name} felt {feeling}.",
    ]
    # Drop one optional middle sentence sometimes for variety.
    if rng.random() < 0.3:
        del sentences[rng.randint(2, 4)]
    return " ".join(sentences)


def _qa_pair(rng: random.Random) -> tuple[str, str]:
    kind = rng.randrange(7)
    if kind == 0:
        thing = rng.choice(list(COLOR_FACTS))
        return (
            rng.choice([f"What color is {thing}?", f"Tell me the color of {thing}."]),
            f"The color of {thing} is {COLOR_FACTS[thing]}.",
        )
    if kind == 1:
        word = rng.choice(list(OPPOSITES))
        return (f"What is the opposite of {word}?", f"The opposite of {word} is {OPPOSITES[word]}.")
    if kind == 2:
        a, b = rng.randint(0, 10), rng.randint(0, 10)
        return (
            rng.choice([f"What is {a} plus {b}?", f"Add {a} and {b}."]),
            f"{a} plus {b} is {a + b}.",
        )
    if kind == 3:
        n = rng.randint(0, 20)
        return (f"How do you write {n} in words?", f"{n} is written as {NUMBER_WORDS[n]}.")
    if kind == 4:
        name, animal, place = rng.choice(NAMES), rng.choice(ANIMALS), rng.choice(PLACES)
        return (
            f"Tell me a short story about a {animal}.",
            f"{name} the {animal} lived near {place}. "
            f"Every day {name} {rng.choice(ACTIONS)} {rng.choice(OBJECTS)}. "
            f"{name} was {rng.choice(FEELINGS)}.",
        )
    if kind == 5:
        return (rng.choice(GREETINGS_USER), rng.choice(GREETINGS_ASSISTANT))
    n = rng.randint(1, 9)
    return (f"What number comes after {n}?", f"The number after {n} is {n + 1}.")


def _chat(rng: random.Random) -> str:
    turns = rng.randint(1, 3)
    parts = []
    for _ in range(turns):
        q, a = _qa_pair(rng)
        parts.append(f"{USER} {q} {ASSISTANT} {a}")
    return " ".join(parts)


def generate_documents(seed: int, n_docs: int, chat_fraction: float = 0.5) -> list[str]:
    """Return ``n_docs`` documents, each wrapped in BOS/EOS markers."""
    rng = random.Random(seed)
    docs = []
    for _ in range(n_docs):
        body = _chat(rng) if rng.random() < chat_fraction else _story(rng)
        docs.append(f"{BOS}{body}{EOS}")
    return docs


@dataclass(frozen=True)
class CorpusManifest:
    generator_version: str
    seed: int
    n_docs: int
    chat_fraction: float
    n_chars: int
    sha256: str

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2)


def write_corpus(out_dir: Path, seed: int, n_docs: int, chat_fraction: float = 0.5) -> CorpusManifest:
    out_dir.mkdir(parents=True, exist_ok=True)
    text = "\n".join(generate_documents(seed, n_docs, chat_fraction))
    data = text.encode("utf-8")
    (out_dir / "corpus.txt").write_bytes(data)
    manifest = CorpusManifest(
        generator_version=GENERATOR_VERSION,
        seed=seed,
        n_docs=n_docs,
        chat_fraction=chat_fraction,
        n_chars=len(text),
        sha256=hashlib.sha256(data).hexdigest(),
    )
    (out_dir / "manifest.json").write_text(manifest.to_json(), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the FORGE synthetic corpus.")
    parser.add_argument("--out", type=Path, default=Path("data/corpus"))
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--docs", type=int, default=40_000)
    parser.add_argument("--chat-fraction", type=float, default=0.5)
    args = parser.parse_args()
    manifest = write_corpus(args.out, args.seed, args.docs, args.chat_fraction)
    print(manifest.to_json())


if __name__ == "__main__":
    main()
