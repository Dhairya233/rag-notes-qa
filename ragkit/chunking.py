from dataclasses import dataclass
from pathlib import Path

from .text import sentences


@dataclass(frozen=True)
class Chunk:
    source: str  # file name, used for citations
    index: int  # position of the chunk inside its file
    text: str


def split_long(sentence: str, max_words: int) -> list[str]:
    """A "sentence" longer than max_words (no punctuation, a table, a code block) is cut into word windows,
    otherwise one unpunctuated note would become a single giant chunk that matches everything."""
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def chunk_text(text: str, max_words: int = 80, overlap_sentences: int = 1) -> list[str]:
    """Pack whole sentences into chunks of about max_words, repeating the last
    sentence(s) of a chunk at the start of the next so an idea is not cut in half."""
    if max_words < 5:
        raise ValueError("max_words is too small")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences cannot be negative")
    sents = [piece for s in sentences(text) for piece in split_long(s, max_words)]
    chunks, current = [], []
    for s in sents:
        words_now = sum(len(x.split()) for x in current)
        if current and words_now + len(s.split()) > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            # if the carried-over sentence plus the new one is still too long, drop the overlap
            if sum(len(x.split()) for x in current) + len(s.split()) > max_words:
                current = []
        current.append(s)
    if current:
        chunks.append(" ".join(current))
    return chunks


def load_folder(folder: str | Path, max_words: int = 80, overlap_sentences: int = 1) -> list[Chunk]:
    """Chunk every .md and .txt file directly inside `folder`. Raises a clear error for a missing folder
    or a file that is not UTF-8, instead of quietly answering from nothing."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"notes folder not found: {folder}")
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*.md")) + sorted(folder.glob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"{path.name} is not valid UTF-8 text") from None
        body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
        for i, piece in enumerate(chunk_text(body, max_words, overlap_sentences)):
            chunks.append(Chunk(path.name, i, piece))
    return chunks
