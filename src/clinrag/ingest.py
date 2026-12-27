from dataclasses import dataclass
from pathlib import Path

@dataclass
class Chunk:
    id: int
    doc: str
    title: str
    section: str
    text: str
    roles: list

    @property
    def contextual(self) -> str:  # context-aware chunking
        return f"{self.title} | {self.section}\n{self.text}"

def split(text: str, size: int = 500, overlap: int = 80):
    words, out, current = text.split(), [], []
    for word in words:
        current.append(word)
        if len(" ".join(current)) >= size:
            out.append(" ".join(current))
            tail = []
            while current and len(" ".join(tail)) < overlap:
                tail.insert(0, current.pop())
            current = tail
    if current:
        out.append(" ".join(current))
    return out

def load_chunks(folder: Path):
    chunks = []
    for path in sorted(folder.glob("*.md")):
        _, header, body = path.read_text(encoding="utf-8").split("---", 2)
        meta = dict(line.split(": ", 1) for line in header.strip().splitlines())
        for block in body.split("## ")[1:]:
            section, content = block.split("\n", 1)
            for piece in split(content):
                chunks.append(Chunk(len(chunks), path.stem, meta["title"],
                                    section.strip(), piece, meta["roles"].split(",")))
    return chunks
