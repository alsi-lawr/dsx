"""Write DSX's token map and bucket layout for a V4.1 EXL3 checkpoint."""
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer
from v41_gguf_meta import engram_layout

if __name__ == "__main__":
    root = Path(sys.argv[1])
    config = json.loads((root / "config.json").read_text())["text_config"]
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    data = engram_layout(config, tokenizer)
    (root / "dsx-engram.json").write_text(json.dumps(data) + "\n")
