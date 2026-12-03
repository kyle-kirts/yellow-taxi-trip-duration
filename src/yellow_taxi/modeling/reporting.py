import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_report(report, output):
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=output.parent, delete=False, encoding="utf-8") as stream:
        stream.write(serialized)
    Path(stream.name).replace(output)
    print(serialized, end="")
    print("Saved metrics:", output)
