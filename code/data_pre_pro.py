import json
import re
import os
import sys


def clean_text(text: str) -> str:
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = re.sub(r" {2,}", " ", text)  # collapse multiple spaces
    return text.strip()


def deduplicate(data: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    duplicates_removed = 0
    for entry in data:
        key = (entry["content"], entry["sentiment"])
        if key not in seen:
            seen.add(key)
            unique.append(entry)
        else:
            duplicates_removed += 1
    print(f"  Duplicates removed: {duplicates_removed}")
    return unique


def preprocess(input_path: str, output_path: str) -> None:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} entries from {os.path.basename(input_path)}")

    #clean ws
    cleaned_count = 0
    for entry in data:
        original = entry["content"]
        entry["content"] = clean_text(original)
        if entry["content"] != original:
            cleaned_count += 1

    print(f"  Whitespace-cleaned entries: {cleaned_count}")

    data = deduplicate(data)

    print(f"Final dataset size: {len(data)}")

    #save data
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Saved data to {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(f"please provide a path to input and output files")
        sys.exit(1)
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    preprocess(input_path, output_path)
