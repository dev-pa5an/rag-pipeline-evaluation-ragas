import json

with open("evaluation_dataset.json", "r", encoding="utf-8") as f:
    data = json.load(f)

for row in data:
    row["retrieved_contexts"] = [
        chunk["text"] for chunk in row["retrieved_contexts"]
    ]

with open("evaluation_dataset.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)