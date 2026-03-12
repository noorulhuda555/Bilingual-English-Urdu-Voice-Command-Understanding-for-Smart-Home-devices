import json
import re
from pathlib import Path


# ---------------------------
# Convert annotated sentence
# Example:
# wake me up at [time : five am] [date : this week]
# ---------------------------
def extract_slots(annot_utt):
    pattern = r"\[(.*?)\s:\s(.*?)\]"
    matches = re.findall(pattern, annot_utt)

    slots = []

    for slot_type, slot_value in matches:
        slots.append((slot_type.strip(), slot_value.strip()))

    return slots


# ---------------------------
# Convert tokens to BIO labels
# ---------------------------
def create_slot_labels(tokens, slots):
    labels = ["O"] * len(tokens)

    for slot_type, slot_value in slots:
        slot_tokens = slot_value.split()

        for i in range(len(tokens)):
            if tokens[i:i+len(slot_tokens)] == slot_tokens:
                labels[i] = "B-" + slot_type
                for j in range(1, len(slot_tokens)):
                    labels[i+j] = "I-" + slot_type

    return labels


# ---------------------------
# Process a single jsonl file
# ---------------------------
def process_file(filepath):

    processed = []

    with open(filepath, "r", encoding="utf-8") as f:

        for line in f:
            sample = json.loads(line)

            text = sample["utt"]
            intent = sample["intent"]
            annot = sample["annot_utt"]
            locale = sample["locale"]

            tokens = text.split()

            slots = extract_slots(annot)

            slot_labels = create_slot_labels(tokens, slots)

            processed_sample = {
                "tokens": tokens,
                "intent": intent,
                "slot_labels": slot_labels,
                "locale": locale
            }

            processed.append(processed_sample)

    return processed


# ---------------------------
# MAIN SCRIPT
# ---------------------------
def main():

    en_path = "en-US.jsonl"
    ur_path = "ur-PK.jsonl"

    en_data = process_file(en_path)
    ur_data = process_file(ur_path)

    dataset = en_data + ur_data

    print("English samples:", len(en_data))
    print("Urdu samples:", len(ur_data))
    print("Total samples:", len(dataset))

    output_path = Path("processed_dataset.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print("Processed dataset saved to:", output_path)


if __name__ == "__main__":
    main()