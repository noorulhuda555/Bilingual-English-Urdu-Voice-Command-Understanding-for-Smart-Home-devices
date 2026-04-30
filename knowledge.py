import re
from typing import List, Dict, Optional
from rapidfuzz import process, fuzz

DEVICE_REGISTRY: Dict[str, dict] = {
    "Light": {
        "aliases": [
            "light", "lamp", "bulb", "lights", "lighting", "led", "tube light",
            "لائٹ", "بتی", "بلب", "روشنی", "ٹیوب لائٹ",
            "batti", "bulbi", "roshni", "bijli"
        ],
        "intents": ["iot_hue_lightchange", "iot_hue_lighton", "iot_hue_lightoff"]
    },
    "Fan": {
        "aliases": [
            "fan", "ceiling fan", "exhaust", "cooler", "pedestal fan",
            "پنکھا", "فین", "ایگزاسٹ", "پنکھے",
            "pankha", "pankhay", "feen"
        ],
        "intents": ["iot_hue_lighton", "iot_hue_lightoff"]
    },
    "Air Conditioner": {
        "aliases": [
            "ac", "a.c", "a-c", "air conditioner", "split", "inverter",
            "اے سی", "ایئر کنڈیشنر", "ایسی",
            "ay-see", "aircon"
        ],
        "intents": ["iot_hue_lighton", "iot_hue_lightoff", "iot_wemo_on", "iot_wemo_off"]
    },
    "Television": {
        "aliases": [
            "tv", "television", "smart tv", "led tv", "telly",
            "ٹی وی", "ٹیلی ویژن", "ایل ای ڈی",
            "teevee", "tivi"
        ],
        "intents": ["iot_hue_lighton", "iot_hue_lightoff", "media_play"]
    },
    "Door Lock": {
        "aliases": [
            "door", "lock", "gate", "entrance", "security lock",
            "دروازہ", "تالہ", "گیٹ", "لاک",
            "darwaza", "tala", "baab"
        ],
        "intents": ["iot_wemo_on", "iot_wemo_off"]
    }
}


LOCATION_REGISTRY = {
    "Kitchen":     ["kitchen", "کچن", "باورچی خانہ", "bawarchi khana", "rasoi"],
    "Bedroom":     ["bedroom", "room", "کمرہ", "kamra", "sonay wala kamra", "bed room"],
    "Living Room": ["living room", "lounge", "hall", "لاؤنج", "ہال", "bethak", "baithak"],
    "Bathroom":    ["bathroom", "washroom", "باتھ روم", "غسل خانہ", "ghusal khana"],
    "Office":      ["office", "study", "دفتر", "آفس", "daftar"]
}

# Pre-flattening for high-speed lookup
ALIAS_TO_CANONICAL = {alias.lower(): canon for canon, info in DEVICE_REGISTRY.items() for alias in info['aliases']}
ALIAS_TO_CANONICAL.update({canon.lower(): canon for canon in DEVICE_REGISTRY.keys()})

LOC_ALIAS_TO_CANONICAL = {alias.lower(): canon for canon, aliases in LOCATION_REGISTRY.items() for alias in aliases}
LOC_ALIAS_TO_CANONICAL.update({canon.lower(): canon for canon in LOCATION_REGISTRY.keys()})

def resolve_entity(raw_value: str, alias_map: dict, threshold: int = 75) -> Optional[str]:
    if not raw_value: return None
    query = raw_value.lower().strip()
    
    # 1. Direct hit
    if query in alias_map:
        return alias_map[query]
    
    # 2. Fuzzy match (Resilient to 'lyght', 'panka', etc.)
    choices = list(alias_map.keys())
    match = process.extractOne(query, choices, scorer=fuzz.WRatio, score_cutoff=threshold)
    
    if match:
        return alias_map[match[0]]
    return None


def inject_knowledge(prediction: dict) -> dict:
    raw_slots = prediction.get('slots', [])
    enriched_entities = []
    
    final_device = None
    final_location = None

    # Process extracted slots
    for slot in raw_slots:
        label = slot['label']
        value = slot['token']
        
        # Resolve Devices
        if any(x in label for x in ["device", "object", "item"]):
            resolved = resolve_entity(value, ALIAS_TO_CANONICAL)
            if resolved:
                final_device = resolved
                enriched_entities.append({"type": "device", "raw": value, "canonical": resolved})
        
        # Resolve Locations
        if any(x in label for x in ["loc", "place", "room"]):
            resolved = resolve_entity(value, LOC_ALIAS_TO_CANONICAL)
            if resolved:
                final_location = resolved
                enriched_entities.append({"type": "location", "raw": value, "canonical": resolved})

    return {
        "intent": prediction.get("intent"),
        "original_slots": raw_slots,
        "resolved_entities": enriched_entities,
        "action_package": {
            "device": final_device,
            "location": final_location,
            "command": prediction.get("intent")
        }
    }

