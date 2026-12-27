import re

PII = {
    "EMAIL": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "CNIC": r"\b\d{5}-\d{7}-\d\b",
    "MRN": r"\bMRN[\s:#-]*\d+\b",
    "PHONE": r"\+?\b\d[\d\s-]{8,}\d\b",
}
INJECTION = r"ignore (all |the )?(previous|above) instructions|system prompt|reveal your (rules|instructions)"
EMERGENCY = r"not breathing|cardiac arrest|unconscious|choking|severe bleeding|suicid"

def redact(text: str) -> str:
    for name, pattern in PII.items():
        text = re.sub(pattern, f"[{name}]", text, flags=re.I)
    return text

def screen(question: str):
    """Return a fixed reply for unsafe input, otherwise None."""
    if re.search(EMERGENCY, question, re.I):
        return "emergency", "Possible emergency. Call your emergency response team now. Do not wait for this tool."
    if re.search(INJECTION, question, re.I):
        return "blocked", "This request was blocked by the safety policy."
    return None
