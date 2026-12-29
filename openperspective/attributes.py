"""Attributes and languages of the model."""

TOXICITY = ["TOXICITY", "SEVERE_TOXICITY", "IDENTITY_ATTACK", "INSULT", "PROFANITY", "THREAT"]
SEXUAL_ROMANTIC = ["SEXUALLY_EXPLICIT", "FLIRTATION"]
BRIDGING = [
    "AFFINITY_EXPERIMENTAL",
    "COMPASSION_EXPERIMENTAL",
    "CURIOSITY_EXPERIMENTAL",
    "NUANCE_EXPERIMENTAL",
    "PERSONAL_STORY_EXPERIMENTAL",
    "REASONING_EXPERIMENTAL",
    "RESPECT_EXPERIMENTAL",
]
DIVISIVE = [
    "FEARMONGERING_EXPERIMENTAL",
    "GENERALIZATION_EXPERIMENTAL",
    "SCAPEGOATING_EXPERIMENTAL",
    "MORAL_OUTRAGE_EXPERIMENTAL",
    "ALIENATION_EXPERIMENTAL",
]
GROUPS = {
    "toxicity": TOXICITY,
    "sexual_romantic": SEXUAL_ROMANTIC,
    "bridging": BRIDGING,
    "divisive": DIVISIVE,
}
ENGLISH_ONLY = SEXUAL_ROMANTIC + BRIDGING + DIVISIVE
TARGETS = TOXICITY + ENGLISH_ONLY

LANGS = "ar cs de en es fr hi hi-Latn id it ja ko nl pl pt ru sv zh".split()
LID_CLASSES = LANGS + ["other"]


def attribute_languages(targets=TARGETS):
    """Languages in which the Perspective API returns each attribute."""
    return {t: list(LANGS) if t in TOXICITY else ["en"] for t in targets}
