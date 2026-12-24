"""Pretrained image classification using torchvision ResNet-50 (ImageNet-1K)
with feature embedding extraction and transparent fallback when weights are unavailable.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from ai.config import VISION_MODEL_NAME

logger = logging.getLogger(__name__)

_VISION_MODEL = None
_VISION_TRANSFORMS = None
_VISION_CATEGORIES: List[str] = []
_VISION_LOAD_ERROR: Optional[str] = None
_VISION_ATTEMPTED = False

# Curated keyword taxonomy for mapping ImageNet-1K labels into broad ecological categories.
# ImageNet-1K is a general-purpose dataset (~400 animal classes + ~600 object classes),
# NOT a dedicated wildlife taxonomy model like BioCLIP or iNaturalist classifiers.
BIRD_KEYWORDS = {
    "robin", "jay", "magpie", "chickadee", "junco", "bunting", "finch", "sparrow", "bulbul",
    "ouzel", "water ouzel", "kite", "eagle", "vulture", "owl", "cock", "hen", "ostrich",
    "brambling", "goldfinch", "cardinal", "toucan", "macaw", "lorikeet", "parrot", "cockatoo",
    "coucal", "bee eater", "hornbill", "hummingbird", "jacamar", "kingfisher", "albatross",
    "crane", "stork", "heron", "flamingo", "spoonbill", "bittern", "egret", "pelican",
    "penguin", "duck", "drake", "goose", "swan", "quail", "partridge", "grouse", "ptarmigan",
    "peacock", "pheasant", "turkey", "bustard", "cuckoo", "woodpecker", "hawk", "falcon",
}

DOMESTIC_ANIMAL_KEYWORDS = {
    "dog", "retriever", "terrier", "shepherd", "poodle", "husky", "collie", "bulldog", "beagle",
    "spaniel", "hound", "pug", "chihuahua", "rottweiler", "doberman", "mastiff", "schnauzer",
    "setter", "pointer", "boxer", "dalmatian", "pomeranian", "malamute", "samoyed", "corgi",
    "dachshund", "whippet", "greyhound", "borzoi", "chow", "akita", "shih-tzu", "pekinese",
    "papillon", "maltese", "basenji", "dingo", "kelpie", "komondor", "kuvasz", "vizsla",
    "weimaraner", "basset", "bloodhound", "tabby", "persian cat", "siamese cat", "egyptian cat",
    "tiger cat", "horse", "sorrel", "pony", "stallion", "cow", "bull", "calf", "goat", "donkey",
    "mule", "rooster", "hen", "guinea pig", "angora", "lhasa", "dane", "bernard", "newfoundland",
    "pyrenees", "spitz", "pug", "affenpinscher", "leonberg", "schipperke", "briard", "bouvier",
}

WILDLIFE_KEYWORDS = {
    "deer", "elk", "ibex", "gazelle", "impala", "bison", "ox", "buffalo", "yak", "ram", "sheep",
    "antelope", "boar", "hog", "warthog", "pig", "bear", "wolf", "fox", "coyote", "jackal",
    "hyena", "wild dog", "dhole", "tiger", "lion", "leopard", "jaguar", "cheetah", "lynx",
    "cougar", "panther", "cat", "mongoose", "meerkat", "badger", "otter", "weasel", "mink",
    "skunk", "ferret", "raccoon", "panda", "elephant", "rhino", "hippo", "zebra", "giraffe",
    "monkey", "macaque", "baboon", "langur", "gibbon", "chimpanzee", "gorilla", "orangutan",
    "lemur", "sloth", "squirrel", "chipmunk", "marmot", "beaver", "hamster", "porcupine",
    "hare", "rabbit", "kangaroo", "koala", "wombat", "hedgehog", "bat", "armadillo", "echidna",
    "frog", "toad", "salamander", "newt", "axolotl", "turtle", "tortoise", "terrapin",
    "lizard", "iguana", "gecko", "chameleon", "skink", "komodo", "alligator", "crocodile",
    "snake", "cobra", "python", "viper", "boa", "mamba", "butterfly", "monarch", "admiral",
    "moth", "dragonfly", "damselfly", "beetle", "ladybug", "ant", "bee", "wasp", "grasshopper",
    "cricket", "mantis", "cockroach", "cicada", "spider", "scorpion", "centipede", "crab",
    "lobster", "snail", "slug", "shark", "ray", "salmon", "trout", "whale", "dolphin", "seal",
    "walrus", "starfish", "jellyfish", "coral", "fish", "eel", "hartebeest", "bighorn", "wapiti",
    "ram", "llama", "camel", "orang", "capuchin", "howler", "titi", "marmoset", "indri", "patas",
}

FLORA_HABITAT_KEYWORDS = {
    "mushroom", "fungus", "agaric", "bolete", "coral fungus", "earthstar", "daisy", "flower",
    "sunflower", "orchid", "lily", "acorn", "pine", "tree", "forest", "valley",
    "cliff", "lake", "river", "seashore", "coral reef", "alp", "volcano", "geyser", "corn",
    "rapeseed", "artichoke", "cardoon", "buckeye", "hip", "ear", "hay",
}


def _matches_any(lower_label: str, keywords: set) -> bool:
    return any(re.search(rf"\b{re.escape(kw)}\b", lower_label) for kw in keywords)


def _categorize_imagenet_label(label: str) -> str:
    lower = label.lower()
    if _matches_any(lower, BIRD_KEYWORDS):
        return "bird"
    if _matches_any(lower, DOMESTIC_ANIMAL_KEYWORDS):
        return "domestic_animal"
    if _matches_any(lower, WILDLIFE_KEYWORDS):
        return "wildlife"
    if _matches_any(lower, FLORA_HABITAT_KEYWORDS):
        return "habitat_flora"
    return "non_wildlife_or_object"


def _group_label(category: str) -> str:
    return {
        "bird": "Bird",
        "wildlife": "Wild Animal",
        "domestic_animal": "Domestic Animal",
        "habitat_flora": "Habitat / Flora",
        "non_wildlife_or_object": "Non-Animal Object",
    }.get(category, "Unknown")


def _try_load_vision() -> Tuple[Any, Any, List[str], Optional[str]]:
    global _VISION_MODEL, _VISION_TRANSFORMS, _VISION_CATEGORIES, _VISION_LOAD_ERROR, _VISION_ATTEMPTED
    if _VISION_ATTEMPTED:
        return _VISION_MODEL, _VISION_TRANSFORMS, _VISION_CATEGORIES, _VISION_LOAD_ERROR

    _VISION_ATTEMPTED = True
    try:
        import torchvision.models as models

        logger.info("Loading pretrained vision model: %s", VISION_MODEL_NAME)
        if VISION_MODEL_NAME.lower() == "mobilenet_v3_large":
            weights = models.MobileNet_V3_Large_Weights.DEFAULT
            model = models.mobilenet_v3_large(weights=weights)
        else:
            weights = models.ResNet50_Weights.DEFAULT
            model = models.resnet50(weights=weights)

        model.eval()
        _VISION_MODEL = model
        _VISION_TRANSFORMS = weights.transforms()
        _VISION_CATEGORIES = list(weights.meta.get("categories", []))
        _VISION_LOAD_ERROR = None
    except Exception as exc:
        _VISION_LOAD_ERROR = str(exc)
        logger.warning("Could not load pretrained vision model (%s): %s", VISION_MODEL_NAME, exc)
        _VISION_MODEL = None
        _VISION_TRANSFORMS = None
        _VISION_CATEGORIES = []

    return _VISION_MODEL, _VISION_TRANSFORMS, _VISION_CATEGORIES, _VISION_LOAD_ERROR


def get_vision_model_status() -> Dict[str, Any]:
    return {
        "model_name": VISION_MODEL_NAME,
        "loaded": _VISION_MODEL is not None,
        "attempted": _VISION_ATTEMPTED,
        "num_classes": len(_VISION_CATEGORIES),
        "load_error": _VISION_LOAD_ERROR,
    }


def classify_image(
    pil_image: Image.Image,
    fallback_feature_vector: List[float],
) -> Dict[str, Any]:
    """Run pretrained torchvision model to predict top-5 categories and extract a compact embedding."""
    model, transforms, categories, err = _try_load_vision()

    if model is not None and transforms is not None:
        try:
            import torch

            tensor = transforms(pil_image).unsqueeze(0)
            embedding_list: Optional[List[float]] = None

            # Hook penultimate pooling layer for compact visual similarity vector
            hook_out: Dict[str, Any] = {}

            def _hook(_mod, _inp, out):
                hook_out["feat"] = out.detach().cpu().numpy().flatten()

            handle = None
            if hasattr(model, "avgpool"):
                handle = model.avgpool.register_forward_hook(_hook)

            with torch.inference_mode():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

            if handle is not None:
                handle.remove()

            if "feat" in hook_out:
                # L2-normalize and downsample to 64 dims via deterministic bin pooling for compact SQLite storage
                raw_feat = hook_out["feat"].astype(np.float32)
                norm = np.linalg.norm(raw_feat) + 1e-8
                raw_feat = raw_feat / norm
                chunks = np.array_split(raw_feat, 64)
                embedding_list = [round(float(np.mean(c)), 5) for c in chunks]

            top_indices = np.argsort(probs)[::-1][:5]
            top_preds: List[Dict[str, Any]] = []
            for idx in top_indices:
                label = categories[int(idx)] if int(idx) < len(categories) else f"class_{idx}"
                score = round(float(probs[idx]), 4)
                cat = _categorize_imagenet_label(label)
                top_preds.append({"label": label, "confidence": score, "category": cat})

            best = top_preds[0]
            animal_cats = ("bird", "wildlife", "domestic_animal")
            wildlife_prob = round(
                float(sum(p["confidence"] for p in top_preds if p["category"] in animal_cats)),
                4,
            )
            best_animal_pred = next((p for p in top_preds if p["category"] in animal_cats), None)
            if best["category"] in animal_cats:
                detected_animal = best["label"]
                detected_animal_conf = best["confidence"]
            elif best_animal_pred and best_animal_pred["confidence"] >= 0.12:
                detected_animal = best_animal_pred["label"]
                detected_animal_conf = best_animal_pred["confidence"]
            else:
                detected_animal = None
                detected_animal_conf = 0.0

            return {
                "predicted_label": best["label"],
                "category": best["category"],
                "animal_group": _group_label(best["category"]),
                "detected_animal": detected_animal,
                "detected_animal_confidence": detected_animal_conf,
                "confidence": best["confidence"],
                "wildlife_probability": wildlife_prob,
                "top_predictions": top_preds,
                "embedding_vector": embedding_list if embedding_list else fallback_feature_vector,
                "model_used": f"Torchvision {VISION_MODEL_NAME.upper()} (ImageNet-1K)",
                "model_status": "pretrained_loaded",
                "is_fallback": False,
                "limitation_note": (
                    "ImageNet-1K covers ~400 general animal classes (birds, wildlife, and domestic breeds) "
                    "and is NOT a fine-tuned endemic camera-trap classifier (such as BioCLIP/iNaturalist). "
                    "Verify rare or endemic fauna with domain specialists."
                ),
            }
        except Exception as exc:
            logger.exception("Vision inference failed: %s", exc)
            err = f"Inference error: {exc}"

    return {
        "predicted_label": "Unclassified Visual Observation (Pretrained Model Offline)",
        "category": "unknown",
        "animal_group": "Unknown",
        "detected_animal": None,
        "detected_animal_confidence": 0.0,
        "confidence": 0.22,
        "wildlife_probability": 0.0,
        "top_predictions": [],
        "embedding_vector": fallback_feature_vector,
        "model_used": "OpenCV Visual Descriptor Extractor (Fallback — No Pretrained Weights)",
        "model_status": "fallback_features_only",
        "is_fallback": True,
        "limitation_note": (
            f"Pretrained vision model ({VISION_MODEL_NAME}) is unavailable ({err or 'offline/not installed'}). "
            "Only OpenCV image quality and color/edge descriptors were extracted; species classification was NOT performed."
        ),
    }

