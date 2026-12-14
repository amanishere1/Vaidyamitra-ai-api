"""
hinglish_synonyms.py — Everyday Hindi / Hinglish -> Classical Sanskrit & Clinical Term Mapper
=============================================================================================
Expands colloquial Indian OPD complaints (Hindi, Hinglish, and lay English phrases)
into standardized classical Sanskrit + clinical diagnostic terms prior to Hybrid Search
(Qdrant + BM25), without mutating the patient's entered complaint string.
"""

from __future__ import annotations

import re

# Phrase -> classical Sanskrit + clinical terms (ordered longest-first at match time)
HINGLISH_CLINICAL_MAP: dict[str, str] = {
    # ── Joint, Musculoskeletal & Ama ──────────────────────────────────────────
    "jodon mein dard": "Sandhishoola, Sarvaangashula, joint pain, polyarthralgia, Amavata",
    "jodon me dard": "Sandhishoola, Sarvaangashula, joint pain, polyarthralgia, Amavata",
    "jodo mein dard": "Sandhishoola, Sarvaangashula, joint pain, polyarthralgia, Amavata",
    "subah jodon mein jakdan": "Stabdhata, morning stiffness, Amavata",
    "jodon mein jakdan": "Stabdhata, morning stiffness, Amavata",
    "jodon me jakdan": "Stabdhata, morning stiffness, Amavata",
    "jodon mein sujan": "Sandhishotha, Shunata, joint swelling, periarticular swelling",
    "jodon me sujan": "Sandhishotha, Shunata, joint swelling, periarticular swelling",
    "jodon mein dard aur sujan": "Sandhishoola, Sandhishotha, Sarvaangashula, Amavata",
    "subah akadpan": "Stabdhata, early morning joint stiffness",
    "subah jakdan": "Stabdhata, early morning joint stiffness",
    "subah uthne par jakdan": "Stabdhata, prolonged early morning stiffness",
    "ungliyon mein dard": "Hasta Sandhishoola, symmetrical small joint pain",
    "ghutno mein dard": "Janu Sandhishoola, knee joint pain",
    "badan dard": "Angamarda, generalized aching body pain",
    "poore sharir mein dard": "Angamarda, Sarvaangashula",
    "sujan aur garmi": "Shotha, Ushnata, joint warmth inflammation",
    "kamar dard": "Katishoola, low backache",
    "haath pair sunn": "Karapada Suptata, peripheral numbness, neuropathy",
    "haath pairon mein jhunjhuni": "Karapada Chimchimayana, paresthesia tingling",
    "pairon mein jhunjhuni": "Pada Suptata, stocking numbness tingling",
    "talwon mein jalan": "Karapada Daha, burning soles",
    "pairo mein sujan": "Padashotha, pedal edema, Shotha",
    "pairon mein sujan": "Padashotha, pedal edema, Shotha",
    "pairo me sujan": "Padashotha, pedal edema, Shotha",

    # ── GI, Agni, Amlapitta, Gulma & Udara ────────────────────────────────────
    "pet mein jalan": "Urodaha, Vidagdha, epigastric heartburn burning, Amlapitta",
    "pet me jalan": "Urodaha, Vidagdha, epigastric heartburn burning, Amlapitta",
    "seene mein jalan": "Hritkantha Daha, Urodaha, retrosternal heartburn",
    "khatti dakar": "Amlodgara, Tikta-amlodgara, sour eructation, Amlapitta",
    "khatti dakare": "Amlodgara, sour eructation, acid regurgitation",
    "khatta pani": "Amlodgara, Hrillasa, sour waterbrash",
    "bhukh na lagna": "Agnimandya, Aruchi, anorexia, loss of appetite",
    "bhookh na lagna": "Agnimandya, Aruchi, anorexia, loss of appetite",
    "bhukh kam lagna": "Agnimandya, Aruchi, sluggish digestion anorexia",
    "bhookh kam lagna": "Agnimandya, Aruchi, sluggish digestion anorexia",
    "bhukh nahi lagti": "Agnimandya, Aruchi, loss of appetite",
    "khana nahi pachta": "Apaka, Avipaka, Agnimandya, indigestion",
    "jeebh par safed parat": "Samajihva, Samalepa, coated tongue, Ama",
    "pet phoolna": "Adhmana, Atopa, abdominal distension bloating, Udara",
    "pet mein pani": "Jalodara, Udakodara, ascites, shifting dullness",
    "pet mein pani bharna": "Jalodara, ascites fluid thrill",
    "pet mein gaanth": "Gulma, abdominal lump mass",
    "pet dard": "Udarashoola, abdominal pain colic",
    "ulti aana": "Chhardi, vomiting nausea",
    "ji machalna": "Hrillasa, nausea",
    "kabz": "Vibandha, Anaha, constipation",
    "dast": "Atisara, loose watery stools",
    "ulti mein khoon": "Urdhwaga Raktapitta, hematemesis",
    "latrine mein khoon": "Adhoga Raktapitta, melena, hematochezia",
    "kale rang ki latrine": "Adhoga Raktapitta, melena",

    # ── Respiratory (Kasa / Shwasa / Rajayakshma) ─────────────────────────────
    "saans phoolna": "Shwasa, dyspnea, shortness of breath",
    "saans fulna": "Shwasa, dyspnea, shortness of breath",
    "saans lene mein taklif": "Shwasa, Shwasakrichhrata, dyspnea",
    "saans mein seeti": "Tamaka Shwasa, wheezing, bronchospasm",
    "saans mein siti": "Tamaka Shwasa, wheezing, bronchospasm",
    "saans mai siti": "Tamaka Shwasa, wheezing",
    "lagatar khansi": "Kasa, chronic cough, Chirkala Kasa",
    "sukhi khansi": "Vataja Kasa, dry hacking cough",
    "khansi ke saath balgam": "Kaphaja Kasa, productive sputum cough",
    "khansi mein khoon": "Raktashtheeva, hemoptysis, blood in sputum, Rajayakshma",
    "balgam mein khoon": "Raktashtheeva, hemoptysis, Rajayakshma",
    "seene mein dard": "Parshwashoola, Hritshoola, pleuritic chest pain",
    "pasli mein dard": "Parshwashoola, pleuritic pain",
    "aawaz baithna": "Swarabheda, hoarseness of voice, Rajayakshma",
    "raat ko pasina": "Swedapravritti, night sweats, drenching sweats",
    "wajan kam hona": "Kshaya, Karshya, unexplained weight loss, Rajayakshma",
    "vajan kam hona": "Kshaya, Karshya, unexplained weight loss, Rajayakshma",

    # ── Fever, Hematologic & General (Jwara / Pandu) ──────────────────────────
    "tez bukhar": "Jwara, Santapa, high fever pyrexia",
    "halka bukhar": "Mandajwara, Jirnajwara, low grade fever malaise",
    "shaam ko bukhar": "evening rise of temperature, Rajayakshma, Vishama Jwara",
    "thand lagkar bukhar": "Sheeta-purvaka Vishama Jwara, fever with chills rigors",
    "bukhar utarna chadhna": "Vishama Jwara, intermittent fluctuating fever",
    "thakan": "Klama, Alasya, Daurbalya, severe fatigue malaise",
    "kamzori": "Daurbalya, Balakshaya, weakness",
    "susti": "Alasya, Gaurava, lethargy sluggishness",
    "sharir bhari lagna": "Gaurava, heavy sluggish body",
    "khoon ki kami": "Pandu Roga, Panduta, anemia low hemoglobin",
    "peela padna": "Panduta, Haridravarna, pallor paleness, Pandu",
    "aankhon mein peelapan": "Panduta, Harita Netra, pallor conjunctiva",
    "chakkar aana": "Bhrama, giddiness dizziness",
    "neend na aana": "Anidra, insomnia",
    "zyada pyaas": "Trishna, Pipasa, polydipsia excessive thirst",
    "bahut pyas lagna": "Trishna, Pipasa, polydipsia excessive thirst",
    "bechaini": "Arati, restlessness",
    "sir dard": "Shirashoola, headache",
    "aadhe sir mein dard": "Ardhavabhedaka, unilateral headache migraine",

    # ── Urinary & Metabolic (Prameha / Mutrakrichha) ──────────────────────────
    "baar baar peshab": "Prabhuta Mutrata, Bahumutrata, polyuria excessive urination, Prameha",
    "bar bar peshab": "Prabhuta Mutrata, polyuria, Prameha",
    "raat ko baar baar peshab": "Prabhuta Mutrata, nocturia, Prameha",
    "dhundhla peshab": "Avila Mutrata, turbid urination, Prameha",
    "meetha peshab": "Madhumeha, Ikshumeha, glycosuria",
    "sugar badhna": "Madhumeha, Prameha, hyperglycemia, HbA1c",
    "peshab mein jalan": "Mutradaha, Pittaja Mutrakrichha, dysuria burning micturition",
    "peshab me jalan": "Mutradaha, Pittaja Mutrakrichha, dysuria burning urination",
    "peshab ruk ruk kar": "Mutrakrichha, Mutrasanga, strangury dysuria",
    "peshab mein dard": "Mutrashoola, Vataja Mutrakrichha, painful micturition",
    "peshab mein khoon": "Raktamutra, hematuria",
    "peshab mein pathri": "Ashmari, urolithiasis renal stone colic",
    "kamar se neeche dard": "Vankshana Vedana, flank loin-to-groin pain",

    # ── Skin & Bleeding (Kushtha / Visarpa / Raktapitta) ──────────────────────
    "twacha mein khujli": "Kandu, pruritus itching, Kushtha",
    "khujli": "Kandu, pruritus itching",
    "dad": "Dadru, tinea ringworm dermatosis",
    "gol chakte": "Mandala, Dadru, annular erythematous plaques",
    "chamdi par lal daane": "Visarpa, Raga, erythematous skin rash blisters",
    "phaphole": "Sphota, Visarpa, painful blisters vesicles",
    "jalan wale phaphole": "Visarpa, Diptangaravakirnavat, burning erythematous blisters",
    "safed daag": "Shwitra, Kilasa, hypopigmented patches",
    "twacha sunn hona": "Suptata, anesthetic hypopigmented skin patch, Mahakushtha",
    "naak se khoon": "Nasa Raktapitta, epistaxis nasal bleeding",
    "masudo se khoon": "Dantamamsa Rakta, gingival bleeding",
    "mahavari mein zyada khoon": "Asrigdara, heavy menstrual bleeding menorrhagia",
    "mahavari rukna": "Anartava, amenorrhea missed period",
}

_SORTED_PHRASES = sorted(HINGLISH_CLINICAL_MAP.keys(), key=len, reverse=True)


def expand_hinglish_query(raw_text: str) -> tuple[str, list[dict[str, str]]]:
    """
    Detect colloquial Hindi/Hinglish phrases and append canonical Sanskrit/clinical synonyms
    without modifying the user's original displayed complaint text.

    Returns:
        (expanded_query_string, [{"phrase": ..., "expanded_to": ...}, ...])
    """
    text = (raw_text or "").strip()
    if not text:
        return "", []

    normalized = re.sub(r"\s+", " ", text.lower())
    expansions: list[str] = []
    matched_records: list[dict[str, str]] = []
    seen_targets: set[str] = set()

    for phrase in _SORTED_PHRASES:
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)
        if pattern.search(normalized):
            mapped = HINGLISH_CLINICAL_MAP[phrase]
            matched_records.append({"phrase": phrase, "expanded_to": mapped})
            for term in mapped.split(","):
                clean_term = term.strip()
                if clean_term and clean_term.lower() not in seen_targets:
                    seen_targets.add(clean_term.lower())
                    expansions.append(clean_term)

    if not expansions:
        return text, []

    expanded_query = f"{text} {' '.join(expansions)}".strip()
    return expanded_query, matched_records
