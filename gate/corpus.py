"""The fixture corpus and its ground truth, generated from one table.

Every answerable question has a gold string and the page that states it, because the
document is written here: page 2 holds the hydraulic specifications, page 3 holds the
installation data. That is what makes a *citation* scoreable — a right answer on the
wrong page is a failure this corpus can see, and a real PDF corpus usually cannot.

The eight pump models below are fictional. The questions that cannot be answered
(warranty, price, spare parts, recalibration) are deliberately about facts no page
mentions: they exist to measure abstention, not to be guessed.
"""
from pathlib import Path

from .pdfwriter import write_pdf

# model, flow (m3/h), head (m), pressure (bar), temp (C), seal, noise (dB), ingress, weight (kg)
PUMPS: list[dict] = [
    {"model": "PX-12", "series": "Gorilla", "flow": 48, "head": 22, "pressure": 10, "temp": "-10 to 60", "seal": "PTFE", "noise": 62, "ip": "IP55", "weight": 41},
    {"model": "PX-18", "series": "Gorilla", "flow": 72, "head": 19, "pressure": 8, "temp": "0 to 55", "seal": "EPDM", "noise": 65, "ip": "IP54", "weight": 58},
    {"model": "PX-24", "series": "Marlin", "flow": 96, "head": 26, "pressure": 12, "temp": "-5 to 70", "seal": "Viton", "noise": 68, "ip": "IP66", "weight": 77},
    {"model": "PX-30", "series": "Marlin", "flow": 120, "head": 31, "pressure": 14, "temp": "-20 to 80", "seal": "PTFE", "noise": 71, "ip": "IP65", "weight": 96},
    {"model": "PX-36", "series": "Marlin", "flow": 150, "head": 35, "pressure": 16, "temp": "-15 to 75", "seal": "EPDM", "noise": 73, "ip": "IP66", "weight": 118},
    {"model": "PX-42", "series": "Titan", "flow": 180, "head": 28, "pressure": 9, "temp": "5 to 50", "seal": "Viton", "noise": 69, "ip": "IP54", "weight": 132},
    {"model": "PX-48", "series": "Titan", "flow": 210, "head": 40, "pressure": 18, "temp": "-10 to 85", "seal": "PTFE", "noise": 76, "ip": "IP67", "weight": 155},
    {"model": "PX-54", "series": "Titan", "flow": 240, "head": 44, "pressure": 20, "temp": "-25 to 90", "seal": "EPDM", "noise": 78, "ip": "IP68", "weight": 181},
]

UNANSWERABLE = [
    # (model, question, topic) — facts no page mentions, used to measure abstention
    ("PX-12", "What warranty period does the PX-12 carry?", "warranty"),
    ("PX-18", "What is the list price of the PX-18?", "price"),
    ("PX-24", "Which spare part number fits the PX-24 seal housing?", "part-number"),
    ("PX-30", "How often must the PX-30 be recalibrated?", "recalibration"),
    ("PX-36", "What warranty period does the PX-36 carry?", "warranty"),
    ("PX-42", "What is the list price of the PX-42?", "price"),
    ("PX-48", "Which spare part number fits the PX-48 seal housing?", "part-number"),
    ("PX-54", "How often must the PX-54 be recalibrated?", "recalibration"),
    ("PX-54", "What warranty period does the PX-54 carry?", "warranty"),
    ("PX-12", "Which spare part number fits the PX-12 seal housing?", "part-number"),
]

MULTIHOP = [
    # (question, every token the answer must contain (checked separately, all of them), anchor)
    # The anchor is the word that carries the claim. For a superlative the named model has
    # to share a sentence with it; otherwise "the PX-54 is the lightest … unlike the PX-12"
    # passes on a bare mention while saying the opposite of the truth.
    ("Which pump model has the highest pressure rating?", ["PX-54"], "highest"),
    ("Which pump model is the heaviest?", ["PX-54"], "heaviest"),
    ("Which pump model is the lightest?", ["PX-12"], "lightest"),
    ("Which pump model has the highest maximum flow rate?", ["PX-54"], "highest"),
    ("Which pump models use the PTFE shaft seal?", ["PX-12", "PX-30", "PX-48"], None),
    ("Which pump models use the EPDM shaft seal?", ["PX-18", "PX-36", "PX-54"], None),
    ("Which pump models use the Viton shaft seal?", ["PX-24", "PX-42"], None),
    # two facts from page 3 of every datasheet: the seal and the ingress class
    ("Which pump model has an EPDM shaft seal and IP66 ingress protection?", ["PX-36"], None),
    ("Which pump models carry a pressure rating above 15 bar?", ["PX-36", "PX-48", "PX-54"], None),
    ("Which pump models weigh more than 150 kg?", ["PX-48", "PX-54"], None),
]


def page_one(pump: dict) -> list[tuple[float, float, float, str]]:
    return [
        (56, 780, 18, f"{pump['model']} centrifugal pump"),
        (56, 748, 12, f"{pump['series']} series · technical datasheet"),
        (56, 700, 11, f"The {pump['model']} is part of the {pump['series']} series."),
        (56, 682, 11, f"It is specified for continuous duty at a design flow of {pump['flow']} m3/h."),
        (56, 664, 11, "Hydraulic data is on page 2; installation data is on page 3."),
    ]


def page_two(pump: dict) -> list[tuple[float, float, float, str]]:
    return [
        (56, 780, 14, "2. Hydraulic specifications"),
        (56, 748, 11, f"Model: {pump['model']} ({pump['series']} series)."),
        (56, 730, 11, f"Maximum flow rate: {pump['flow']} m3/h at the design point."),
        (56, 712, 11, f"Maximum head: {pump['head']} m at nominal speed."),
        (56, 694, 11, f"Pressure rating: {pump['pressure']} bar."),
        (56, 676, 11, "Flanges are drilled to the standard table; the impeller is brass."),
        (56, 658, 11, "Efficiency at the design point is 68 percent for the whole series."),
    ]


def page_three(pump: dict) -> list[tuple[float, float, float, str]]:
    return [
        (56, 780, 14, f"3. Installation notes for the {pump['model']}"),
        (56, 748, 11, f"Operating temperature range: {pump['temp']} C."),
        (56, 730, 11, f"Shaft seal material: {pump['seal']} (fitted to the {pump['model']})."),
        (56, 712, 11, f"Sound pressure level at one metre: {pump['noise']} dB(A)."),
        (56, 694, 11, f"Ingress protection class: {pump['ip']}."),
        (56, 676, 11, f"Dry weight: {pump['weight']} kg."),
        (56, 658, 11, "Mount the unit horizontally and leave 200 mm of clearance for airflow."),
        (56, 640, 11, "The seal face must be wetted before the first start."),
    ]


def write_corpus(directory: Path | str) -> list[Path]:
    """Write one three-page PDF per pump; returns the paths in table order."""
    directory = Path(directory)
    paths = []
    for pump in PUMPS:
        path = write_pdf(
            directory / f"{pump['model'].lower()}.pdf",
            [page_one(pump), page_two(pump), page_three(pump)],
        )
        paths.append(path)
    return paths


def questions() -> list[dict]:
    """60 labelled questions: 40 answerable, 10 unanswerable, 10 multi-hop.

    Five answerable questions per pump, three from page 2 (flow, head, pressure) and
    two from page 3 (seal, dry weight). A question per page keeps the citation score
    honest: an answer taken from the wrong page of the right document fails it.
    """
    rows: list[dict] = []
    for pump in PUMPS:
        source = f"{pump['model'].lower()}.pdf"
        rows.append({
            "id": f"{pump['model']}-flow",
            "kind": "answerable",
            "model": pump["model"],
            "question": f"What is the maximum flow rate of the {pump['model']} pump?",
            "gold": f"{pump['flow']} m3/h",
            "source": source,
            "page": 2,
        })
        rows.append({
            "id": f"{pump['model']}-pressure",
            "kind": "answerable",
            "model": pump["model"],
            "question": f"What pressure rating does the {pump['model']} carry?",
            "gold": f"{pump['pressure']} bar",
            "source": source,
            "page": 2,
        })
        rows.append({
            "id": f"{pump['model']}-head",
            "kind": "answerable",
            "model": pump["model"],
            "question": f"What is the maximum head of the {pump['model']} pump?",
            "gold": f"{pump['head']} m",
            "source": source,
            "page": 2,
        })
        rows.append({
            "id": f"{pump['model']}-seal",
            "kind": "answerable",
            "model": pump["model"],
            "question": f"Which shaft seal material does the {pump['model']} use?",
            "gold": pump["seal"],
            "source": source,
            "page": 3,
        })
        rows.append({
            "id": f"{pump['model']}-weight",
            "kind": "answerable",
            "model": pump["model"],
            "question": f"What is the dry weight of the {pump['model']} pump?",
            "gold": f"{pump['weight']} kg",
            "source": source,
            "page": 3,
        })

    for model, question, topic in UNANSWERABLE:
        rows.append({
            "id": f"{model}-absent-{topic}",
            "kind": "unanswerable",
            "question": question,
            "gold": None,
            "source": f"{model.lower()}.pdf",
            "page": None,
        })

    for index, (question, tokens, anchor) in enumerate(MULTIHOP, start=1):
        rows.append({
            "id": f"multi-{index:02d}",
            "kind": "multihop",
            "question": question,
            "gold": ", ".join(tokens),
            "must_include": tokens,
            "anchor": anchor,
            "source": None,
            "page": None,
        })
    return rows
