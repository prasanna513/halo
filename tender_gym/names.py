"""Name pools. Every pool is split in two by a fixed rule: training worlds draw from one half, test worlds from the other,
so a test world's country, places, firms and people never appear in training."""
from __future__ import annotations

COUNTRIES = ["Verran", "Calderia", "Estmere", "Valdoria", "Kestria", "Solvene", "Arvonia", "Lunesse", "Corvia", "Dramont",
             "Halvia", "Pellan", "Rosmere", "Tiernan", "Ulmark", "Wenlow", "Brisane", "Ostrava Vale", "Merrin", "Fallowmark",
             "Carrick Isles", "Selvane", "Tormund", "Avelle"]
AGENCY_FORMS = ["{c} Public Works Agency", "{c} National Procurement Office", "{c} Infrastructure Authority",
                "{c} Public Contracts Agency", "{c} Office of Public Works"]

PLACE_PRE = ["Ash", "Bram", "Calder", "Dun", "Ell", "Fern", "Glen", "Hal", "Ivy", "Kel", "Lark", "Marl", "Nor", "Oak", "Pen",
             "Quill", "Ros", "Stan", "Tarn", "Ul", "Vel", "Wex", "Yarn", "Ard", "Bel", "Cor", "Dray", "Fal", "Gar", "Hol",
             "Kirk", "Lin", "Mor", "Ost", "Pell", "Rav", "Sel", "Thorn", "Wil", "Brack", "Cress", "Dove", "Elm", "Frost",
             "Gold", "Heath", "Iron", "Kings"]
PLACE_SUF = ["ford", "wick", "moor", "vale", "mere", "by", "ham", "ton", "field", "stead", "brook", "holm", "dale", "more",
             "well", "haven", "gate", "march", "ridge", "burn"]
STREETS = ["Mill", "Station", "Church", "Market", "Quarry", "River", "Hill", "Bridge", "Park", "Old Mill", "Canal", "Kiln",
           "Forge", "Granary", "Orchard", "Tannery"]

FIRST = ["Ada", "Aled", "Anouk", "Bram", "Carys", "Dario", "Edda", "Elin", "Felix", "Greta", "Hana", "Idris", "Ines", "Jonas",
         "Kaja", "Lena", "Luca", "Mara", "Mateo", "Nadia", "Nils", "Oona", "Otto", "Petra", "Quentin", "Rhea", "Rosa", "Sami",
         "Saskia", "Teo", "Tilda", "Ugo", "Vera", "Wes", "Yara", "Zane", "Alba", "Bjorn", "Cleo", "Dev", "Esme", "Finn",
         "Gwen", "Hugo", "Iris", "Jude", "Kit", "Lior", "Mila", "Noor", "Owen", "Pia", "Rafe", "Sian", "Tomas", "Una",
         "Viggo", "Willa", "Xavi", "Yusuf", "Arlo", "Bea", "Cian", "Dora", "Emil", "Fia", "Gus", "Hedda", "Ivo", "Juno",
         "Kai", "Liv", "Marek", "Nell", "Olek", "Pavla", "Ruben", "Sol", "Thea", "Uma", "Vito", "Wren", "Yann", "Zora"]
SURNAMES = ["Achebe", "Albrecht", "Arden", "Barlow", "Becker", "Brennan", "Calloway", "Castell", "Corrigan", "Dahl", "Delaney",
            "Dorsey", "Eklund", "Fenwick", "Fontaine", "Garrow", "Grady", "Halloran", "Hartley", "Holm", "Imrie", "Jarvis",
            "Kessel", "Kowal", "Lambert", "Lindqvist", "Lombardi", "Marr", "Maddox", "Moreau", "Nolan", "Novak", "Oakes",
            "Orlov", "Pagett", "Pryce", "Quayle", "Rasmussen", "Reyes", "Rowan", "Sauer", "Sato", "Strand", "Tallis",
            "Tremblay", "Ulloa", "Varga", "Vance", "Walsh", "Weber", "Yilmaz", "Zielinski", "Abbott", "Baird", "Cormac",
            "Duval", "Ebert", "Farrow", "Gilchrist", "Hagen", "Ingram", "Jensen", "Keane", "Larsen", "Mercer", "Nash",
            "Ortega", "Pike", "Quinlan", "Riordan", "Sorensen", "Thorne", "Underhill", "Voss", "Whitlock", "Yates",
            "Aldous", "Brandt", "Crane", "Devlin", "Engel", "Finch", "Galloway", "Hurst", "Ivers", "Joyce", "Kerr", "Lowell",
            "Munro", "Neville", "Osgood", "Penrose", "Rook", "Stirling", "Tovey", "Upton", "Vickers", "Wylde"]
STEM_SUF = ["stone", "line", "gate", "field", "ridge", "point", "way", "crest", "bridge", "mark", "well", "haven", "side", "wood"]

KIND_FORMS = {
    "road works": ["Paving", "Roadworks", "Civil", "Surfacing", "Asphalt"],
    "building works": ["Builders", "Construction", "Building Co.", "Contractors"],
    "water works": ["Pipeworks", "Hydro", "Water Services", "Pumping"],
    "facilities services": ["Facility Services", "Maintenance", "Property Services", "Cleaning"],
    "electrical works": ["Electrical", "Power Services", "Electrics", "Lighting"],
}
WRITER_FORMS = ["Tender Services", "Bid Partners", "Proposal House", "Tender Desk"]


def half(pool: list, split: str) -> list:
    """Training worlds take items at even positions, test worlds at odd ones."""
    return [x for i, x in enumerate(pool) if (i % 2 == 0) == (split == "train")]
