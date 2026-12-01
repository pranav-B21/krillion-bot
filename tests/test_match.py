from krillion.match import SheetMatcher

SHEET = {
    "String": ("plankton", 10),
    "Fret": ("schooler", 30),
    "Footboard": ("deepcut", 85),
    "F-hole": ("rare", 60),
    "Lipstick pickup": ("krillion", 100),
    "PUBG: Battlegrounds": ("plankton", 10),
    "PUBG 2.0 (Roblox)": ("deepcut", 85),
}
m = SheetMatcher(SHEET)


def tier(guess):
    hit = m.lookup(guess)
    return hit[1] if hit else None


def test_normalization_and_plurals():
    assert tier("strings") == "plankton"
    assert tier("the fret") == "schooler"
    assert tier("F hole") == "rare"


def test_small_typos_match():
    assert tier("Lipstik pickup") == "krillion"


def test_two_edits_on_short_words_do_not_match():
    assert tier("Fretboard") is None


def test_short_forms():
    assert tier("PUBG") == "plankton"
    assert tier("PUBG 2.0") == "deepcut"
    assert tier("Battle game (PUBG)") == "plankton"


def test_parenthetical_inside_sheet_answer_is_not_an_alias():
    assert tier("Roblox") is None


def test_made_up_answers_miss():
    assert tier("Quantum resonator") is None
    assert tier("") is None
