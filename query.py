"""Conservative parsing of a search box query into exact filters plus the text left for semantic search (handoff §9).

Recognised, and removed from the semantic text:
  "quoted words"       must appear in the photo's recognised text or its file path (exact, case-insensitive)
  known person names   the photo shows that person (several names: all of them)
  2018, June 2018      taken in that year / month
  in/at/near/from Paris   taken there (a known city, region or country of the GPS position; also the name alone).
                       Place names include ordinary words ('Nice', 'Mobile'): hence the preposition.
Small linking words left dangling next to a recognised part ('in', 'at', 'with', 'and', ...) are dropped. Anything
not recognised stays semantic, so a name that is not in the catalog is still searched for visually.
"""
import calendar
import re
from dataclasses import dataclass, field

MONTHS = {name.casefold(): i for i in range(1, 13)
          for name in (calendar.month_name[i], calendar.month_abbr[i])}
LINKS = {"in", "at", "on", "from", "during", "with", "and", "&", "of", "near", "by", "taken", "photos", "photo",
         "pictures", "picture", "showing", "the"}
YEAR = re.compile(r"\b(?:(?P<month>[A-Za-z]{3,9})\.?\s+)?(?P<year>(?:18|19|20)\d\d)\b")


@dataclass
class Parsed:
    semantic: str = ""
    people: list = field(default_factory=list)        # group keys (faces.Group.key)
    date_from: str = ""
    date_to: str = ""
    place: tuple = ()
    phrases: list = field(default_factory=list)
    recognised: list = field(default_factory=list)    # (kind, text) shown to the user


def _whole(text: str, phrase: str, prefix: str = "") -> re.Pattern:
    return re.compile(r"(?<!\w)" + prefix + re.escape(phrase) + r"(?!\w)", re.IGNORECASE)


def parse(text: str, people: dict | None = None, places: dict | None = None) -> Parsed:
    """people: name -> group key; places: name -> place tuple (cc[, region[, city]]). Matching ignores case."""
    out, rest = Parsed(), " " + text + " "
    for match in re.finditer(r'"([^"]+)"', rest):
        if phrase := match.group(1).strip():
            out.phrases.append(phrase)
            out.recognised.append(("text", f"“{phrase}”"))
    rest = re.sub(r'"[^"]*"?', " ", rest)

    def take(names: dict, kind: str, prefix: str = ""):
        nonlocal rest
        found = []
        for name in sorted(names, key=len, reverse=True):         # 'Mary Ann' before 'Ann'
            pattern = _whole(rest, name, prefix if rest.strip().casefold() != name.casefold() else "")
            if pattern.search(rest):
                rest = pattern.sub(" ", rest)
                found.append(names[name])
                out.recognised.append((kind, name))
        return found
    out.people = list(dict.fromkeys(take(people or {}, "person")))
    places_found = take(places or {}, "place", r"(?:in|at|near|from)\s+")
    if places_found:
        out.place = max(places_found, key=len)                      # the most specific one

    if match := YEAR.search(rest):
        year, month = int(match.group("year")), MONTHS.get((match.group("month") or "").casefold())
        if month:
            last = calendar.monthrange(year, month)[1]
            out.date_from, out.date_to = f"{year}-{month:02d}-01", f"{year}-{month:02d}-{last}"
            out.recognised.append(("date", f"{calendar.month_name[month]} {year}"))
        else:
            out.date_from, out.date_to = f"{year}-01-01", f"{year}-12-31"
            out.recognised.append(("date", str(year)))
        rest = rest[:match.start()] + " " + rest[match.end():] if month else \
            rest[:match.start("year")] + " " + rest[match.end("year"):]

    words = rest.split()
    if out.recognised:                                              # trim links stranded by what was taken out
        while words and words[-1].casefold() in LINKS:
            words.pop()
        while words and words[0].casefold() in LINKS:
            words.pop(0)
        words = [w for i, w in enumerate(words)
                 if not (w.casefold() in {"and", "&", "with"} and (i + 1 == len(words) or i == 0))]
    out.semantic = " ".join(words)
    return out
