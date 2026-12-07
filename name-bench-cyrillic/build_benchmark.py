#!/usr/bin/env python3
"""Build a deterministic-ID-verified Cyrillic / Russian-Ukrainian-CIS Entity Resolution Benchmark.

All entity pairs are extracted verbatim from public OpenSanctions bulk FtM JSON
datasets (ua_nsdc_sanctions, ua_war_sanctions, us_ofac_sdn, eu_fsf,
gb_fcdo_sanctions, ru_cbr_banks). Zero synthetic or LLM-generated names are used.

Ground-truth labeling is strictly deterministic via official government identifiers:
  - Positive (is_match=true): both names belong to the SAME verified government ID
    (Russian INN, Russian OGRN, Ukrainian EDRPOU, or Vessel IMO) and canonical entity.
  - Negative (is_match=false): the two names belong to DIFFERENT canonical entities
    with strictly DISJOINT government ID sets (and for Person pairs, both entities
    have known, strictly DISJOINT birth dates).

Output format conforms 100% to opensanctions/nomenklatura/contrib/name_bench/cases.csv
(v1 schema, CRLF line endings).
"""

from __future__ import annotations

import collections
import csv
import glob
import json
import random
import re
import unicodedata
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path

DATA_DIR = Path("/tmp/ukraine-ml/name-bench-cyrillic/data")
OUT_DIR = Path("/tmp/ukraine-ml/name-bench-cyrillic")
CASE_GROUP = "cyrillic_cis"
RNG = random.Random(20261206)

# Exact balanced 400-pair target: 200 positive + 200 negative
TARGETS = {
    # Positives (200)
    "cyrillic-latin-person": 40,
    "ukrainian-russian-variant": 37,
    "patronymic-omission": 30,
    "legal-form-swap": 37,
    "homoglyph-corruption": 28,
    "acronym-alias": 25,
    "vessel-cyrillic-latin": 3,
    # Negatives (200)
    "same-surname-diff-patronymic": 45,
    "similar-translit-person": 45,
    "numbered-plant-or-branch": 35,
    "near-homonymous-org": 45,
    "parent-vs-distinct-subsidiary": 20,
    "vessel-near-name": 10,
}

HOMOGLYPH_CYR = set("АаВвСсЕеНнІіЈјКкМмОоРрЅѕТтХхУу")
HOMOGLYPH_LAT = set("AaBbCcEeHhIiJjKkMmOoPpSsTtXxYy")

CYR_PATRONYMIC_RE = re.compile(
    r"(ович|евич|ёвич|євич|іч|ич|овна|евна|ёвна|євна|івна|ївна)$", re.I
)
LAT_PATRONYMIC_RE = re.compile(
    r"(ovich|evich|yevich|iovich|ovych|evych|ych|ovna|evna|yevna|ivna|yivna|ovitj|evitj|avich|auna)$",
    re.I,
)

# Reject non-EN/RU/UA EU Official Journal translations (French, Irish, Hungarian, Czech, German, Polish, Spanish, etc.)
NON_EN_RU_UA_CHARS = set("éèêëàâçôûùîïöüäőűčšžřěůłńśźżćğşãõñáíóúýðþÉÈÊËÀÂÇÔÛÙÎÏÖÜÄŐŰČŠŽŘĚŮŁŃŚŹŻĆĞŞÃÕÑÁÍÓÚÝ")
NON_EN_RU_UA_WORDS_RE = re.compile(
    r"\b(cuideachta|dhliteanas|teoranta|szovetsegi|allami|vallalat|societe|sociedad|anonima|"
    r"aktiengesellschaft|gesellschaft|spolka|akcyjna|spolecnost|osakeyhtio|vennootschap|"
    r"aktiebolag|aksjeselskap|selskab|korlatolt|felelossegu|reszvenytarsasag|akciova|"
    r"druzba|delniska|akciju|sabiedriba|uznemums|aktsiaselts|osauhing|komanditni|otevrena|"
    r"kovarna|valcovna|planta|mecanica|zavod\s+pre|tarsasag|részvénytársaság)\b",
    re.I,
)

RU_LEGAL_RE = re.compile(
    r"\b(ооо|пао|оао|зао|ао|тов|ат|прат|пат|фгуп|гуп|фку|фгбу|ано|нпо|кб|акб|"
    r"общество с ограниченной ответственностью|"
    r"товариство з обмеженою відповідальністю|"
    r"акционерное общество|акціонерне товариство|"
    r"публичное акционерное общество|публічне акціонерне товариство|"
    r"открытое акционерное общество|відкрите акціонерне товариство|"
    r"закрытое акционерное общество|закрите акціонерне товариство|"
    r"федеральное государственное унитарное предприятие)\b",
    re.I,
)
EN_LEGAL_RE = re.compile(
    r"\b(llc|pjsc|ojsc|cjsc|jsc|ltd|limited|inc|corp|fsue|sue|tov|ooo|pao|oao|zao|ao|"
    r"limited liability company|"
    r"public joint[- ]stock company|"
    r"open joint[- ]stock company|"
    r"closed joint[- ]stock company|"
    r"joint[- ]stock company|"
    r"federal state unitary enterprise)\b",
    re.I,
)


def has_cyr(s: str) -> bool:
    return any("\u0400" <= c <= "\u04ff" for c in s)


def has_lat(s: str) -> bool:
    return any(("A" <= c <= "Z") or ("a" <= c <= "z") for c in s)


def has_ukr_only(s: str) -> bool:
    return any(c in "іїєґІЇЄҐ" for c in s)


def has_rus_only(s: str) -> bool:
    return any(c in "ыэъёЫЭЪЁ" for c in s)


def cyr_count(s: str) -> int:
    return sum(1 for c in s if "\u0400" <= c <= "\u04ff")


def lat_count(s: str) -> int:
    return sum(1 for c in s if ("A" <= c <= "Z") or ("a" <= c <= "z"))


def has_non_lat_cyr_letters(s: str) -> bool:
    for c in s:
        if c.isalpha():
            if not (("\u0400" <= c <= "\u04ff") or ("A" <= c <= "Z") or ("a" <= c <= "z")):
                return True
    return False


def norm_trivial(s: str) -> str:
    return re.sub(r"[\W_]+", "", s.lower())


def clean_name(s: str) -> bool:
    """Reject malformed, concatenated, truncated, or non-EN/RU/UA translated strings."""
    s = s.strip()
    if not s or len(s) < 3 or len(s) > 105:
        return False
    if any(ch in s for ch in ("\n", "\r", "\t", ";", "|", "\\")):
        return False
    if s[0].islower() and len(s) > 15:
        return False
    if s.count("(") != s.count(")"):
        return False
    if any(c in NON_EN_RU_UA_CHARS for c in s):
        return False
    if NON_EN_RU_UA_WORDS_RE.search(s):
        return False
    if has_non_lat_cyr_letters(s):
        return False
    if any(unicodedata.category(c) in ("Cc", "Cf") for c in s):
        return False
    if re.search(r"\b(formerly|f\.?k\.?a\.?|a\.?k\.?a\.?|also known|renamed|ex-|before\s*-|branch\s+of|\bbranch\b)\b", s, re.I):
        return False
    return True


def is_mixed_script_token(tok: str) -> tuple[bool, str]:
    cc, lc = cyr_count(tok), lat_count(tok)
    if cc > 0 and lc > 0 and len(tok) >= 3:
        if lc > cc:
            cyr_chars = {c for c in tok if "\u0400" <= c <= "\u04ff"}
            if cyr_chars <= HOMOGLYPH_CYR:
                return True, "cyr-in-lat"
        else:
            lat_chars = {c for c in tok if ("A" <= c <= "Z") or ("a" <= c <= "z")}
            if lat_chars <= HOMOGLYPH_LAT:
                return True, "lat-in-cyr"
    return False, ""


def has_homoglyph_corruption(s: str) -> tuple[bool, str, str]:
    for tok in re.findall(r"\w+", s):
        ok, direction = is_mixed_script_token(tok)
        if ok:
            return True, direction, tok
    return False, "", ""


def strip_legal(s: str) -> str:
    s2 = RU_LEGAL_RE.sub(" ", s)
    s2 = EN_LEGAL_RE.sub(" ", s2)
    s2 = re.sub(r'["«»„“”\'().,\-–—]+', " ", s2)
    return re.sub(r"\s+", " ", s2).strip()


def simple_cyr_to_lat(s: str) -> str:
    table = {
        "а": "a", "б": "b", "в": "v", "г": "g", "ґ": "g", "д": "d", "е": "e", "ё": "e",
        "є": "ye", "ж": "zh", "з": "z", "и": "i", "і": "i", "ї": "yi", "й": "y", "к": "k",
        "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
        "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
        "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    }
    return "".join(table.get(c, c) for c in s.lower())


def sim_translit(a: str, b: str) -> float:
    return SequenceMatcher(None, simple_cyr_to_lat(a), simple_cyr_to_lat(b)).ratio()


@dataclass
class BenchRow:
    case_group: str
    schema: str
    name1: str
    name2: str
    is_match: bool
    quality: str
    category: str
    notes: str
    provenance: dict


def load_entities() -> tuple[dict[str, dict], dict[str, dict]]:
    entities: dict[str, dict] = {}
    vessels: dict[str, dict] = {}

    for fp in sorted(glob.glob(str(DATA_DIR / "*.ftm.json"))):
        ds = Path(fp).name.replace(".ftm.json", "")
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                ent = json.loads(line)
                schema = ent.get("schema")
                if schema not in ("Person", "Company", "Organization", "LegalEntity", "Vessel"):
                    continue
                nk = ent["id"]
                props = ent.get("properties", {})
                countries = set(props.get("country", []) + props.get("nationality", []))

                inns = {
                    re.sub(r"\D", "", x)
                    for x in props.get("innCode", [])
                    if len(re.sub(r"\D", "", x)) in (10, 12)
                }
                ogrns = {
                    re.sub(r"\D", "", x)
                    for x in props.get("ogrnCode", [])
                    if len(re.sub(r"\D", "", x)) in (13, 15)
                }
                edrpous = set()
                imos = {
                    re.sub(r"\D", "", x)
                    for x in props.get("imoNumber", [])
                    if len(re.sub(r"\D", "", x)) == 7
                }
                for reg in props.get("registrationNumber", []):
                    d = re.sub(r"\D", "", reg)
                    if len(d) == 8 and "ua" in countries:
                        edrpous.add(d)
                for ref in ent.get("referents", []):
                    if ref.startswith("ru-inn-"):
                        d = re.sub(r"\D", "", ref[7:])
                        if len(d) in (10, 12):
                            inns.add(d)
                    elif ref.startswith("ru-ogrn-"):
                        d = re.sub(r"\D", "", ref[8:])
                        if len(d) in (13, 15):
                            ogrns.add(d)
                    elif ref.startswith("ua-edrpou-"):
                        d = re.sub(r"\D", "", ref[10:])
                        if len(d) == 8:
                            edrpous.add(d)
                    elif ref.startswith("imo-vsl-"):
                        d = re.sub(r"\D", "", ref[8:])
                        if len(d) == 7:
                            imos.add(d)

                raw_names = list(dict.fromkeys(props.get("name", []) + props.get("alias", [])))
                names = [n.strip() for n in raw_names if clean_name(n)]
                if not names:
                    continue

                if schema == "Vessel" and imos:
                    v = vessels.setdefault(
                        nk,
                        {"nk": nk, "imos": set(), "by_ds": {}, "countries": set()},
                    )
                    v["imos"] |= imos
                    v["countries"] |= countries
                    v["by_ds"][ds] = names
                elif inns or ogrns or edrpous:
                    e = entities.setdefault(
                        nk,
                        {
                            "nk": nk,
                            "schemas": set(),
                            "inns": set(),
                            "ogrns": set(),
                            "edrpous": set(),
                            "dobs": set(),
                            "countries": set(),
                            "by_ds": {},
                        },
                    )
                    e["schemas"].add(schema)
                    e["inns"] |= inns
                    e["ogrns"] |= ogrns
                    e["edrpous"] |= edrpous
                    e["dobs"].update(props.get("birthDate", []))
                    e["countries"] |= countries
                    e["by_ds"][ds] = names

    return entities, vessels


def primary_id_str(e: dict) -> str:
    parts = []
    if e.get("inns"):
        parts.append(f"INN {sorted(e['inns'])[0]}")
    if e.get("ogrns"):
        parts.append(f"OGRN {sorted(e['ogrns'])[0]}")
    if e.get("edrpous"):
        parts.append(f"EDRPOU {sorted(e['edrpous'])[0]}")
    if e.get("imos"):
        parts.append(f"IMO {sorted(e['imos'])[0]}")
    return " / ".join(parts)


def org_schema(e: dict, n1: str, n2: str) -> str:
    if "Company" in e["schemas"]:
        return "Company"
    if RU_LEGAL_RE.search(n1) or RU_LEGAL_RE.search(n2) or EN_LEGAL_RE.search(n1) or EN_LEGAL_RE.search(n2):
        return "Company"
    return "Organization"


def build_all() -> list[BenchRow]:
    entities, vessels = load_entities()
    print(f"Loaded {len(entities)} ID-verified entities and {len(vessels)} IMO-verified vessels.")

    rows: list[BenchRow] = []
    used_pairs: set[tuple[str, str]] = set()
    used_entities_pos: collections.Counter[str] = collections.Counter()
    used_entities_neg: collections.Counter[str] = collections.Counter()

    def try_add(
        schema: str,
        name1: str,
        name2: str,
        is_match: bool,
        quality: str,
        category: str,
        notes: str,
        prov: dict,
        ent_keys: list[str],
        max_per_ent: int = 2,
    ) -> bool:
        n1, n2 = name1.strip(), name2.strip()
        if not (clean_name(n1) and clean_name(n2)):
            return False
        if norm_trivial(n1) == norm_trivial(n2):
            return False
        pair_key = tuple(sorted((n1.lower(), n2.lower())))
        if pair_key in used_pairs:
            return False
        counter = used_entities_pos if is_match else used_entities_neg
        if any(counter[k] >= max_per_ent for k in ent_keys):
            return False
        used_pairs.add(pair_key)
        for k in ent_keys:
            counter[k] += 1
        rows.append(
            BenchRow(
                case_group=CASE_GROUP,
                schema=schema,
                name1=n1,
                name2=n2,
                is_match=is_match,
                quality=quality,
                category=category,
                notes=notes,
                provenance=prov,
            )
        )
        return True

    persons = [e for e in entities.values() if "Person" in e["schemas"] and e["inns"]]
    orgs = [
        e for e in entities.values()
        if "Person" not in e["schemas"] and "Vessel" not in e["schemas"] and (e["inns"] or e["ogrns"] or e["edrpous"])
    ]
    RNG.shuffle(persons)
    RNG.shuffle(orgs)

    # =========================================================================
    # POSITIVE 1: homoglyph-corruption (28 pairs)
    # 100% REAL mixed-script corruptions verbatim in EU FSF / UK FCDO / UA NSDC
    # =========================================================================
    homoglyph_cands_cyr_in_lat = []
    homoglyph_cands_lat_in_cyr = []

    for e in list(orgs) + list(persons):
        is_per = "Person" in e["schemas"]
        schema = "Person" if is_per else org_schema(e, "", "")
        all_ds_names = [(ds, n) for ds, ns in e["by_ds"].items() for n in ns]
        corrupted = []
        clean_lat = []
        clean_cyr = []
        for ds, n in all_ds_names:
            ok, direction, tok = has_homoglyph_corruption(n)
            if ok:
                corrupted.append((ds, n, direction, tok))
            elif has_lat(n) and not has_cyr(n):
                clean_lat.append((ds, n))
            elif has_cyr(n) and not has_lat(n):
                clean_cyr.append((ds, n))
        if not corrupted:
            continue
        for ds_c, n_c, direction, tok in corrupted:
            if direction == "cyr-in-lat":
                best = None
                for ds_o, n_o in clean_lat:
                    if norm_trivial(n_o) == norm_trivial(n_c):
                        continue
                    sc = sim_translit(n_c, n_o)
                    if sc >= 0.72:
                        if best is None or (ds_o != ds_c, sc) > (best[0] != ds_c, best[2]):
                            best = (ds_o, n_o, sc, "STRONG")
                if best is None:
                    for ds_o, n_o in clean_cyr:
                        sc = sim_translit(n_c, n_o)
                        if sc >= 0.55:
                            if best is None or (ds_o != ds_c, sc) > (best[0] != ds_c, best[2]):
                                best = (ds_o, n_o, sc, "MEDIUM")
                if best:
                    homoglyph_cands_cyr_in_lat.append((e, schema, ds_c, n_c, best[0], best[1], direction, tok, best[3]))
                    break
            else:
                best = None
                for ds_o, n_o in clean_cyr:
                    if norm_trivial(n_o) == norm_trivial(n_c):
                        continue
                    sc = sim_translit(n_c, n_o)
                    if sc >= 0.75:
                        if best is None or (ds_o != ds_c, sc) > (best[0] != ds_c, best[2]):
                            best = (ds_o, n_o, sc, "STRONG")
                if best is None:
                    for ds_o, n_o in clean_lat:
                        sc = sim_translit(n_c, n_o)
                        if sc >= 0.60:
                            if best is None or (ds_o != ds_c, sc) > (best[0] != ds_c, best[2]):
                                best = (ds_o, n_o, sc, "MEDIUM")
                if best:
                    homoglyph_cands_lat_in_cyr.append((e, schema, ds_c, n_c, best[0], best[1], direction, tok, best[3]))
                    break

    homoglyph_cands_cyr_in_lat.sort(key=lambda x: (x[2] == x[4], x[8] != "STRONG", len(x[3])))
    homoglyph_cands_lat_in_cyr.sort(key=lambda x: (x[2] == x[4], x[8] != "STRONG", len(x[3])))

    cnt_h = 0
    for pool, limit in [(homoglyph_cands_cyr_in_lat, 16), (homoglyph_cands_lat_in_cyr, 12)]:
        sub = 0
        for e, schema, ds1, n1, ds2, n2, direction, tok, qual in pool:
            if sub >= limit:
                break
            sch = "Person" if schema == "Person" else org_schema(e, n1, n2)
            id_str = primary_id_str(e)
            ds_label = f"{ds1} vs {ds2}" if ds1 != ds2 else ds1
            notes = f"{id_str} ({ds_label}; real {direction} homoglyph token {tok!r})"
            if try_add(
                sch, n1, n2, True, qual, "homoglyph-corruption", notes,
                {"nk_id": e["nk"], "id": id_str, "ds1": ds1, "ds2": ds2, "homoglyph_token": tok, "direction": direction},
                [e["nk"]], max_per_ent=1,
            ):
                sub += 1
                cnt_h += 1
    print(f"Added homoglyph-corruption: {cnt_h}")

    # =========================================================================
    # POSITIVE 2: vessel-cyrillic-latin (3 pairs — all real IMO-verified Cyrillic/homoglyph vessels)
    # =========================================================================
    cnt_vpos = 0
    for v in vessels.values():
        if cnt_vpos >= TARGETS["vessel-cyrillic-latin"]:
            break
        imo = sorted(v["imos"])[0]
        all_ds_names = [(ds, n) for ds, ns in v["by_ds"].items() for n in ns]
        cyr_ns = [(ds, n) for ds, n in all_ds_names if has_cyr(n)]
        lat_ns = [(ds, n) for ds, n in all_ds_names if has_lat(n) and not has_cyr(n)]
        if not (cyr_ns and lat_ns):
            continue
        best = None
        for ds1, n1 in cyr_ns:
            for ds2, n2 in lat_ns:
                sc = sim_translit(n1, n2)
                if sc >= 0.70 or has_homoglyph_corruption(n1)[0]:
                    if best is None or (ds1 != ds2, sc) > (best[0] != best[2], best[4]):
                        best = (ds1, n1, ds2, n2, sc)
        if best:
            ds1, n1, ds2, n2, sc = best
            ds_label = f"{ds1} vs {ds2}" if ds1 != ds2 else ds1
            if try_add(
                "Vessel", n1, n2, True, "STRONG", "vessel-cyrillic-latin",
                f"IMO {imo} ({ds_label})",
                {"nk_id": v["nk"], "imo": imo, "ds1": ds1, "ds2": ds2},
                [v["nk"]], max_per_ent=1,
            ):
                cnt_vpos += 1
    print(f"Added vessel-cyrillic-latin: {cnt_vpos}")

    # =========================================================================
    # POSITIVE 3: cyrillic-latin-person (40 pairs)
    # =========================================================================
    cnt_clp = 0
    strong_clp = 0
    for e in persons:
        if cnt_clp >= TARGETS["cyrillic-latin-person"]:
            break
        if len(e["by_ds"]) < 2:
            continue
        cyr_opts = [
            (ds, n) for ds, ns in e["by_ds"].items() for n in ns
            if has_cyr(n) and not has_lat(n) and not has_homoglyph_corruption(n)[0]
            and len(n.split()) in (2, 3)
        ]
        lat_opts = [
            (ds, n) for ds, ns in e["by_ds"].items() for n in ns
            if has_lat(n) and not has_cyr(n) and not has_homoglyph_corruption(n)[0]
            and len(n.split()) in (2, 3)
            and ds in ("us_ofac_sdn", "eu_fsf", "gb_fcdo_sanctions")
        ]
        if not (cyr_opts and lat_opts):
            continue
        best = None
        for ds1, n1 in cyr_opts:
            for ds2, n2 in lat_opts:
                if ds1 == ds2 or len(n1.split()) != len(n2.split()):
                    continue
                p1 = sorted(simple_cyr_to_lat(w) for w in n1.split())
                p2 = sorted(w.lower() for w in n2.split())
                token_sims = [SequenceMatcher(None, a, b).ratio() for a, b in zip(p1, p2)]
                if min(token_sims) < 0.65:
                    continue
                avg_sim = sum(token_sims) / len(token_sims)
                same_order = SequenceMatcher(
                    None, simple_cyr_to_lat(n1.split()[0]), n2.split()[0].lower()
                ).ratio() >= 0.65
                qual = "STRONG" if (same_order and avg_sim >= 0.80 and strong_clp < 22) else "MEDIUM"
                best = (ds1, n1, ds2, n2, qual, same_order)
                break
            if best:
                break
        if best:
            ds1, n1, ds2, n2, qual, same_order = best
            id_str = primary_id_str(e)
            detail = "transliteration" if same_order else "transliteration + name-order swap"
            if try_add(
                "Person", n1, n2, True, qual, "cyrillic-latin-person",
                f"{id_str} ({ds1} vs {ds2}; {detail})",
                {"nk_id": e["nk"], "id": id_str, "ds1": ds1, "ds2": ds2, "same_order": same_order},
                [e["nk"]], max_per_ent=1,
            ):
                cnt_clp += 1
                if qual == "STRONG":
                    strong_clp += 1
    print(f"Added cyrillic-latin-person: {cnt_clp} (STRONG={strong_clp})")

    # =========================================================================
    # POSITIVE 4: ukrainian-russian-variant (37 pairs: 22 Person, 15 Org)
    # =========================================================================
    UA_RU_LEX_PAIRS = [
        ("volodymyr", "vladimir"), ("oleksandr", "alexander"), ("oleksandr", "aleksandr"),
        ("serhii", "sergey"), ("serhiy", "sergei"), ("serhii", "sergei"),
        ("dmytro", "dmitry"), ("dmytro", "dmitri"), ("mykola", "nikolay"), ("mykola", "nikolai"),
        ("mykhailo", "mikhail"), ("ihor", "igor"), ("oleh", "oleg"), ("yurii", "yuri"),
        ("yevhen", "evgeny"), ("yevhenii", "evgeniy"), ("heorhii", "georgy"),
        ("kyiv", "kiev"), ("kharkiv", "kharkov"), ("odesa", "odessa"), ("lviv", "lvov"),
        ("dnipro", "dnepr"), ("mykolaiv", "nikolaev"), ("zaporizhzhia", "zaporozhye"),
    ]
    cnt_ur = ur_per = ur_org = 0
    for e in persons:
        if ur_per >= 22:
            break
        if e["nk"] in used_entities_pos:
            continue
        all_ds_names = [(ds, n) for ds, ns in e["by_ds"].items() for n in ns if not has_homoglyph_corruption(n)[0]]
        ua_cyr = [(ds, n) for ds, n in all_ds_names if has_cyr(n) and not has_lat(n) and has_ukr_only(n) and len(n.split()) == 3]
        ru_cyr = [(ds, n) for ds, n in all_ds_names if has_cyr(n) and not has_lat(n) and has_rus_only(n) and len(n.split()) == 3]
        lat_ns = [(ds, n) for ds, n in all_ds_names if has_lat(n) and not has_cyr(n) and len(n.split()) in (2, 3)]

        picked = None
        if ur_per < 10 and len(lat_ns) >= 2:
            for i in range(len(lat_ns)):
                for j in range(i + 1, len(lat_ns)):
                    ds1, n1 = lat_ns[i]
                    ds2, n2 = lat_ns[j]
                    if len(n1.split()) != len(n2.split()):
                        continue
                    p1 = sorted(w.lower() for w in n1.split())
                    p2 = sorted(w.lower() for w in n2.split())
                    if min(SequenceMatcher(None, a, b).ratio() for a, b in zip(p1, p2)) < 0.65:
                        continue
                    l1, l2 = n1.lower(), n2.lower()
                    for ua_w, ru_w in UA_RU_LEX_PAIRS:
                        if (ua_w in l1 and ru_w in l2) or (ru_w in l1 and ua_w in l2):
                            picked = (ds1, n1, ds2, n2, "STRONG", f"UA/RU Latin variant ({ua_w}/{ru_w})")
                            break
                    if picked:
                        break
                if picked:
                    break
        if picked is None and ur_per < 16 and ua_cyr and lat_ns:
            for ds1, n1 in ua_cyr:
                for ds2, n2 in lat_ns:
                    if len(n1.split()) != len(n2.split()):
                        continue
                    p1 = sorted(simple_cyr_to_lat(w) for w in n1.split())
                    p2 = sorted(w.lower() for w in n2.split())
                    if min(SequenceMatcher(None, a, b).ratio() for a, b in zip(p1, p2)) < 0.65:
                        continue
                    if any(ru_w in n2.lower() for _, ru_w in UA_RU_LEX_PAIRS):
                        qual = "STRONG" if SequenceMatcher(None, simple_cyr_to_lat(n1.split()[0]), n2.split()[0].lower()).ratio() >= 0.65 else "MEDIUM"
                        picked = (ds1, n1, ds2, n2, qual, "UA Cyrillic vs RU Latin")
                        break
                if picked:
                    break
        if picked is None and ua_cyr and ru_cyr:
            for ds1, n1 in ua_cyr:
                for ds2, n2 in ru_cyr:
                    # Verify every token (including surname) matches phonetically — excludes maiden/married surname changes!
                    p1 = sorted(simple_cyr_to_lat(w) for w in n1.split())
                    p2 = sorted(simple_cyr_to_lat(w) for w in n2.split())
                    if len(p1) == len(p2) and min(SequenceMatcher(None, a, b).ratio() for a, b in zip(p1, p2)) >= 0.72:
                        picked = (ds1, n1, ds2, n2, "STRONG", "UA Cyrillic vs RU Cyrillic")
                        break
                if picked:
                    break
        if picked:
            ds1, n1, ds2, n2, qual, desc = picked
            id_str = primary_id_str(e)
            ds_label = f"{ds1} vs {ds2}" if ds1 != ds2 else ds1
            if try_add(
                "Person", n1, n2, True, qual, "ukrainian-russian-variant",
                f"{id_str} ({ds_label}; {desc})",
                {"nk_id": e["nk"], "id": id_str, "ds1": ds1, "ds2": ds2, "variant": desc},
                [e["nk"]], max_per_ent=1,
            ):
                ur_per += 1
                cnt_ur += 1

    for e in orgs:
        if ur_org >= 15:
            break
        if e["nk"] in used_entities_pos:
            continue
        all_ds_names = [(ds, n) for ds, ns in e["by_ds"].items() for n in ns if not has_homoglyph_corruption(n)[0]]
        ua_cyr = [(ds, n) for ds, n in all_ds_names if has_cyr(n) and not has_lat(n) and has_ukr_only(n) and len(n) <= 85]
        ru_cyr = [(ds, n) for ds, n in all_ds_names if has_cyr(n) and not has_lat(n) and has_rus_only(n) and len(n) <= 85]
        if not (ua_cyr and ru_cyr):
            continue
        best = None
        for ds1, n1 in ua_cyr:
            for ds2, n2 in ru_cyr:
                core1, core2 = strip_legal(n1), strip_legal(n2)
                if len(core1) < 4 or len(core2) < 4:
                    continue
                sc = sim_translit(core1, core2)
                if sc >= 0.72:
                    qual = "STRONG" if sc >= 0.82 else "MEDIUM"
                    if best is None or (ds1 != ds2, sc) > (best[0] != best[2], best[4]):
                        best = (ds1, n1, ds2, n2, sc, qual)
        if best:
            ds1, n1, ds2, n2, sc, qual = best
            id_str = primary_id_str(e)
            ds_label = f"{ds1} vs {ds2}" if ds1 != ds2 else ds1
            sch = org_schema(e, n1, n2)
            if try_add(
                sch, n1, n2, True, qual, "ukrainian-russian-variant",
                f"{id_str} ({ds_label}; UA vs RU Cyrillic org name)",
                {"nk_id": e["nk"], "id": id_str, "ds1": ds1, "ds2": ds2},
                [e["nk"]], max_per_ent=1,
            ):
                ur_org += 1
                cnt_ur += 1
    print(f"Added ukrainian-russian-variant: {cnt_ur} (Person={ur_per}, Org={ur_org})")

    # =========================================================================
    # POSITIVE 5: patronymic-omission (30 pairs)
    # =========================================================================
    cnt_pat = pat_ll = pat_cc = pat_cl = 0
    for e in persons:
        if cnt_pat >= TARGETS["patronymic-omission"]:
            break
        if e["nk"] in used_entities_pos or len(e["by_ds"]) < 2:
            continue
        all_ds_names = [(ds, n) for ds, ns in e["by_ds"].items() for n in ns if not has_homoglyph_corruption(n)[0]]
        three_cyr = [
            (ds, n) for ds, n in all_ds_names
            if has_cyr(n) and not has_lat(n) and len(n.split()) == 3
            and any(CYR_PATRONYMIC_RE.search(w) for w in n.split())
        ]
        three_lat = [
            (ds, n) for ds, n in all_ds_names
            if has_lat(n) and not has_cyr(n) and len(n.split()) == 3
            and any(LAT_PATRONYMIC_RE.search(w) for w in n.split())
        ]
        two_cyr = [
            (ds, n) for ds, n in all_ds_names
            if has_cyr(n) and not has_lat(n) and len(n.split()) == 2
            and all(len(w) >= 3 for w in n.split())
            and not any(CYR_PATRONYMIC_RE.search(w) for w in n.split())
        ]
        two_lat = [
            (ds, n) for ds, n in all_ds_names
            if has_lat(n) and not has_cyr(n) and len(n.split()) == 2
            and all(len(w) >= 3 for w in n.split())
            and not any(LAT_PATRONYMIC_RE.search(w) for w in n.split())
        ]

        def check_two_subset_of_three(n3: str, n2: str) -> bool:
            w3 = [simple_cyr_to_lat(w) for w in n3.split()]
            w2 = [simple_cyr_to_lat(w) for w in n2.split()]
            best_m = 0.0
            for i in range(3):
                for j in range(3):
                    if i == j:
                        continue
                    s = min(
                        SequenceMatcher(None, w2[0], w3[i]).ratio(),
                        SequenceMatcher(None, w2[1], w3[j]).ratio(),
                    )
                    if s > best_m:
                        best_m = s
            return best_m >= 0.72

        picked = None
        if pat_cl < 12 and three_cyr and two_lat:
            for ds1, n1 in three_cyr:
                for ds2, n2 in two_lat:
                    if ds1 != ds2 and check_two_subset_of_three(n1, n2):
                        picked = (ds1, n1, ds2, n2, "cyr-lat")
                        break
                if picked:
                    break
        if picked is None and pat_ll < 10 and three_lat and two_lat:
            for ds1, n1 in three_lat:
                for ds2, n2 in two_lat:
                    if ds1 != ds2 and check_two_subset_of_three(n1, n2):
                        picked = (ds1, n1, ds2, n2, "lat-lat")
                        break
                if picked:
                    break
        if picked is None and pat_cc < 8 and three_cyr and two_cyr:
            for ds1, n1 in three_cyr:
                for ds2, n2 in two_cyr:
                    if ds1 != ds2 and check_two_subset_of_three(n1, n2):
                        picked = (ds1, n1, ds2, n2, "cyr-cyr")
                        break
                if picked:
                    break
        if picked:
            ds1, n1, ds2, n2, mode = picked
            id_str = primary_id_str(e)
            if try_add(
                "Person", n1, n2, True, "MEDIUM", "patronymic-omission",
                f"{id_str} ({ds1} vs {ds2}; full patronymic vs 2-part name, {mode})",
                {"nk_id": e["nk"], "id": id_str, "ds1": ds1, "ds2": ds2, "mode": mode},
                [e["nk"]], max_per_ent=1,
            ):
                cnt_pat += 1
                if mode == "cyr-lat": pat_cl += 1
                elif mode == "lat-lat": pat_ll += 1
                else: pat_cc += 1
    print(f"Added patronymic-omission: {cnt_pat}")

    # =========================================================================
    # POSITIVE 6: legal-form-swap (37 pairs)
    # =========================================================================
    cnt_lf = lf_strong = 0
    for e in orgs:
        if cnt_lf >= TARGETS["legal-form-swap"]:
            break
        if e["nk"] in used_entities_pos or len(e["by_ds"]) < 2:
            continue
        all_ds_names = [(ds, n) for ds, ns in e["by_ds"].items() for n in ns if not has_homoglyph_corruption(n)[0] and len(n) <= 85]
        ru_lf = [(ds, n) for ds, n in all_ds_names if has_cyr(n) and not has_lat(n) and RU_LEGAL_RE.search(n)]
        en_lf = [(ds, n) for ds, n in all_ds_names if has_lat(n) and not has_cyr(n) and EN_LEGAL_RE.search(n)]
        if not (ru_lf and en_lf):
            continue
        best = None
        for ds1, n1 in ru_lf:
            for ds2, n2 in en_lf:
                if ds1 == ds2:
                    continue
                c1, c2 = strip_legal(n1), strip_legal(n2)
                if len(c1) < 4 or len(c2) < 4:
                    continue
                sc = sim_translit(c1, c2)
                if sc >= 0.72:
                    qual = "STRONG" if (sc >= 0.85 and lf_strong < 21) else "MEDIUM"
                    if best is None or sc > best[4]:
                        best = (ds1, n1, ds2, n2, sc, qual)
        if best:
            ds1, n1, ds2, n2, sc, qual = best
            id_str = primary_id_str(e)
            sch = org_schema(e, n1, n2)
            if try_add(
                sch, n1, n2, True, qual, "legal-form-swap",
                f"{id_str} ({ds1} vs {ds2}; RU/UA vs EN legal form + transliteration)",
                {"nk_id": e["nk"], "id": id_str, "ds1": ds1, "ds2": ds2, "core_sim": round(sc, 3)},
                [e["nk"]], max_per_ent=1,
            ):
                cnt_lf += 1
                if qual == "STRONG":
                    lf_strong += 1
    print(f"Added legal-form-swap: {cnt_lf} (STRONG={lf_strong})")

    # =========================================================================
    # POSITIVE 7: acronym-alias (25 pairs: 12 MEDIUM transparent, 13 WEAK opaque)
    # Strictly genuine acronyms/initialisms (NOT historical renames or non-EN EU translations!)
    # =========================================================================
    ACRO_RE = re.compile(
        r'^(?:(?:АО|ПАО|ОАО|ЗАО|ООО|ФГУП|ГУП|JSC|PJSC|OJSC|LLC|Bank|Банк)\s+)?'
        r'["«]?([A-ZА-ЯЁІЇЄ]{2,6})["»]?'
        r'(?:\s+(?:Bank|Банк|JSC|PJSC|LLC|АО|ПАО|ООО))?'
        r'(?:\s*\((?:ПАО|АО|ООО|PJSC|JSC)\))?$'
    )
    LEGAL_ABBRS = {"jsc", "pjsc", "ojsc", "cjsc", "llc", "ltd", "inc", "ooo", "pao", "oao", "zao", "ao", "tov", "ооо", "пао", "оао", "зао", "ао", "тов", "фгуп", "bank", "банк"}
    cnt_ac = ac_med = ac_weak = 0
    orgs_by_prom = sorted(orgs, key=lambda x: -len(x["by_ds"]))
    for e in orgs_by_prom:
        if cnt_ac >= TARGETS["acronym-alias"]:
            break
        if e["nk"] in used_entities_pos:
            continue
        all_ds_names = [(ds, n) for ds, ns in e["by_ds"].items() for n in ns if not has_homoglyph_corruption(n)[0]]
        shorts = []
        longs = []
        for ds, n in all_ds_names:
            m = ACRO_RE.match(n.strip())
            if m:
                acro = m.group(1)
                if acro.lower() in LEGAL_ABBRS:
                    continue
                shorts.append((ds, n, acro))
            elif 18 <= len(n) <= 85 and len(n.split()) >= 2:
                # Must have a real core name (not just a legal form!)
                if len(strip_legal(n)) >= 10:
                    longs.append((ds, n))
        if not (shorts and longs):
            continue
        best = None
        for ds1, n1, acro in shorts:
            for ds2, n2 in longs:
                acro_lat = simple_cyr_to_lat(acro)
                n2_lat = simple_cyr_to_lat(n2)
                c2_words = [w for w in re.findall(r"[a-z]+", simple_cyr_to_lat(strip_legal(n2))) if len(w) >= 2 and w not in ("of", "the", "and", "for", "on", "in", "by", "po", "na", "za", "im", "imeni")]
                if len(c2_words) < 2:
                    continue
                initials = "".join(w[0] for w in c2_words)
                is_in = acro_lat in re.findall(r"[a-z]+", n2_lat)
                # Genuine acronym check: either acronym token appears in full name, OR
                # initial letters match (same-script OR transliterated initialism, e.g. ВОМЗ -> Vologda Optical Mechanical Zavod, КБМ -> Konstruktorskoe Byuro Mashinostroeniya, ОАК -> Obedinennaya Aviastroitelnaya Korporatsiya, ПСБ -> Promsvyazbank)
                init_sim = SequenceMatcher(None, acro_lat, initials).ratio()
                # Also check consonant skeleton for single-word Russian acronyms like ВТБ (VneshTorgBank), ПСБ (PromSvyazBank), ТКБ (TransKapitalBank), ЦБР
                # Check if every letter of acro_lat appears in order in n2_lat
                pos_idx = 0
                in_order = True
                for ch in acro_lat:
                    f = n2_lat.find(ch, pos_idx)
                    if f == -1:
                        in_order = False
                        break
                    pos_idx = f + 1

                if is_in and ac_med < 12:
                    qual = "MEDIUM"
                    kind = "explicit acronym + full name"
                elif (len(acro_lat) >= 3 and (acro_lat in initials or init_sim >= 0.65 or (in_order and len(c2_words) >= 2 and acro_lat[0] == initials[0]))) and ac_weak < 13:
                    qual = "WEAK"
                    kind = "acronym vs expanded full name"
                else:
                    continue
                if best is None or (ds1 != ds2, qual == "MEDIUM", init_sim) > (best[0] != best[2], best[4] == "MEDIUM", best[6]):
                    best = (ds1, n1, ds2, n2, qual, kind, init_sim)
        if best:
            ds1, n1, ds2, n2, qual, kind, _ = best
            id_str = primary_id_str(e)
            ds_label = f"{ds1} vs {ds2}" if ds1 != ds2 else ds1
            sch = org_schema(e, n1, n2)
            if try_add(
                sch, n1, n2, True, qual, "acronym-alias",
                f"{id_str} ({ds_label}; {kind})",
                {"nk_id": e["nk"], "id": id_str, "ds1": ds1, "ds2": ds2, "kind": kind},
                [e["nk"]], max_per_ent=1,
            ):
                cnt_ac += 1
                if qual == "MEDIUM": ac_med += 1
                else: ac_weak += 1
    print(f"Added acronym-alias: {cnt_ac} (MEDIUM={ac_med}, WEAK={ac_weak})")

    # =========================================================================
    # NEGATIVE 1: same-surname-diff-patronymic (45 pairs)
    # =========================================================================
    by_sn_gn: dict[tuple[str, str], list] = collections.defaultdict(list)
    for e in persons:
        if not e["dobs"]:
            continue
        for ds, ns in e["by_ds"].items():
            found_n = None
            for n in ns:
                if has_cyr(n) and not has_lat(n) and not has_homoglyph_corruption(n)[0]:
                    parts = n.split()
                    if len(parts) == 3 and CYR_PATRONYMIC_RE.search(parts[2]) and not CYR_PATRONYMIC_RE.search(parts[0]):
                        found_n = (ds, n, parts[2])
                        break
            if found_n:
                ds_u, n_u, pat_u = found_n
                p = n_u.split()
                key = (simple_cyr_to_lat(p[0]), simple_cyr_to_lat(p[1]))
                lat3 = None
                for ds_l, ns_l in e["by_ds"].items():
                    for nl in ns_l:
                        if has_lat(nl) and not has_cyr(nl) and not has_homoglyph_corruption(nl)[0] and len(nl.split()) == 3:
                            if any(LAT_PATRONYMIC_RE.search(w) for w in nl.split()):
                                lat3 = (ds_l, nl)
                                break
                    if lat3:
                        break
                by_sn_gn[key].append((e, ds_u, n_u, pat_u, lat3))
                break

    cnt_patneg = pn_cc = pn_ll = pn_cl = 0
    groups = [v for v in by_sn_gn.values() if len(v) >= 2]
    RNG.shuffle(groups)
    for grp in groups:
        if cnt_patneg >= TARGETS["same-surname-diff-patronymic"]:
            break
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                if cnt_patneg >= TARGETS["same-surname-diff-patronymic"]:
                    break
                e1, ds1, n1_cyr, pat1, lat1 = grp[i]
                e2, ds2, n2_cyr, pat2, lat2 = grp[j]
                if e1["nk"] == e2["nk"] or (e1["inns"] & e2["inns"]) or (e1["dobs"] & e2["dobs"]):
                    continue
                if sim_translit(pat1, pat2) >= 0.72:
                    continue
                if pn_cl < 15 and lat2 is not None:
                    use_n1, use_ds1, use_n2, use_ds2, mode = n1_cyr, ds1, lat2[1], lat2[0], "cyr-lat"
                elif pn_ll < 15 and lat1 is not None and lat2 is not None:
                    use_n1, use_ds1, use_n2, use_ds2, mode = lat1[1], lat1[0], lat2[1], lat2[0], "lat-lat"
                elif pn_cc < 15:
                    use_n1, use_ds1, use_n2, use_ds2, mode = n1_cyr, ds1, n2_cyr, ds2, "cyr-cyr"
                else:
                    continue
                id1, id2 = primary_id_str(e1), primary_id_str(e2)
                dob1, dob2 = sorted(e1["dobs"])[0], sorted(e2["dobs"])[0]
                if try_add(
                    "Person", use_n1, use_n2, False, "MEDIUM", "same-surname-diff-patronymic",
                    f"{id1} (DOB {dob1}, {use_ds1}) != {id2} (DOB {dob2}, {use_ds2}; {mode})",
                    {"nk1": e1["nk"], "nk2": e2["nk"], "id1": id1, "id2": id2, "dob1": dob1, "dob2": dob2, "mode": mode},
                    [e1["nk"], e2["nk"]], max_per_ent=1,
                ):
                    cnt_patneg += 1
                    if mode == "cyr-lat": pn_cl += 1
                    elif mode == "lat-lat": pn_ll += 1
                    else: pn_cc += 1
                    break
    print(f"Added same-surname-diff-patronymic: {cnt_patneg}")

    # =========================================================================
    # NEGATIVE 2: similar-translit-person (45 pairs)
    # =========================================================================
    per_records = []
    for e in persons:
        if not e["dobs"]:
            continue
        sn_cyr = gn_cyr = ds_c = None
        for ds, ns in e["by_ds"].items():
            for n in ns:
                if has_cyr(n) and not has_lat(n) and not has_homoglyph_corruption(n)[0]:
                    p = n.split()
                    if len(p) == 3 and CYR_PATRONYMIC_RE.search(p[2]) and not CYR_PATRONYMIC_RE.search(p[0]):
                        sn_cyr, gn_cyr, ds_c = p[0], p[1], ds
                        break
            if sn_cyr:
                break
        if not sn_cyr:
            continue
        lat_2 = None
        for ds, ns in e["by_ds"].items():
            for n in ns:
                if has_lat(n) and not has_cyr(n) and not has_homoglyph_corruption(n)[0] and len(n.split()) == 2:
                    lat_2 = (ds, n)
                    break
            if lat_2:
                break
        if lat_2 is None:
            continue
        per_records.append((e, ds_c, f"{gn_cyr} {sn_cyr}", simple_cyr_to_lat(gn_cyr), simple_cyr_to_lat(sn_cyr), lat_2[0], lat_2[1]))

    by_sn = collections.defaultdict(list)
    by_gn = collections.defaultdict(list)
    for rec in per_records:
        by_sn[rec[4]].append(rec)
        by_gn[rec[3]].append(rec)

    cnt_stp = stp_same_sn = stp_same_gn = 0
    sn_groups = [v for v in by_sn.values() if len(v) >= 2]
    RNG.shuffle(sn_groups)
    for grp in sn_groups:
        if stp_same_sn >= 23:
            break
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                if stp_same_sn >= 23:
                    break
                r1, r2 = grp[i], grp[j]
                e1, e2 = r1[0], r2[0]
                if e1["nk"] == e2["nk"] or (e1["inns"] & e2["inns"]) or (e1["dobs"] & e2["dobs"]):
                    continue
                g1, g2 = r1[3], r2[3]
                gsim = SequenceMatcher(None, g1, g2).ratio()
                if gsim >= 0.78 or gsim < 0.42:
                    continue
                UA_RU_EQUIV_GIVEN = {
                    ("oleksandr", "aleksandr"), ("volodymyr", "vladimir"), ("mykola", "nikolay"),
                    ("mykola", "nikolai"), ("serhii", "sergey"), ("serhii", "sergei"),
                    ("serhiy", "sergey"), ("serhiy", "sergei"),
                    ("dmytro", "dmitry"), ("dmytro", "dmitrii"), ("dmytro", "dmitriy"),
                    ("mykhailo", "mikhail"), ("mykhaylo", "mikhail"),
                    ("yevhen", "evgenii"), ("yevhen", "evgeniy"), ("yevheniy", "evgeniy"),
                    ("yevhenii", "evgenii"), ("ihor", "igor"), ("oleh", "oleg"),
                    ("oleksii", "aleksei"), ("oleksii", "aleksey"),
                    ("oleksiy", "aleksei"), ("oleksiy", "aleksey"),
                    ("andrii", "andrei"), ("andrii", "andrey"), ("andriy", "andrey"), ("andriy", "andrei"),
                    ("heorhii", "georgii"), ("heorhiy", "georgiy"),
                    ("hennadii", "gennadii"), ("hennadiy", "gennadiy"),
                    ("kostiantyn", "konstantin"), ("vasyl", "vasilii"), ("vasyl", "vasiliy"),
                    ("petro", "petr"), ("pavlo", "pavel"), ("kyrylo", "kirill"),
                    ("yurii", "yuriy"), ("yuriy", "yurii"), ("olena", "elena"),
                    ("hanna", "anna"), ("tetiana", "tatyana"), ("tetiana", "tatiana"),
                    ("nataliia", "natalia"), ("nataliya", "nataliya"),
                    ("iryna", "irina"), ("kateryna", "ekaterina"),
                    ("svitlana", "svetlana"), ("mariia", "maria"), ("mariya", "mariya"),
                    ("maksym", "maksim"), ("viacheslav", "vyacheslav"),
                    ("valerii", "valeriy"), ("vitalii", "vitaliy"), ("anatolii", "anatoliy"),
                    ("fedir", "fedor"), ("hryhorii", "grigorii"), ("hryhoriy", "grigoriy"),
                    ("illia", "ilya"), ("oleksandra", "aleksandra"), ("yuliia", "yuliya"),
                    ("olga", "olha"), ("aleksei", "alexey"), ("aleksey", "alexey"),
                }
                # Also reject if the chosen Latin forms themselves share identical/near-identical given names
                if any((a in (g1, g2) and b in (g1, g2)) for a, b in UA_RU_EQUIV_GIVEN):
                    continue
                if SequenceMatcher(None, r1[6].lower(), r2[6].lower()).ratio() >= 0.85:
                    continue
                if stp_same_sn % 3 == 0:
                    n1, ds1, n2, ds2, mode = r1[6], r1[5], r2[6], r2[5], "lat-lat"
                elif stp_same_sn % 3 == 1:
                    n1, ds1, n2, ds2, mode = r1[2], r1[1], r2[6], r2[5], "cyr-lat"
                else:
                    n1, ds1, n2, ds2, mode = r1[2], r1[1], r2[2], r2[1], "cyr-cyr"
                qual = "STRONG" if gsim < 0.60 else "MEDIUM"
                id1, id2 = primary_id_str(e1), primary_id_str(e2)
                dob1, dob2 = sorted(e1["dobs"])[0], sorted(e2["dobs"])[0]
                if try_add(
                    "Person", n1, n2, False, qual, "similar-translit-person",
                    f"{id1} (DOB {dob1}, {ds1}) != {id2} (DOB {dob2}, {ds2}; same surname, diff given name, {mode})",
                    {"nk1": e1["nk"], "nk2": e2["nk"], "id1": id1, "id2": id2, "dob1": dob1, "dob2": dob2, "subtype": "same-surname-diff-given", "mode": mode},
                    [e1["nk"], e2["nk"]], max_per_ent=1,
                ):
                    stp_same_sn += 1
                    cnt_stp += 1
                    break

    gn_groups = [v for v in by_gn.values() if len(v) >= 2]
    RNG.shuffle(gn_groups)
    for grp in gn_groups:
        if stp_same_gn >= 22:
            break
        RNG.shuffle(grp)
        sample = grp[:120]
        found = False
        for i in range(len(sample)):
            for j in range(i + 1, len(sample)):
                r1, r2 = sample[i], sample[j]
                e1, e2 = r1[0], r2[0]
                if e1["nk"] == e2["nk"] or (e1["inns"] & e2["inns"]) or (e1["dobs"] & e2["dobs"]):
                    continue
                s1, s2 = r1[4], r2[4]
                if s1 == s2 or len(s1) < 5 or len(s2) < 5 or s1[:2] != s2[:2]:
                    continue
                if s1.rstrip("a") == s2.rstrip("a") or s1.rstrip("yi") == s2.rstrip("yi"):
                    continue
                ssim = SequenceMatcher(None, s1, s2).ratio()
                if not (0.58 <= ssim <= 0.79):
                    continue
                if stp_same_gn % 3 == 0:
                    n1, ds1, n2, ds2, mode = r1[6], r1[5], r2[6], r2[5], "lat-lat"
                elif stp_same_gn % 3 == 1:
                    n1, ds1, n2, ds2, mode = r1[2], r1[1], r2[6], r2[5], "cyr-lat"
                else:
                    n1, ds1, n2, ds2, mode = r1[2], r1[1], r2[2], r2[1], "cyr-cyr"
                qual = "STRONG" if ssim < 0.70 else "MEDIUM"
                id1, id2 = primary_id_str(e1), primary_id_str(e2)
                dob1, dob2 = sorted(e1["dobs"])[0], sorted(e2["dobs"])[0]
                if try_add(
                    "Person", n1, n2, False, qual, "similar-translit-person",
                    f"{id1} (DOB {dob1}, {ds1}) != {id2} (DOB {dob2}, {ds2}; same given name, near surname, {mode})",
                    {"nk1": e1["nk"], "nk2": e2["nk"], "id1": id1, "id2": id2, "dob1": dob1, "dob2": dob2, "subtype": "same-given-near-surname", "mode": mode},
                    [e1["nk"], e2["nk"]], max_per_ent=1,
                ):
                    stp_same_gn += 1
                    cnt_stp += 1
                    found = True
                    break
            if found:
                break
    print(f"Added similar-translit-person: {cnt_stp}")

    # =========================================================================
    # NEGATIVE 3: numbered-plant-or-branch (35 pairs — mix of Cyrillic & Latin)
    # =========================================================================
    NUM_RE = re.compile(r"\b\d{1,4}\b")
    numbered_by_tmpl: dict[str, list] = collections.defaultdict(list)
    for e in orgs:
        if not (e["inns"] or e["ogrns"]):
            continue
        for ds, ns in e["by_ds"].items():
            for n in ns:
                if has_homoglyph_corruption(n)[0] or len(n) > 85:
                    continue
                nums = tuple(NUM_RE.findall(n))
                if not nums or all(1900 <= int(x) <= 2030 for x in nums):
                    continue
                core = strip_legal(n)
                tmpl = re.sub(r"\d+", "<N>", simple_cyr_to_lat(core)).strip()
                tmpl = re.sub(r"\s+", " ", tmpl)
                if len(tmpl) >= 8 and len(tmpl.split()) >= 2:
                    numbered_by_tmpl[tmpl].append((e, ds, n, nums))

    num_cands = []
    for tmpl, lst in numbered_by_tmpl.items():
        # Keep both a Cyrillic and a Latin representative per entity when available
        by_nk_script = {}
        for item in lst:
            k = (item[0]["nk"], has_cyr(item[2]))
            by_nk_script.setdefault(k, item)
        uniq = list(by_nk_script.values())
        if len(uniq) < 2:
            continue
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                e1, ds1, n1, nums1 = uniq[i]
                e2, ds2, n2, nums2 = uniq[j]
                if e1["nk"] == e2["nk"] or (e1["inns"] & e2["inns"]) or (e1["ogrns"] & e2["ogrns"]) or nums1 == nums2:
                    continue
                num_cands.append((e1, ds1, n1, e2, ds2, n2, "exact-template"))

    all_numbered_ents = []
    seen_ne = set()
    for tmpl, lst in numbered_by_tmpl.items():
        if any(k in tmpl for k in ("zavod", "plant", "armored", "armour", "aviation", "repair", "arz", "nii", "npo", "tsnii", "kombinat", "stroy", "stroi", "energo", "trans", "mash")):
            for e, ds, n, nums in lst:
                key = (e["nk"], has_cyr(n))
                if key not in seen_ne:
                    seen_ne.add(key)
                    all_numbered_ents.append((e, ds, n, nums, tmpl))

    for i in range(len(all_numbered_ents)):
        for j in range(i + 1, len(all_numbered_ents)):
            e1, ds1, n1, nums1, t1 = all_numbered_ents[i]
            e2, ds2, n2, nums2, t2 = all_numbered_ents[j]
            if e1["nk"] == e2["nk"] or (e1["inns"] & e2["inns"]) or (e1["ogrns"] & e2["ogrns"]) or nums1 == nums2:
                continue
            tsim = SequenceMatcher(None, t1, t2).ratio()
            if tsim >= 0.74:
                num_cands.append((e1, ds1, n1, e2, ds2, n2, f"near-template({tsim:.2f})"))

    RNG.shuffle(num_cands)
    num_cands.sort(key=lambda x: (
        0 if any(k in x[2].lower() + x[5].lower() for k in ("завод", "zavod", "plant", "repair", "ремонт", "арз", "нии")) else 1,
        0 if x[6] == "exact-template" else 1,
    ))
    cnt_num = cyr_num = 0
    for e1, ds1, n1, e2, ds2, n2, subkind in num_cands:
        if cnt_num >= TARGETS["numbered-plant-or-branch"]:
            break
        # Ensure balanced mix of Cyrillic and Latin numbered plants (at least 14 with Cyrillic)
        has_c = has_cyr(n1) or has_cyr(n2)
        if not has_c and cnt_num >= 20 and cyr_num < 14:
            continue
        id1, id2 = primary_id_str(e1), primary_id_str(e2)
        sch = org_schema(e1, n1, n2)
        nums1, nums2 = NUM_RE.findall(n1), NUM_RE.findall(n2)
        qual = "MEDIUM" if (any(len(x) >= 2 for x in nums1 + nums2) or any(k in n1.lower() + n2.lower() for k in ("завод", "plant", "repair", "ремонт", "арз"))) else "WEAK"
        if try_add(
            sch, n1, n2, False, qual, "numbered-plant-or-branch",
            f"{id1} ({ds1}) != {id2} ({ds2}; distinct numbered entities)",
            {"nk1": e1["nk"], "nk2": e2["nk"], "id1": id1, "id2": id2, "subkind": subkind},
            [e1["nk"], e2["nk"]], max_per_ent=2,
        ):
            cnt_num += 1
            if has_c:
                cyr_num += 1
    print(f"Added numbered-plant-or-branch: {cnt_num} (with_cyr={cyr_num})")

    # =========================================================================
    # NEGATIVE 4: parent-vs-distinct-subsidiary (20 pairs)
    # =========================================================================
    BRAND_QUERIES = [
        (["сбербанк", "sberbank"], "7707083893"),
        (["газпром", "gazprom"], "7736050003"),
        (["роснефт", "rosneft"], "7706107510"),
        (["втб", "vtb"], "7702070139"),
        (["алмаз-антей", "almaz-antey", "алмаз антей"], "7731084175"),
        (["ростех", "rostec"], "7704274402"),
        (["лукойл", "lukoil"], "7708004767"),
        (["новатэк", "новатек", "novatek"], "6316031581"),
        (["совкомбанк", "sovcombank"], "4401116480"),
        (["альфа-банк", "альфа банк", "alfa-bank", "alfa bank", "альфа страхование", "alfa insurance", "альфа директ", "альфа-лизинг"], "7728168971"),
        (["уралвагонзавод", "uralvagonzavod"], "6623029538"),
        (["калашников", "kalashnikov"], "1832090230"),
        (["камаз", "kamaz"], "1650032058"),
        (["северсталь", "сєвєрсталь", "severstal"], "3528000597"),
        (["росатом", "rosatom"], "7706413348"),
        (["газпромбанк", "gazprombank"], "7744001497"),
        (["промсвязьбанк", "promsvyazbank"], "7744000912"),
    ]
    by_inn = {}
    for e in orgs:
        for inn in e["inns"]:
            by_inn[inn] = e

    cnt_ps = 0
    for brand_kws, parent_inn in BRAND_QUERIES:
        if cnt_ps >= TARGETS["parent-vs-distinct-subsidiary"]:
            break
        parent = by_inn.get(parent_inn)
        if not parent:
            continue
        # Parent name MUST explicitly contain one of its modern brand keywords (no Soviet-era old aliases!)
        p_names = [
            (ds, n) for ds, ns in parent["by_ds"].items() for n in ns
            if not has_homoglyph_corruption(n)[0] and len(n) <= 75
            and any(kw in n.lower() for kw in brand_kws[:4])
        ]
        if not p_names:
            continue
        subs = []
        for e in orgs:
            if e["nk"] == parent["nk"] or (e["inns"] & parent["inns"]) or (e["ogrns"] & parent["ogrns"]):
                continue
            for ds, ns in e["by_ds"].items():
                for n in ns:
                    nl = n.lower()
                    if any(re.search(r"(?:^|[\s\"«(/-])" + re.escape(kw), nl) for kw in brand_kws) and not has_homoglyph_corruption(n)[0] and 8 <= len(n) <= 85:
                        subs.append((e, ds, n))
                        break
                else:
                    continue
                break
        RNG.shuffle(subs)
        added_for_brand = 0
        for sub_e, sub_ds, sub_n in subs:
            if added_for_brand >= 2 or cnt_ps >= TARGETS["parent-vs-distinct-subsidiary"]:
                break
            sub_is_cyr = has_cyr(sub_n)
            cand_p = [x for x in p_names if (has_cyr(x[1]) == sub_is_cyr) or (cnt_ps % 3 == 0)]
            if not cand_p:
                cand_p = p_names
            cand_p.sort(key=lambda x: abs(len(x[1]) - 26))
            p_ds, p_n = cand_p[0]
            id1, id2 = primary_id_str(parent), primary_id_str(sub_e)
            sch = org_schema(parent, p_n, sub_n)
            qual = "WEAK" if (added_for_brand == 0 and cnt_ps < 12) else "MEDIUM"
            if try_add(
                sch, p_n, sub_n, False, qual, "parent-vs-distinct-subsidiary",
                f"{id1} ({p_ds}) != {id2} ({sub_ds}; parent vs distinct legal entity)",
                {"nk1": parent["nk"], "nk2": sub_e["nk"], "id1": id1, "id2": id2, "brand": brand_kws[0]},
                [parent["nk"], sub_e["nk"]], max_per_ent=2,
            ):
                added_for_brand += 1
                cnt_ps += 1
    print(f"Added parent-vs-distinct-subsidiary: {cnt_ps}")

    # =========================================================================
    # NEGATIVE 5: near-homonymous-org (45 pairs)
    # =========================================================================
    cnt_nho = 0
    ICONIC_NEG_INNS = [
        ("7831000122", "7707083893", "Bank Rossiya vs Sberbank of Russia"),
        ("7744001497", "5504036333", "Gazprombank vs Gazprom Neft"),
        ("7702060116", "4401116480", "Sovcomflot vs Sovcombank"),
        ("7702070139", "7750004150", "VTB Bank vs VEB.RF"),
        ("7725114488", "7744000912", "Rosselkhozbank vs Promsvyazbank"),
        ("7709129705", "7702000406", "Transkapitalbank vs Moscow Credit Bank"),
        ("7728168971", "7713056834", "Alfa-Bank vs Alfa Insurance"),
    ]
    for inn1, inn2, desc in ICONIC_NEG_INNS:
        e1, e2 = by_inn.get(inn1), by_inn.get(inn2)
        if e1 and e2 and e1["nk"] != e2["nk"]:
            ns1 = [(ds, n) for ds, ns in e1["by_ds"].items() for n in ns if not has_homoglyph_corruption(n)[0] and 6 <= len(n) <= 65]
            ns2 = [(ds, n) for ds, ns in e2["by_ds"].items() for n in ns if not has_homoglyph_corruption(n)[0] and 6 <= len(n) <= 65]
            if ns1 and ns2:
                ns1.sort(key=lambda x: abs(len(x[1]) - 22))
                ns2.sort(key=lambda x: abs(len(x[1]) - 22))
                ds1, n1 = ns1[0]
                ds2, n2 = ns2[0]
                id1, id2 = primary_id_str(e1), primary_id_str(e2)
                if try_add(
                    "Company", n1, n2, False, "STRONG", "near-homonymous-org",
                    f"{id1} ({ds1}) != {id2} ({ds2}; {desc})",
                    {"nk1": e1["nk"], "nk2": e2["nk"], "id1": id1, "id2": id2, "desc": desc},
                    [e1["nk"], e2["nk"]], max_per_ent=2,
                ):
                    cnt_nho += 1

    bank_ents = []
    for e in orgs:
        if "ru_cbr_banks" in e["by_ds"]:
            all_n = [(ds, n) for ds, ns in e["by_ds"].items() for n in ns if not has_homoglyph_corruption(n)[0] and 6 <= len(n) <= 75]
            cyr_b = [(ds, n) for ds, n in all_n if has_cyr(n) and not has_lat(n)]
            lat_b = [(ds, n) for ds, n in all_n if has_lat(n) and not has_cyr(n)]
            if cyr_b or lat_b:
                bank_ents.append((e, cyr_b, lat_b))

    bank_pairs = []
    for i in range(len(bank_ents)):
        for j in range(i + 1, len(bank_ents)):
            e1, c1, l1 = bank_ents[i]
            e2, c2, l2 = bank_ents[j]
            if (e1["inns"] & e2["inns"]) or (e1["ogrns"] & e2["ogrns"]):
                continue
            n1_opt = (l1[0] if l1 else c1[0])
            n2_opt = (c2[0] if c2 else l2[0])
            core1 = simple_cyr_to_lat(strip_legal(n1_opt[1]))
            core2 = simple_cyr_to_lat(strip_legal(n2_opt[1]))
            sc = SequenceMatcher(None, core1, core2).ratio()
            if 0.56 <= sc <= 0.84:
                bank_pairs.append((sc, e1, n1_opt, e2, n2_opt))
    bank_pairs.sort(key=lambda x: -x[0])

    for sc, e1, (ds1, n1), e2, (ds2, n2) in bank_pairs:
        if cnt_nho >= 22:
            break
        id1, id2 = primary_id_str(e1), primary_id_str(e2)
        qual = "STRONG" if sc < 0.68 else "MEDIUM"
        if try_add(
            "Company", n1, n2, False, qual, "near-homonymous-org",
            f"{id1} ({ds1}) != {id2} ({ds2}; distinct RU banks, core sim {sc:.2f})",
            {"nk1": e1["nk"], "nk2": e2["nk"], "id1": id1, "id2": id2, "core_sim": round(sc, 3)},
            [e1["nk"], e2["nk"]], max_per_ent=1,
        ):
            cnt_nho += 1

    STEM_BUCKETS = collections.defaultdict(list)
    STOP_STEMS = {"rossii", "rossiya", "russia", "russian", "moscow", "moskva", "moskovskii", "sankt", "peterburg", "sever", "yug", "vostok", "zapad", "tsentr", "center", "grupp", "group", "kompaniya", "company", "zavod", "plant", "institut", "institute", "nauchno", "proizvodstvennoe", "obedinenie", "predpriyatie", "torgovyi", "bank", "fond", "service", "servis", "sistem", "systems", "tekhnologii", "technologies", "invest", "holding", "kholding", "stroy", "stroi", "trans", "prom"}
    for e in orgs:
        if "ru_cbr_banks" in e["by_ds"]:
            continue
        picked_n = None
        for ds, ns in e["by_ds"].items():
            for n in ns:
                if not has_homoglyph_corruption(n)[0] and 10 <= len(n) <= 75 and not NUM_RE.search(n):
                    picked_n = (ds, n)
                    break
            if picked_n:
                break
        if not picked_n:
            continue
        ds, n = picked_n
        core = strip_legal(n)
        words = [w for w in re.findall(r"[a-z]+", simple_cyr_to_lat(core)) if len(w) >= 5 and w not in STOP_STEMS]
        if words:
            STEM_BUCKETS[words[0]].append((e, ds, n, simple_cyr_to_lat(core)))

    org_hom_cands = []
    for stem, lst in STEM_BUCKETS.items():
        if len(lst) < 2:
            continue
        sample = lst[:40]
        for i in range(len(sample)):
            for j in range(i + 1, len(sample)):
                e1, ds1, n1, c1 = sample[i]
                e2, ds2, n2, c2 = sample[j]
                if e1["nk"] == e2["nk"] or (e1["inns"] & e2["inns"]) or (e1["ogrns"] & e2["ogrns"]):
                    continue
                sc = SequenceMatcher(None, c1, c2).ratio()
                if 0.52 <= sc <= 0.82 and c1 != c2:
                    org_hom_cands.append((sc, stem, e1, ds1, n1, e2, ds2, n2))

    RNG.shuffle(org_hom_cands)
    org_hom_cands.sort(key=lambda x: (0 if (has_cyr(x[4]) != has_cyr(x[7])) else 1, -x[0]))
    for sc, stem, e1, ds1, n1, e2, ds2, n2 in org_hom_cands:
        if cnt_nho >= TARGETS["near-homonymous-org"]:
            break
        id1, id2 = primary_id_str(e1), primary_id_str(e2)
        sch = org_schema(e1, n1, n2)
        qual = "STRONG" if sc < 0.66 else "MEDIUM"
        if try_add(
            sch, n1, n2, False, qual, "near-homonymous-org",
            f"{id1} ({ds1}) != {id2} ({ds2}; shared stem {stem!r}, distinct orgs)",
            {"nk1": e1["nk"], "nk2": e2["nk"], "id1": id1, "id2": id2, "stem": stem, "core_sim": round(sc, 3)},
            [e1["nk"], e2["nk"]], max_per_ent=1,
        ):
            cnt_nho += 1
    print(f"Added near-homonymous-org: {cnt_nho}")

    # =========================================================================
    # NEGATIVE 6: vessel-near-name (10 pairs)
    # =========================================================================
    CIS_VESSEL_PREFIXES = ["VOLGO", "KAPITAN", "VLADIMIR", "NIKOLAY", "MEKHANIK", "POLA", "SCF", "NORTH", "BALTIC", "LADY"]
    v_by_pref = collections.defaultdict(list)
    for v in vessels.values():
        if len(v["imos"]) != 1:
            continue
        imo = next(iter(v["imos"]))
        for ds, ns in v["by_ds"].items():
            for n in ns:
                if has_homoglyph_corruption(n)[0] or len(n) > 45:
                    continue
                up = n.upper()
                for pref in CIS_VESSEL_PREFIXES:
                    if up.startswith(pref + " ") or up.startswith(pref + "-"):
                        v_by_pref[pref].append((v, imo, ds, n))
                        break
                else:
                    continue
                break
            else:
                continue
            break

    cnt_vneg = 0
    for pref in CIS_VESSEL_PREFIXES:
        if cnt_vneg >= TARGETS["vessel-near-name"]:
            break
        lst = v_by_pref.get(pref, [])
        if len(lst) < 2:
            continue
        RNG.shuffle(lst)
        added_pref = 0
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                if added_pref >= 2 or cnt_vneg >= TARGETS["vessel-near-name"]:
                    break
                v1, imo1, ds1, n1 = lst[i]
                v2, imo2, ds2, n2 = lst[j]
                if v1["nk"] == v2["nk"] or imo1 == imo2:
                    continue
                has_nums = bool(NUM_RE.search(n1) and NUM_RE.search(n2))
                qual = "MEDIUM" if has_nums else "STRONG"
                if try_add(
                    "Vessel", n1, n2, False, qual, "vessel-near-name",
                    f"IMO {imo1} ({ds1}) != IMO {imo2} ({ds2}; distinct vessels in {pref} fleet)",
                    {"nk1": v1["nk"], "nk2": v2["nk"], "imo1": imo1, "imo2": imo2, "prefix": pref},
                    [v1["nk"], v2["nk"]], max_per_ent=1,
                ):
                    added_pref += 1
                    cnt_vneg += 1
                    break
    print(f"Added vessel-near-name: {cnt_vneg}")

    return rows


def main() -> None:
    rows = build_all()
    pos = sum(1 for r in rows if r.is_match)
    neg = sum(1 for r in rows if not r.is_match)
    print(f"\n=== TOTAL BUILT: {len(rows)} pairs (pos={pos}, neg={neg}) ===")

    by_cat = collections.Counter((r.category, r.is_match) for r in rows)
    for (cat, m), cnt in sorted(by_cat.items()):
        print(f"  {cat:32s} match={str(m):5s} : {cnt}")

    by_qual = collections.Counter((r.quality, r.is_match) for r in rows)
    print("\nQuality distribution:")
    for (q, m), cnt in sorted(by_qual.items()):
        print(f"  {q:8s} match={str(m):5s} : {cnt}")

    by_schema = collections.Counter(r.schema for r in rows)
    print("\nSchema distribution:", dict(by_schema))

    rows.sort(key=lambda r: (not r.is_match, r.category, r.schema, r.name1, r.name2))

    csv_path = OUT_DIR / "cases.csv"
    fieldnames = ["case_group", "schema", "name1", "name2", "is_match", "quality", "category", "notes"]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\r\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "case_group": r.case_group,
                "schema": r.schema,
                "name1": r.name1,
                "name2": r.name2,
                "is_match": "true" if r.is_match else "false",
                "quality": r.quality,
                "category": r.category,
                "notes": r.notes,
            })

    prov_path = OUT_DIR / "provenance.json"
    with prov_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "case_group": CASE_GROUP,
                "total_pairs": len(rows),
                "positive_pairs": pos,
                "negative_pairs": neg,
                "datasets": [
                    "ua_nsdc_sanctions",
                    "ua_war_sanctions",
                    "us_ofac_sdn",
                    "eu_fsf",
                    "gb_fcdo_sanctions",
                    "ru_cbr_banks",
                ],
                "rows": [asdict(r) for r in rows],
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nWrote {csv_path} and {prov_path}")


if __name__ == "__main__":
    main()
