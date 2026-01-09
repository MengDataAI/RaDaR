

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple


# -------------------------
# IO
# -------------------------

def read_json(path: str | Path) -> Any:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


# -------------------------
# Sampling logic
# -------------------------

FREQ_PROB = {
    "Obligate (100%)": 1.0,
    "Very frequent (99-80%)": 1.0,
    "Frequent (79-30%)": (0.30, 0.79),
    "Occasional (29-5%)": (0.05, 0.29),
    "Very rare (<4-1%)": (0.01, 0.04),
    "Excluded (0%)": 0.0,
}

KEY_FREQ_BUCKETS = {
    "Obligate (100%)",
    "Very frequent (99-80%)",
    "Frequent (79-30%)",
}


def _unique_preserve_order(items: Sequence[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for x in items:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _sample_prob(freq_label: str, rng: random.Random) -> float:
    v = FREQ_PROB.get(freq_label, (0.05, 0.29))  # fallback
    if isinstance(v, tuple):
        lo, hi = float(v[0]), float(v[1])
        return rng.uniform(lo, hi)
    return float(v)


def build_hpo_maps(hpo_meta_path: str) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    meta = read_json(hpo_meta_path)
    hpo_id_to_term: Dict[str, str] = {}
    hpo_id_to_parents: Dict[str, List[str]] = {}
    for item in meta:
        hid = str(item.get("HPOID", ""))
        name = str(item.get("Name", ""))
        fathers = item.get("father") or []
        if hid:
            hpo_id_to_term[hid] = name
            hpo_id_to_parents[hid] = [str(x) for x in fathers if x]
    return hpo_id_to_term, hpo_id_to_parents


def find_all_descendants_terms(hpo_meta_path: str, root_hpo_id: str) -> Set[str]:
    meta = read_json(hpo_meta_path)
    children_map: Dict[str, List[str]] = {}
    id_to_name: Dict[str, str] = {}

    for item in meta:
        hid = str(item.get("HPOID", ""))
        id_to_name[hid] = str(item.get("Name", ""))
        for parent in item.get("father") or []:
            parent = str(parent)
            children_map.setdefault(parent, []).append(hid)

    stack = [root_hpo_id]
    seen: Set[str] = set()
    while stack:
        cur = stack.pop()
        for ch in children_map.get(cur, []):
            if ch in seen:
                continue
            seen.add(ch)
            stack.append(ch)

    return {id_to_name.get(hid, "") for hid in seen if id_to_name.get(hid, "")}


def process_age_of_onset(age_of_onset: Any, rng: random.Random) -> str:
    if not age_of_onset:
        return "Unknown"

    if isinstance(age_of_onset, str):
        cats = [age_of_onset]
    elif isinstance(age_of_onset, list):
        cats = [str(x) for x in age_of_onset if x]
    else:
        cats = [str(age_of_onset)]

    if not cats:
        return "Unknown"

    cat = rng.choice(cats)
    if cat == "Adolescent":
        return f"{rng.randint(12, 18)} years old"
    if cat == "Adult":
        return f"{rng.randint(19, 65)} years old"
    if cat == "Childhood":
        return f"{rng.randint(2, 11)} years old"
    if cat == "Elderly":
        return f"{rng.randint(65, 85)} years old"
    if cat == "Infancy":
        return f"{rng.randint(1, 23)} months old"
    if cat == "Neonatal":
        return "Newborn"
    if cat == "Prenatal":
        return "Prenatal (detected in utero)"
    return str(cat)


def build_relationships_from_orpha(
    diseases: List[Dict[str, Any]],
    hpo_id_to_term: Dict[str, str],
    *,
    drop_excluded: bool = True,
) -> Dict[str, List[str]]:

    rel: Dict[str, List[str]] = {}
    for dis in diseases:
        orpha_code = str(dis.get("OrphaCode", dis.get("OrphanetID", "")) or "")
        if not orpha_code:
            continue

        terms: List[str] = []
        for phe in (dis.get("HPOList") or []):
            if drop_excluded and str(phe.get("HPOFrequency", "")) == "Excluded (0%)":
                continue

            term = str(phe.get("HPOTerm", "") or "")
            if not term:
                hid = str(phe.get("HPOId", "") or "")
                term = hpo_id_to_term.get(hid, "")
            if term:
                terms.append(term)

        rel[orpha_code] = _unique_preserve_order(terms)

    return rel


def sample_phenotypes_for_disease(
    *,
    disease: Dict[str, Any],
    relationships: Dict[str, List[str]],
    inheritance_terms: Set[str],
    hpo_id_to_term: Dict[str, str],
    hpo_id_to_parents: Dict[str, List[str]],
    gen_num: int,
    max_key: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    hpo_list = disease.get("HPOList") or []
    disease_code = str(disease.get("OrphaCode", disease.get("OrphanetID", "")) or "")

    exclude_terms: List[str] = []
    for it in hpo_list:
        if str(it.get("HPOFrequency", "")) == "Excluded (0%)":
            term = str(it.get("HPOTerm", "") or "")
            if not term:
                term = hpo_id_to_term.get(str(it.get("HPOId", "") or ""), "")
            if term:
                exclude_terms.append(term)

    key_candidates: List[str] = []
    for it in hpo_list:
        term = str(it.get("HPOTerm", "") or "")
        if not term:
            term = hpo_id_to_term.get(str(it.get("HPOId", "") or ""), "")
        freq = str(it.get("HPOFrequency", ""))
        if term and freq in KEY_FREQ_BUCKETS:
            key_candidates.append(term)
    key_candidates = _unique_preserve_order(key_candidates)

    samples: List[Dict[str, Any]] = []
    for _ in range(gen_num):
        sampled_terms: List[str] = []
        obfuscations: List[Dict[str, Any]] = []

        # 1) probabilistic phenotype sampling
        for phe in hpo_list:
            freq_label = str(phe.get("HPOFrequency", ""))
            p = _sample_prob(freq_label, rng)
            if rng.random() <= p:
                hid = str(phe.get("HPOId", "") or "")
                term = str(phe.get("HPOTerm", "") or "") or hpo_id_to_term.get(hid, "")
                if term:
                    sampled_terms.append(term)

                # record parent for possible obfuscation
                parents = hpo_id_to_parents.get(hid, [])
                if parents:
                    parent_id = rng.choice(parents)
                    parent_term = hpo_id_to_term.get(parent_id, "")
                    if parent_term:
                        obfuscations.append(
                            {"HPOId": parent_id, "HPOTerm": parent_term, "Origin": {"HPOId": hid, "HPOTerm": term}}
                        )

        sampled_terms = _unique_preserve_order(sampled_terms)

        # 2) sample key phenotypes
        if key_candidates:
            mid = max(1, len(key_candidates) // 2)
            n_key = min(len(key_candidates), max_key, mid)
            key_phens = rng.sample(key_candidates, n_key)
        else:
            key_phens = []
        key_phens = _unique_preserve_order(key_phens)

        left_terms = [t for t in sampled_terms if t not in set(key_phens)]

        # 3) confusion phenotypes
        confusion_out: List[str] = []
        if len(left_terms) >= 2 and relationships:
            k = min(3, max(1, len(left_terms) // 8))
            confusion_candidates: List[Dict[str, str]] = []

            for origin_term in left_terms:
                related_codes = [
                    code for code, phs in relationships.items()
                    if origin_term in phs and code != disease_code
                ]
                if not related_codes:
                    continue

                other_code = rng.choice(related_codes)
                cand_terms = [
                    t for t in relationships.get(other_code, [])
                    if t not in left_terms
                    and t not in inheritance_terms
                    and t not in exclude_terms
                ]
                cand_terms = [t for t in cand_terms if t]
                if not cand_terms:
                    continue

                confusion_candidates.append({"origin": origin_term, "confused": rng.choice(cand_terms)})

            if confusion_candidates:
                picked = rng.sample(confusion_candidates, min(k, len(confusion_candidates)))
                origins = {x["origin"] for x in picked}
                left_terms = [t for t in left_terms if t not in origins]
                confusion_out = [x["confused"] for x in picked]

        confusion_out = _unique_preserve_order(confusion_out)

        # 4) obfuscation phenotypes
        obfusc_out: List[str] = []
        if len(left_terms) >= 2 and obfuscations:
            k = min(3, max(1, len(left_terms) // 8))
            valid = [o for o in obfuscations if o.get("Origin", {}).get("HPOTerm") in set(left_terms)]
            if valid:
                picked = rng.sample(valid, min(k, len(valid)))
                origins = {o.get("Origin", {}).get("HPOTerm") for o in picked}
                left_terms = [t for t in left_terms if t not in origins]
                obfusc_out = [str(o.get("HPOTerm", "")) for o in picked if o.get("HPOTerm")]

        obfusc_out = _unique_preserve_order(obfusc_out)

        # 5) dropout variants
        n_keep_50 = int(0.5 * len(left_terms))
        n_keep_80 = int(0.8 * len(left_terms))
        dropout05 = rng.sample(left_terms, n_keep_50) if n_keep_50 > 0 else []
        dropout02 = rng.sample(left_terms, n_keep_80) if n_keep_80 > 0 else []

        # 6) final left phenotypes for case generation
        final_left = rng.choice([left_terms, dropout02, dropout05]) if left_terms else []
        final_left = _unique_preserve_order(final_left)

        samples.append(
            {
                "AgeOfOnset": process_age_of_onset(disease.get("age_of_onset"), rng),
                "Key phenotypes": key_phens,
                "Left Phenotypes": left_terms,
                "dropout_0.5_phenotypes": dropout05,
                "dropout_0.2_phenotypes": dropout02,
                "final_left_keyphenotypes": final_left,
                "Confusion": confusion_out,
                "Obfuscation": obfusc_out,
            }
        )

    return samples


def sample_dataset(
    *,
    orpha_path: str,
    hpo_meta_path: str,
    gen_num: int,
    max_key: int,
    seed: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)

    diseases = read_json(orpha_path)

    hpo_id_to_term, hpo_id_to_parents = build_hpo_maps(hpo_meta_path)

    inheritance_terms = find_all_descendants_terms(hpo_meta_path, root_hpo_id="HP:0000005")

    relationships = build_relationships_from_orpha(diseases, hpo_id_to_term, drop_excluded=True)

    out: List[Dict[str, Any]] = []
    for dis in diseases:
        disease_name = str(dis.get("Name", ""))
        orphanet_id = str(dis.get("OrphaCode", dis.get("OrphanetID", "")) or "")

        samples = sample_phenotypes_for_disease(
            disease=dis,
            relationships=relationships,
            inheritance_terms=inheritance_terms,
            hpo_id_to_term=hpo_id_to_term,
            hpo_id_to_parents=hpo_id_to_parents,
            gen_num=gen_num,
            max_key=max_key,
            rng=rng,
        )

        disease_entry: Dict[str, Any] = {"Disease": disease_name, "OrphanetID": orphanet_id}
        for i, s in enumerate(samples, start=1):
            disease_entry[f"sample{i}"] = s
        out.append(disease_entry)

    return out


# -------------------------
# CLI
# -------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Phenotype sampling")
    ap.add_argument("--orpha", required=True, help="Orpha disease JSON (with HPOList)")
    ap.add_argument("--hpo-meta", required=True, help="HPO_meta.json")
    ap.add_argument("--out", required=True, help="Output samples.json")
    ap.add_argument("--gen-num", type=int, default=15)
    ap.add_argument("--max-key", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dataset = sample_dataset(
        orpha_path=args.orpha,
        hpo_meta_path=args.hpo_meta,
        gen_num=args.gen_num,
        max_key=args.max_key,
        seed=args.seed,
    )
    write_json(args.out, dataset, indent=2)


if __name__ == "__main__":
    main()
