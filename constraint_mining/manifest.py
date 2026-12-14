"""Build the population manifest used by the constraint miners (Section 4.2.1).

The manifest assigns sampled rows of each population (benign, malware,
transformed, nonfunctional) to discovery / validation / test partitions
(60/20/20 in the paper's configs). Two builders, one per feature set:

  EMBER-v2 (SOREL-20M): build_manifest_v2 samples each population uniformly
      and splits it by position.
  EMBER-v3 (EMBER2024): build_manifest_v3 samples labelled benign/malware rows
      from the EMBER2024 memmaps and assigns whole lineages to partitions.

Both are seeded by the config's ``seed``. Output columns include
population, split, source_row and the feature file the row comes from.

Usage:
    python -m constraint_mining.manifest --feature-version 2 \
        --config configs/mining/ember_v2.json --out data/ember_v2/population_manifest.csv
    python -m constraint_mining.manifest --feature-version 3 --allow-unverified \
        --config configs/mining/ember_v3.json --out data/ember_v3/population_manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .io import read_config, read_features, read_labels, read_metadata, write_csv, write_json


# ======================================================================
# EMBER-v3: lineage-aware sampling
# ======================================================================

POPULATIONS = ('benign', 'malware', 'transformed', 'nonfunctional')
FIELDS = ['population','source_row','sample_id','lineage_id','split',
          'transformation','failure_reason','functional_verified','source_features']
TRUTHY = {'1', 'true', 'yes', 'verified', 'pass', 'passed'}


def _identity(value):
    return str(value).strip() if value is not None else ''


def _eligible(name, spec, x, y, metadata, allow_unverified):
    if name in ('benign', 'malware'):
        if y is None:
            raise ValueError(f'{name}: label file is required')
        desired = 0 if name == 'benign' else 1
        if int(spec.get('label_value', desired)) != desired:
            raise ValueError(f'{name}: label_value must be {desired}')
        return np.flatnonzero(y == desired)
    if name == 'transformed':
        if metadata is None:
            if not allow_unverified:
                raise ValueError('transformed: provide row-aligned metadata with functional_verified and lineage_id; '
                                 'or opt into --allow-unverified for exploratory preparation only')
            return np.arange(len(x), dtype=np.int64)
        accepted = np.fromiter((str(row.get('functional_verified','')).strip().lower() in TRUTHY
                                for row in metadata), dtype=bool, count=len(metadata))
        if not accepted.any() and not allow_unverified:
            raise ValueError('transformed: no rows have verified functional status')
        return np.flatnonzero(accepted) if not allow_unverified else np.arange(len(x),dtype=np.int64)
    return np.arange(len(x),dtype=np.int64)


def _split_groups(records, fractions, seed):
    """Assign whole lineages to splits with greedy population-aware balance."""
    groups = defaultdict(list)
    for r in records:
        groups[r['lineage_id']].append(r)
    names = list(fractions)
    targets = {p: {s: sum(r['population']==p for r in records)*fractions[s]
                   for s in names} for p in POPULATIONS}
    counts = {p: Counter() for p in POPULATIONS}
    # Deterministic lineage ordering and seed-dependent tie breaking.
    def hashed(lineage):
        return hashlib.blake2b(f'{seed}:{lineage}'.encode(),digest_size=16).digest()
    lineages = sorted(groups,key=hashed)
    for lineage in lineages:
        member = groups[lineage]
        per_pop = Counter(r['population'] for r in member)
        def score(split):
            return sum((counts[p][split]+n-targets[p][split])**2-
                       (counts[p][split]-targets[p][split])**2 for p,n in per_pop.items())
        chosen = min(names,key=lambda s:(score(s),names.index(s)))
        for r in member: r['split']=chosen
        for p,n in per_pop.items(): counts[p][chosen]+=n
    return {p:dict(counts[p]) for p in POPULATIONS}, len(groups)


def build_manifest_v3(config_path, outdir, allow_unverified=False, sha256=False):
    config_path=Path(config_path)
    cfg=read_config(config_path)
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    seed=int(cfg['seed']); rng=np.random.default_rng(seed)
    records=[]; sources={}; warnings=[]
    budgets=cfg.get('sample_sizes',{})
    for pop in POPULATIONS:
        spec=cfg['populations'][pop]
        x=read_features(spec,int(cfg['dimension']))
        y=read_labels(spec,len(x))
        metadata=read_metadata(spec,len(x))
        indices=_eligible(pop,spec,x,y,metadata,allow_unverified)
        target=int(budgets.get(pop,cfg.get('samples_per_population',100000)))
        if target<1: raise ValueError(f'{pop}: target must be positive')
        if len(indices)<target:
            if not bool(cfg.get('allow_smaller_populations',False)):
                raise ValueError(f'{pop}: {len(indices)} eligible, requested {target}; '
                                 'set allow_smaller_populations=true for available-only sampling')
            warnings.append(f'{pop}: sampled {len(indices)} of requested {target}')
        take=min(target,len(indices))
        selection=np.sort(rng.choice(indices,size=take,replace=False))
        # Recorded file metadata; full hashing is opt-in because feature memmaps are very large.
        path=Path(spec['features'])
        stat=path.stat()
        sources[pop]={'features':str(path.resolve()),'available_rows':int(len(x)),
                      'eligible_rows':int(len(indices)),'selected_rows':take,
                      'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,
                      'format':spec['format'],'dtype':str(x.dtype)}
        if sha256:
            from .io import file_sha256
            sources[pop]['sha256']=file_sha256(path)
        if pop in ('transformed','nonfunctional') and metadata is None:
            warnings.append(f'{pop}: metadata unavailable; synthetic row identifiers only; cross-source lineage isolation NOT VERIFIED')
        if pop=='transformed' and allow_unverified:
            warnings.append('transformed: functionality filtering bypassed; DO NOT label this set verified functional')
        for index in selection:
            i=int(index)
            md=metadata[i] if metadata is not None else {}
            lineage=_identity(md.get('lineage_id'))
            if not lineage:
                if pop in ('transformed','nonfunctional') and not allow_unverified:
                    raise ValueError(f'{pop} row {i}: missing lineage_id')
                # Opaque fallback is NOT a cross-source lineage guarantee.
                lineage=f'UNVERIFIED:{pop}:{i}'
            sample=_identity(md.get('sample_id')) or f'{pop}:{i}'
            records.append({'population':pop,'source_row':i,'sample_id':sample,
                            'lineage_id':lineage,'split':'',
                            'transformation':_identity(md.get('transformation')),
                            'failure_reason':_identity(md.get('failure_reason')),
                            'functional_verified':_identity(md.get('functional_verified')),
                            'source_features':str(path.resolve())})
        print(f'{pop}: available={len(x):,} eligible={len(indices):,} selected={take:,}',flush=True)
    if any(r['lineage_id'].startswith('UNVERIFIED:') for r in records):
        warnings.append('Row-derived lineage IDs cannot detect shared binary origins or leakage')
    counts,n_lineages=_split_groups(records,cfg['splits'],seed)
    records.sort(key=lambda r:(r['population'],r['source_row']))
    write_csv(outdir/'manifest.csv',records,FIELDS)
    audit={'seed':seed,'dimension':int(cfg['dimension']),'n_selected':len(records),
           'n_lineages':n_lineages,'split_counts':counts,'sources':sources,
           'warnings':sorted(set(warnings)),
           'method':'uniform sampling without replacement per population; deterministic group-based partitioning',
           'dataset_schema_verified':False,
           'functionality_verified': bool('functional_verified' in cfg['populations']['transformed'].get('required_metadata', []) and not allow_unverified),
           'exploratory_only': bool(allow_unverified),
           'lineage_isolation_verified':not any(r['lineage_id'].startswith('UNVERIFIED:') for r in records)}
    write_json(outdir/'audit.json',audit)
    write_json(outdir/'config_snapshot.json',cfg)
    print('Wrote',outdir/'manifest.csv');print('Split counts:',json.dumps(counts))
    if warnings:print('WARNINGS:',*sorted(set(warnings)),sep='\n - ')
    return audit


# ======================================================================
# EMBER-v2: uniform sampling, positional split
# ======================================================================

def build_manifest_v2(config: str | Path, output: str | Path | None = None) -> Path:
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    rng = np.random.default_rng(cfg["seed"])
    dimension = cfg["dimension"]

    output = Path(output or cfg["pipeline"]["manifest"])
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output.with_suffix(".summary.json")

    records, summary = [], {}
    for population in POPULATIONS:
        spec = cfg["populations"][population]
        path = Path(spec["features"])
        X = np.load(path, mmap_mode="r", allow_pickle=False)
        assert X.ndim == 2 and X.shape[1] == dimension, f"{path}: bad shape {X.shape}"
        assert X.shape[0] == spec["rows"], f"{path}: {X.shape[0]} rows, config says {spec['rows']}"
        assert X.dtype == np.float32, f"{path}: expected float32, got {X.dtype}"

        eligible = len(X)
        requested = cfg.get("sample_sizes", {}).get(population, cfg["samples_per_population"])
        if eligible < requested and not cfg.get("allow_smaller_populations", False):
            raise ValueError(f"{population}: insufficient samples")
        selected_count = min(eligible, requested)
        selected = rng.choice(eligible, size=selected_count, replace=False)

        n_discovery = int(selected_count * cfg["splits"]["discovery"])
        n_validation = int(selected_count * cfg["splits"]["validation"])
        split_indices = {
            "discovery": selected[:n_discovery],
            "validation": selected[n_discovery:n_discovery + n_validation],
            "test": selected[n_discovery + n_validation:],
        }

        summary[population] = {"eligible": eligible, "selected": selected_count}
        for split, indices in split_indices.items():
            summary[population][split] = len(indices)
            for idx in indices:
                records.append({"population": population, "split": split,
                                "source_row": int(idx), "feature_path": str(path)})
        print(f"{population:15s} eligible={eligible:,} selected={selected_count:,}")

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["population", "split", "source_row", "feature_path"])
        writer.writeheader()
        writer.writerows(records)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Manifest: {output} ({len(records):,} rows)")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feature-version", type=int, choices=(2, 3), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True, help="output manifest CSV")
    parser.add_argument("--allow-unverified", action="store_true",
                        help="v3 only: allow transformed rows without functionality metadata")
    parser.add_argument("--sha256", action="store_true", help="v3 only: hash source files")
    args = parser.parse_args()
    out = Path(args.out)
    if args.feature_version == 2:
        build_manifest_v2(args.config, out)
    else:
        build_manifest_v3(args.config, out.parent, args.allow_unverified, args.sha256)
        written = out.parent / "manifest.csv"
        if written != out:
            written.replace(out)


if __name__ == "__main__":
    main()
