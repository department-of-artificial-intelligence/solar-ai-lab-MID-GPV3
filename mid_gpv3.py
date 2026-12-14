import argparse
import csv
import json
import operator
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

import numpy as np


SUFFIX = "_MID.csv"
SECTORS = 12
BINS = 12
DIM = SECTORS * BINS
FORMAT_VERSION = 2
PARTITIONS = ("train", "validation", "test")
FEATURES = [
    "cosine",
    "local_cosine",
    "neighbor_jaccard",
    "top20_support",
    "local_density",
    "rank_prior",
    "sector_energy_match",
    "reciprocal_query",
    "local_density_relative",
    "mutual_neighbor_ratio",
]
COSINE = ("v", 0)
CUTOFF = 10
MAX_NODES = 60
MAX_DEPTH = 8


def descriptor(path):
    path = Path(path)
    if not path.name.endswith(SUFFIX):
        raise ValueError(f"Expected a *{SUFFIX} file")
    values = np.loadtxt(path, delimiter=",", dtype=np.float32).ravel()
    if values.size != DIM or not np.isfinite(values).all():
        raise ValueError(f"Expected {DIM} finite values")
    norm = np.linalg.norm(values.astype(np.float64))
    if norm <= 1e-12:
        raise ValueError("Zero descriptor")
    return (values / norm).astype(np.float32)


def image_id(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    path = Path(str(value).replace("\\", "/").removesuffix(SUFFIX))
    year = path.name[:4]
    if path.parent.name in ("Q1", "Q2", "Q3", "Q4") and year.isdigit():
        return f"{year}/{path.parent.name}/{path.name}"
    return path.as_posix()


def timestamp(identifier):
    try:
        date = datetime.strptime(Path(identifier).name, "%Y_%m_%d_%H_%M_%S")
    except ValueError as exc:
        raise ValueError(f"Expected YYYY_MM_DD_HH_MM_SS in {identifier}") from exc
    return int(date.replace(tzinfo=timezone.utc).timestamp())


class Database:
    def __init__(self, folder):
        self.root = Path(folder).expanduser().resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)

        self.ids = []
        self.paths = []
        self.id_to_row = {}
        vectors = []
        skipped = 0
        for path in sorted(self.root.rglob(f"*{SUFFIX}")):
            try:
                vector = descriptor(path)
            except (OSError, ValueError) as exc:
                skipped += 1
                if skipped <= 10:
                    print(f"Skipping {path}: {exc}", file=sys.stderr)
                continue

            identifier = image_id(path.relative_to(self.root))
            if identifier in self.id_to_row:
                raise ValueError(f"Duplicate MID identifier: {identifier}")
            self.id_to_row[identifier] = len(vectors)
            self.ids.append(identifier)
            self.paths.append(path)
            vectors.append(vector)

        if len(vectors) < 4:
            raise ValueError(f"Need at least four valid *{SUFFIX} files in {self.root}")
        self.vectors = np.stack(vectors)
        print(f"Loaded {len(vectors)} MID descriptors, skipped {skipped}.")

    def query_row(self, path):
        path = Path(path).expanduser().resolve()
        if path.is_relative_to(self.root):
            return self.id_to_row.get(image_id(path.relative_to(self.root)))
        identifier = image_id(path)
        if identifier in self.id_to_row:
            return self.id_to_row[identifier]
        matches = [i for i, file in enumerate(self.paths) if file.name == path.name]
        return matches[0] if len(matches) == 1 else None


def chronological_split(times, gap_hours):
    days = np.unique(times // 86400)
    if len(days) < 5:
        raise ValueError("Chronological splitting requires at least five distinct days")
    first = days[int(0.6 * len(days))] * 86400
    second = days[int(0.8 * len(days))] * 86400
    gap = int(gap_hours * 3600)
    return (
        np.flatnonzero(times < first - gap),
        np.flatnonzero((times >= first + gap) & (times < second - gap)),
        np.flatnonzero(times >= second + gap),
    )


def load_splits(folder, id_to_row, trust_splits):
    galleries = []
    used = set()
    for name in ("train", "val", "test"):
        path = folder / f"{name}.npy"
        try:
            values = np.load(path, allow_pickle=trust_splits)
        except ValueError as exc:
            if "allow_pickle=False" in str(exc):
                raise ValueError(
                    f"{path} contains objects. Use --trust-splits only for trusted files."
                ) from exc
            raise
        if values.ndim != 1:
            raise ValueError(f"Expected a one-dimensional array of IDs in {path}")
        ids = [image_id(value) for value in values]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate IDs in {path}")
        overlap = used.intersection(ids)
        if overlap:
            raise ValueError(f"{path} overlaps an earlier split at {min(overlap)}")
        used.update(ids)

        missing = [key for key in ids if key not in id_to_row]
        if missing:
            message = f"{path}: {len(missing)} missing MID descriptors, including {missing[0]}"
            if name != "test":
                raise ValueError(message)
            print(f"Warning: {message}. Skipping missing test IDs.", file=sys.stderr)
        galleries.append(np.array([id_to_row[key] for key in ids if key in id_to_row], dtype=int))
    return galleries


def shortlist(query, gallery, rows, pool, exclude=None):
    similarities = gallery @ query
    if exclude is not None:
        similarities[rows == exclude] = -np.inf
    order = np.lexsort((rows, -similarities))
    order = order[np.isfinite(similarities[order])][:pool]
    return order, np.clip(similarities[order], -1, 1)


def scale01(values):
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-8:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0, 1)


def sector_energy(vectors):
    blocks = vectors.reshape(-1, SECTORS, BINS)
    return (blocks ** 2).sum(axis=2)


def ranking_features(query, candidates, cosine, graph_k):
    count = len(candidates)
    k = min(graph_k, count)
    points = np.vstack((query, candidates))
    similarities = np.clip(points @ points.T, -1, 1)
    np.fill_diagonal(similarities, -np.inf)
    neighbors = np.argsort(-similarities, axis=1, kind="stable")[:, :k]
    adjacent = np.zeros_like(similarities, dtype=bool)
    np.put_along_axis(adjacent, neighbors, True, axis=1)

    from_query = adjacent[0, 1:]
    to_query = adjacent[1:, 0]
    shared = (adjacent[1:, 1:] & from_query).sum(axis=1)
    union = 2 * k - from_query - to_query - shared
    jaccard = shared / np.maximum(1, union)
    reciprocal = from_query & to_query
    mutual = (adjacent & adjacent.T)[1:].sum(axis=1) / k
    density = np.take_along_axis(similarities[1:], neighbors[1:], axis=1).mean(axis=1)

    positions = np.arange(count)
    top = min(20, count)
    support = adjacent[1:, 1:top + 1].sum(axis=1) / (top - (positions < top))
    rank_prior = 1 - positions / (count - 1)
    energy = sector_energy(points)
    agreement = np.clip(1 - 0.5 * np.abs(energy[1:] - energy[0]).sum(axis=1), 0, 1)
    features = np.column_stack((
        cosine, scale01(cosine), jaccard, support, density, rank_prior,
        agreement, reciprocal, scale01(density), mutual,
    )).astype(np.float32)

    pairs = similarities[1:, 1:]
    off_diagonal = ~np.eye(count, dtype=bool)
    pairs[off_diagonal] = scale01(pairs[off_diagonal])
    np.fill_diagonal(pairs, 0)
    return features, pairs


def temporal_grades(delta_seconds):
    minutes = np.array([30, 60, 180])
    return (3 - np.searchsorted(minutes * 60, np.abs(delta_seconds))).astype(np.int8)


@dataclass
class Examples:
    ids: list[str]
    features: np.ndarray
    pairs: np.ndarray
    grades: np.ndarray
    ideal: np.ndarray
    relevant: np.ndarray
    discount: np.ndarray


def make_examples(db, times, rows, count, pool, graph_k, rng):
    queries = rng.sample(rows.tolist(), min(count, len(rows)))
    gallery = db.vectors[rows]
    gallery_times = times[rows]
    n = len(queries)
    k = min(CUTOFF, pool)
    discount = 1 / np.log2(np.arange(2, k + 2))
    features = np.empty((n, pool, len(FEATURES)), dtype=np.float32)
    pairs = np.empty((n, pool, pool), dtype=np.float32)
    grades = np.empty((n, pool), dtype=np.int8)
    ideal = np.empty(n)
    relevant = np.empty(n, dtype=int)

    for i, row in enumerate(queries):
        query = db.vectors[row]
        order, cosine = shortlist(query, gallery, rows, pool, exclude=row)
        features[i], pairs[i] = ranking_features(query, gallery[order], cosine, graph_k)
        all_grades = temporal_grades(gallery_times - times[row])
        all_grades[rows == row] = 0
        grades[i] = all_grades[order]
        relevant[i] = np.count_nonzero(all_grades)
        best_grades = np.sort(all_grades)[::-1][:k]
        ideal[i] = np.dot(2.0 ** best_grades - 1, discount)

    ids = [db.ids[row] for row in queries]
    return Examples(ids, features, pairs, grades, ideal, relevant, discount)


def protected_divide(left, right):
    left, right = np.broadcast_arrays(left, right)
    return np.divide(left, right, out=np.ones(left.shape), where=np.abs(right) > 1e-6)


BINARY = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": protected_divide,
    "min": np.minimum,
    "max": np.maximum,
}
UNARY = {"neg": operator.neg, "abs": np.abs}
OPERATORS = (*BINARY, *UNARY)


def expression(tree):
    op, *args = tree
    if op == "v":
        return FEATURES[args[0]]
    if op == "c":
        return str(args[0])
    return f"{op}({', '.join(map(expression, args))})"


def scores(tree, features):
    def compute(node):
        op = node[0]
        if op == "v":
            return features[..., node[1]]
        if op == "c":
            return float(node[1])
        left = compute(node[1])
        if op in UNARY:
            return UNARY[op](left)
        return BINARY[op](left, compute(node[2]))

    with np.errstate(all="ignore"):
        values = np.broadcast_to(compute(tree), features.shape[:-1])
        values = np.nan_to_num(values, nan=-1e6, posinf=1e6, neginf=-1e6)
        return np.clip(values, -1e6, 1e6)


def random_tree(rng, depth=3):
    if depth <= 0 or rng.random() < 0.3:
        if rng.random() < 0.85:
            return ("v", rng.randrange(len(FEATURES)))
        return ("c", round(rng.uniform(-2, 2), 4))
    op = rng.choice(OPERATORS)
    left = random_tree(rng, depth - 1)
    if op in UNARY:
        return (op, left)
    return (op, left, random_tree(rng, depth - 1))


def branches(tree, path=()):
    yield path, tree
    if tree[0] in OPERATORS:
        for index, child in enumerate(tree[1:], 1):
            yield from branches(child, path + (index,))


def tree_size(tree):
    return sum(1 for _ in branches(tree))


def tree_depth(tree):
    return 1 + max(len(path) for path, _ in branches(tree))


def replace_branch(tree, path, branch):
    if not path:
        return branch
    index = path[0]
    child = replace_branch(tree[index], path[1:], branch)
    return tree[:index] + (child,) + tree[index + 1:]


def vary(parent, rng, donor=None):
    path, _ = rng.choice(list(branches(parent)))
    if donor is None:
        branch = random_tree(rng, depth=2)
    else:
        _, branch = rng.choice(list(branches(donor)))
    child = replace_branch(parent, path, branch)
    if tree_depth(child) > MAX_DEPTH or tree_size(child) > MAX_NODES:
        return parent
    return child


def safe_ratio(values, totals):
    return np.divide(values, totals, out=np.full(totals.shape, np.nan), where=totals > 0)


def top_ranks(tree, data):
    values = scores(tree, data.features)
    return np.argsort(-values, axis=1, kind="stable")[:, :len(data.discount)]


def ndcg(selected, data):
    gain = ((2.0 ** selected - 1) * data.discount).sum(axis=1)
    return safe_ratio(gain, data.ideal)


def coherence(order, data):
    weights = data.discount / data.discount.sum()
    query_similarity = np.take_along_axis(data.features[:, :, 1], order, axis=1)
    rows = np.arange(len(order))[:, None, None]
    pairs = data.pairs[rows, order[:, :, None], order[:, None, :]]
    pair_weights = np.outer(weights, weights)
    np.fill_diagonal(pair_weights, 0)
    cohesion = (pairs * pair_weights).sum(axis=(1, 2)) / pair_weights.sum()
    return 0.65 * (query_similarity * weights).sum(axis=1) + 0.35 * cohesion


def evaluate(tree, data):
    order = top_ranks(tree, data)
    selected = np.take_along_axis(data.grades, order, axis=1)
    hits = selected > 0
    k = order.shape[1]
    precision = hits.cumsum(axis=1) / np.arange(1, k + 1)
    return {
        "coherence": coherence(order, data),
        "ndcg_at_k": ndcg(selected, data),
        "precision_at_k": hits.mean(axis=1),
        "ap_at_k": safe_ratio((precision * hits).sum(axis=1), np.minimum(data.relevant, k)),
        "candidate_recall": safe_ratio((data.grades > 0).sum(axis=1), data.relevant),
    }


def fitness_function(data, penalty):
    if not np.any(data.ideal > 0):
        raise ValueError("No queries have relevant images within three hours in this partition")

    @cache
    def fitness(tree):
        order = top_ranks(tree, data)
        selected = np.take_along_axis(data.grades, order, axis=1)
        return float(np.nanmean(ndcg(selected, data))) - penalty * tree_size(tree)

    return fitness


def next_generation(population, fitness, elite, rng):
    def tournament():
        group = rng.sample(population, min(3, len(population)))
        return max(group, key=fitness)

    offspring = [elite]
    while len(offspring) < len(population):
        child = tournament()
        if rng.random() < 0.7:
            child = vary(child, rng, donor=tournament())
        if rng.random() < 0.4:
            child = vary(child, rng)
        offspring.append(child)
    return offspring


def evolve(training, validation, args):
    rng = random.Random(args.seed)
    population = [COSINE] + [random_tree(rng) for _ in range(args.population - 1)]
    train_score = fitness_function(training, args.penalty)
    validation_score = fitness_function(validation, args.penalty)
    best = COSINE

    for generation in range(args.generations + 1):
        leaders = sorted(population, key=train_score, reverse=True)[:5]
        best = max([best, *leaders], key=lambda tree: (validation_score(tree), -tree_size(tree)))
        print(
            f"Generation {generation:03d} | train: {train_score(leaders[0]):.6f} | "
            f"validation: {validation_score(best):.6f} | nodes: {tree_size(best)}",
            flush=True,
        )
        if generation < args.generations:
            population = next_generation(population, train_score, leaders[0], rng)
    return best


def save_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def summarize(metrics):
    return {
        name: float(np.nanmean(values)) if np.isfinite(values).any() else None
        for name, values in metrics.items()
    }


def report(name, data, tree):
    baseline = evaluate(COSINE, data)
    reranked = evaluate(tree, data)
    summary = {
        "cosine": summarize(baseline),
        "gp": summarize(reranked),
        "queries": len(data.ids),
        "temporal_queries_with_relevant": int((data.relevant > 0).sum()),
    }
    records = []
    for i, identifier in enumerate(data.ids):
        record = {
            "partition": name,
            "query_id": identifier,
            "relevant_in_gallery": int(data.relevant[i]),
        }
        for metric in baseline:
            for label, results in (("cosine", baseline), ("gp", reranked)):
                value = results[metric][i]
                record[f"{label}_{metric}"] = float(value) if np.isfinite(value) else ""
        records.append(record)
    print(name, json.dumps(summary, allow_nan=False))
    return summary, records


def train(args):
    db = Database(args.db)
    times = np.array([timestamp(key) for key in db.ids], dtype=np.int64)
    if args.splits:
        galleries = load_splits(args.splits, db.id_to_row, args.trust_splits)
    else:
        galleries = chronological_split(times, args.gap_hours)

    pool = min(args.pool, min(map(len, galleries)) - 1)
    if pool < 3:
        raise ValueError("Each split needs at least four images. Check the splits and --gap-hours.")
    train_count = int(args.queries * 0.6)
    val_count = int(args.queries * 0.2)
    counts = (train_count, val_count, args.queries - train_count - val_count)
    rng = random.Random(args.seed)

    def prepare(index):
        rows = galleries[index]
        count = min(counts[index], len(rows))
        print(
            f"Preparing {PARTITIONS[index]}: gallery={len(rows)}, queries={count}, pool={pool}",
            flush=True,
        )
        return make_examples(db, times, rows, count, pool, args.graph_k, rng)

    training = prepare(0)
    validation = prepare(1)
    best = evolve(training, validation, args)
    print("Selected expression:", expression(best))
    test = prepare(2)

    metrics, splits, records = {}, [], []
    for name, rows, data in zip(PARTITIONS, galleries, (training, validation, test)):
        metrics[name], results = report(name, data, best)
        records.extend(results)
        dates = times[rows]
        splits.append({
            "name": name,
            "gallery_size": len(rows),
            "start": datetime.fromtimestamp(int(dates.min()), timezone.utc).isoformat(),
            "end": datetime.fromtimestamp(int(dates.max()), timezone.utc).isoformat(),
            "query_ids": data.ids,
        })

    model = {
        "format_version": FORMAT_VERSION,
        "descriptor": "MID",
        "descriptor_dim": DIM,
        "features": FEATURES,
        "objective": args.objective,
        "pool": pool,
        "graph_k": args.graph_k,
        "tree": best,
        "tree_size": tree_size(best),
        "tree_depth": tree_depth(best),
        "expression": expression(best),
        "seed": args.seed,
        "parameters": {
            "queries": args.queries,
            "population": args.population,
            "generations": args.generations,
            "penalty": args.penalty,
            "gap_hours": args.gap_hours if not args.splits else None,
            "evaluation_k": min(CUTOFF, pool),
        },
        "split": splits,
        "metrics": metrics,
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.model.write_text(json.dumps(model, indent=2, allow_nan=False), encoding="utf-8")
    evaluation = args.evaluation or args.model.with_suffix(".evaluation.csv")
    save_csv(evaluation, records)
    print(f"Model: {args.model}\nEvaluation: {evaluation}")


def parse_tree(node, depth=1):
    if depth > MAX_DEPTH or not isinstance(node, list) or len(node) not in (2, 3):
        raise ValueError("Invalid GPV3 tree")
    op, *args = node
    if op == "v" and len(args) == 1 and type(args[0]) is int and 0 <= args[0] < len(FEATURES):
        return (op, args[0])
    if op == "c" and len(args) == 1 and type(args[0]) in (int, float) and np.isfinite(args[0]):
        return (op, args[0])
    if op in OPERATORS and len(args) == (1 if op in UNARY else 2):
        return (op, *(parse_tree(child, depth + 1) for child in args))
    raise ValueError(f"Invalid GPV3 node: {op}")


def load_model(path):
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict) or payload.get("set", "MID") != "MID":
        raise ValueError("Expected a MID model")
    model = payload.get("model", payload)
    if not isinstance(model, dict) or "tree" not in model:
        raise ValueError("The JSON file is missing the GPV3 tree")
    if (
        model.get("format_version") != FORMAT_VERSION
        or model.get("descriptor", "MID") != "MID"
        or model.get("descriptor_dim") != DIM
        or model.get("features", model.get("feature_names")) != FEATURES
    ):
        raise ValueError("Incompatible MID model format or feature order")
    pool = model.get("pool")
    graph_k = model.get("graph_k")
    if type(pool) is not int or pool < 3 or type(graph_k) is not int or graph_k < 1:
        raise ValueError("Invalid pool or graph_k in model")
    tree = parse_tree(model["tree"])
    if tree_size(tree) > MAX_NODES:
        raise ValueError("GPV3 tree exceeds the node limit")
    return tree, pool, graph_k


def search(args):
    if args.model:
        tree, pool, graph_k = load_model(args.model)
    else:
        tree, pool, graph_k = COSINE, args.pool, args.graph_k
    path = args.query.expanduser().resolve()
    query = descriptor(path)
    db = Database(args.db)
    rows = np.arange(len(db.ids))
    indices, cosine = shortlist(query, db.vectors, rows, pool, exclude=db.query_row(path))
    features, _ = ranking_features(query, db.vectors[indices], cosine, graph_k)
    values = scores(tree, features)
    order = np.argsort(-values, kind="stable")

    print("Expression:", expression(tree))
    records = []
    for rank, position in enumerate(order[:args.top], 1):
        row = indices[position]
        records.append({
            "rank": rank,
            "initial_rank": int(position + 1),
            "rank_change": int(position + 1 - rank),
            "image_id": db.ids[row],
            "descriptor_file": str(db.paths[row]),
            "gp_score": float(values[position]),
            "cosine_similarity": float(cosine[position]),
        })
        print(f"{rank:3d} (was {position + 1:3d}) {db.ids[row]} "
              f"GP={values[position]:.8f} cosine={cosine[position]:.8f}")
    if args.output:
        save_csv(args.output, records)


def main():
    parser = argparse.ArgumentParser(description="MID retrieval with GPV3 re-ranking")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Evolve a GPV3 tree and evaluate both rankings")
    find = commands.add_parser("search", help="Rank a gallery for one MID query")
    for command in (fit, find):
        command.add_argument("--db", type=Path, required=True, help="Directory of *_MID.csv files")
        command.add_argument("--pool", type=int, default=200)
        command.add_argument("--graph-k", type=int, default=15)

    fit.add_argument("--model", type=Path, required=True, help="Output JSON model")
    fit.add_argument("--evaluation", type=Path, help="Output CSV with per-query scores")
    fit.add_argument("--objective", choices=["temporal"], default="temporal")
    fit.add_argument("--queries", type=int, default=300, help="Total query count across all splits")
    fit.add_argument("--population", type=int, default=200)
    fit.add_argument("--generations", type=int, default=50)
    fit.add_argument("--penalty", type=float, default=1e-5)
    fit.add_argument("--gap-hours", type=float, default=24)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--splits", type=Path, help="Folder with train.npy, val.npy and test.npy")
    fit.add_argument("--trust-splits", action="store_true", help="Accept trusted pickle arrays")

    find.add_argument("--model", type=Path, help="GPV3 JSON model. Omit for the cosine baseline.")
    find.add_argument("--query", type=Path, required=True)
    find.add_argument("--top", type=int, default=20)
    find.add_argument("--output", type=Path, help="Output CSV ranking")

    args = parser.parse_args()
    if args.pool < 10 or args.graph_k < 1:
        parser.error("--pool must be at least 10 and --graph-k at least 1")
    if args.command == "train":
        if args.queries < 15 or args.population < 2 or args.generations < 1:
            parser.error("Use at least 15 queries, 2 individuals and 1 generation")
        if not np.isfinite(args.penalty) or args.penalty < 0:
            parser.error("--penalty must be finite and nonnegative")
        if not args.splits and (not np.isfinite(args.gap_hours) or args.gap_hours < 3):
            parser.error("--gap-hours must be finite and at least 3")
        if args.evaluation and args.evaluation.resolve() == args.model.resolve():
            parser.error("--evaluation and --model must point to different files")
    elif args.top < 1:
        parser.error("--top must be at least 1")
    elif args.output and args.output.resolve() in {
        path.resolve() for path in (args.query, args.model) if path
    }:
        parser.error("--output must be separate from the query and model")

    try:
        if args.command == "train":
            train(args)
        else:
            search(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
