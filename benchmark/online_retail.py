"""Paired Monte Carlo benchmark on the UCI Online Retail empirical invoice law.

The population assigns equal mass to each processed invoice. Each replicate
draws independent invoices with replacement from that fixed population. The
benchmark measures error relative to this empirical law's mean and uses its
population variance for oracle comparisons and Catoni tuning. Inference from
the simulation is conditional on the processed workbook.

Read the first sheet in workbook order. Keep six-digit invoice IDs, then drop
discount lines (StockCode D or Description DISCOUNT) and lines without finite,
strictly positive Quantity and UnitPrice. Sum Quantity times UnitPrice in GBP
within invoice and order the population by invoice ID before sampling. These
are gross recorded positive line totals. Returns and cancellations are left
out without matching them to purchases. Positive charges meeting the filters
are included.

All estimators share the same ordered draws for both confidence levels at
each sample size. Each fixed 1% baseline uses floor(0.01 * n) points per tail.
The reported intervals describe pointwise Monte Carlo uncertainty. Quantile
interval ranks are one-based. Rank zero uses the lower support bound of zero,
and a rank beyond the last replicate gives an unbounded upper endpoint.
"""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from io import BytesIO
from math import ceil, isfinite, log, sqrt
from numbers import Real
from operator import itemgetter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook
from scipy.special import betaincinv
from scipy.stats import binom

from bt3_mean import fit_bt3
from bt3_mean._baselines import catoni, median_of_means


SOURCE = "https://doi.org/10.24432/C5BW33"
SAMPLE_SIZES = (256, 1024)
DELTAS = (0.01, 0.001)
METHODS = ("BT3", "mean", "MoM", "trimmed_1pct", "winsorized_1pct", "Catoni_oracle")
MC_CONFIDENCE = 0.95
MC_ALPHA = (1 - MC_CONFIDENCE) / 2
INVOICE_ID = re.compile(r"[0-9]{6}")


def read_population(path, expected_sha256):
    raw = path.read_bytes()
    input_sha256 = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and input_sha256 != expected_sha256.lower():
        raise ValueError(f"input SHA256 mismatch (observed {input_sha256})")
    input_format = path.suffix.lower().lstrip(".")
    if input_format == "zip":
        with ZipFile(BytesIO(raw)) as archive:
            members = [name for name in archive.namelist() if name.endswith(".xlsx")]
            if len(members) != 1:
                raise ValueError("expected exactly one XLSX workbook in the ZIP")
            raw = archive.read(members[0])
    elif input_format != "xlsx":
        raise ValueError("expected a ZIP containing the UCI workbook or an XLSX workbook")

    workbook = load_workbook(BytesIO(raw), read_only=True, data_only=True)
    totals = defaultdict(float)
    lines = dict(source_rows=0, excluded_invoice_rows=0, excluded_discount_rows=0,
                 excluded_value_rows=0, included_rows=0)
    try:
        sheet = workbook.worksheets[0]
        rows = sheet.values
        header = next(rows)
        fields = itemgetter(*(header.index(name) for name in (
            "InvoiceNo", "StockCode", "Description", "Quantity", "UnitPrice"
        )))
        for row in rows:
            invoice, stock, description, quantity, price = fields(row)
            invoice = str(invoice).strip()
            lines["source_rows"] += 1
            if not INVOICE_ID.fullmatch(invoice):
                lines["excluded_invoice_rows"] += 1
            elif str(stock).strip().upper() == "D" or str(description).strip().upper() == "DISCOUNT":
                lines["excluded_discount_rows"] += 1
            elif not all(isinstance(value, Real) and isfinite(value) and value > 0
                         for value in (quantity, price)):
                lines["excluded_value_rows"] += 1
            else:
                totals[invoice] += quantity * price
                lines["included_rows"] += 1
    finally:
        workbook.close()

    if not totals:
        raise ValueError("no invoices remain after filtering")
    population = np.fromiter((totals[invoice] for invoice in sorted(totals)), dtype=float)
    q50, q95, q99, q999 = np.quantile(population, [0.50, 0.95, 0.99, 0.999])
    top_count = ceil(len(population) * 0.01)
    top_values = np.partition(population, len(population) - top_count)[-top_count:]
    metadata = dict(
        dataset="UCI Online Retail (Chen, 2015)", dataset_doi=SOURCE,
        input_format=input_format, input_sha256=input_sha256,
        workbook_sha256=hashlib.sha256(raw).hexdigest(), worksheet=sheet.title,
        population_invoices=len(population), units="GBP",
        population_mean=population.mean(), population_variance=population.var(ddof=0),
        population_min=population.min(), population_median=q50, population_q95=q95,
        population_q99=q99, population_q999=q999, population_max=population.max(),
        population_top_1pct_count=top_count, population_top_1pct_share=top_values.sum() / population.sum(),
        **lines,
    )
    return population, metadata


def coverage(errors, radius, prefix):
    total = len(errors)
    misses = int(np.count_nonzero(errors > radius))
    hits = total - misses
    lower = float(betaincinv(hits, misses + 1, MC_ALPHA)) if hits else 0.0
    upper = float(betaincinv(hits + 1, misses, 1 - MC_ALPHA)) if misses else 1.0
    return {f"{prefix}_{key}": value for key, value in (
        ("misses", misses), ("coverage", hits / total),
        ("coverage_ci_low", lower), ("coverage_ci_high", upper),
    )}


def quantile_summary(errors, level):
    ordered = np.sort(errors)
    total = len(ordered)
    rank = ceil(level * total)
    lower = int(binom.ppf(MC_ALPHA, total, level))
    upper = int(binom.ppf(1 - MC_ALPHA, total, level)) + 1
    quantile = ordered[rank - 1]
    return dict(
        quantile_level=level, abs_error_quantile=quantile,
        quantile_rank=rank, quantile_ci_rank_low=lower, quantile_ci_rank_high=upper,
        quantile_ci_low=ordered[lower - 1] if lower else 0.0,
        quantile_ci_high=ordered[upper - 1] if upper <= total else float("inf"),
        quantile_tail_count=int(np.count_nonzero(errors > quantile)),
    )


def benchmark(population, metadata, replicates, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    mean = metadata["population_mean"]
    variance = metadata["population_variance"]
    variance_vector = np.array([variance])
    for n in SAMPLE_SIZES:
        locations = np.empty((len(DELTAS), len(METHODS), replicates))
        leading_radii = np.empty((len(DELTAS), replicates))
        variance_radii = np.empty_like(leading_radii)
        k = n // 100
        for replicate in range(replicates):
            sample = population[rng.integers(len(population), size=n)]
            column = sample[:, None]
            cut = np.partition(sample, (k, n - k - 1))
            inner = cut[k:n - k]
            inner_sum = inner.sum()
            mean_fit = sample.mean()
            trimmed = inner_sum / (n - 2 * k)
            winsorized = (inner_sum + k * (inner[0] + inner[-1])) / n
            for j, delta in enumerate(DELTAS):
                bt3 = fit_bt3(column, delta, variance_bound=variance)
                locations[j, :, replicate] = (
                    bt3.location[0], mean_fit, median_of_means(column, delta)[0],
                    trimmed, winsorized, catoni(column, delta, variance_vector)[0],
                )
                # Reproduce the retired plug-in diagnostic for the historical comparison.
                leading_radii[j, replicate] = bt3.scale * sqrt(-2 * log(delta) / n)
                variance_radii[j, replicate] = bt3.variance_bound_radius

        for j, delta in enumerate(DELTAS):
            oracle_radius = sqrt(variance * (2 * log(1 / delta) / n))
            for method, estimates in zip(METHODS, locations[j]):
                signed_errors = estimates - mean
                errors = np.abs(signed_errors)
                row = dict(
                    n=n, delta=delta, method=method, replicates=replicates, seed=seed,
                    rng="PCG64", mc_confidence=MC_CONFIDENCE, tail_count_per_side=k,
                    nominal_coverage=1 - delta, nominal_misses=delta * replicates,
                    oracle_radius=oracle_radius, bias=signed_errors.mean(), mae=errors.mean(),
                    **coverage(errors, oracle_radius, "oracle"),
                    **quantile_summary(errors, 1 - delta),
                )
                if method == "BT3":
                    row.update(
                        bt3_leading_mean_radius=leading_radii[j].mean(),
                        bt3_variance_bound_mean_radius=variance_radii[j].mean(),
                        **coverage(errors, leading_radii[j], "bt3_leading"),
                        **coverage(errors, variance_radii[j], "bt3_variance_bound"),
                    )
                row.update(metadata)
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True, help="UCI Online Retail ZIP or XLSX")
    parser.add_argument("--output", type=Path, required=True, help="output CSV path")
    parser.add_argument("--sha256", help="expected SHA256 of the input file")
    parser.add_argument("--replicates", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()
    if args.replicates < 1 or args.seed < 0:
        parser.error("replicates must be positive and seed must be nonnegative")
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different files")

    population, metadata = read_population(args.input, args.sha256)
    print(json.dumps(metadata, sort_keys=True), flush=True)
    rows = list(benchmark(population, metadata, args.replicates, args.seed))
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
