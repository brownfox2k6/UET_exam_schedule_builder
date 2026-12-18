# Capacitated Toronto Benchmark Datasets (Version I)

This directory contains the 13 original **University of Toronto (Carter, Laporte & Lee, 1996) Version I** examination timetabling benchmark instances (`.crs` and `.stu` files), standardized in Qu et al. (2009).

## Source & Attribution

- **Original benchmark:** M. W. Carter, G. Laporte, and S. Y. Lee (1996), *"Examination Timetabling: Algorithmic Strategies and Applications,"* Journal of the Operational Research Society, 47(3), 373–383.
- **Version standardization:** R. Qu, E. K. Burke, B. McCollum, L. T. G. Merlot, and S. Y. Lee (2009), *"A survey of search methodologies and automated system development for examination timetabling,"* Journal of Scheduling, 12(1), 55–89.
- **Archive:** University of Nottingham ASAP Examination Timetabling Data (<https://people.cs.nott.ac.uk/pszrq/data.htm>, *Version I*).

The loader accepts either the original dash-separated stems (e.g., `car-s-91.crs` / `car-s-91.stu`) or short stems (e.g., `car91.crs` / `car91.stu`), case-insensitively.

## Published Capacitated Toronto Specifications

| Instance | Accepted File Stems | Exams | Students | Enrollments | Conflict Density | Slots (Cap.) | Seat Capacity ($C_{\text{slot}}$) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `car91` | `car-s-91`, `car91` | 682 | 16,925 | 56,877 | 0.13 | 51 | 1,550 |
| `car92` | `car-f-92`, `car92` | 543 | 18,419 | 55,522 | 0.14 | 32 | 2,000 |
| `ear83` | `ear-f-83`, `ear83` | 190 | 1,125 | 8,109 | 0.27 | 24 | 350 |
| `hec92` | `hec-s-92`, `hec92` | 81 | 2,823 | 10,632 | 0.42 | 18 | 650 |
| `kfu93` | `kfu-s-93`, `kfu93` | 461 | 5,349 | 25,113 | 0.06 | 20 | 1,955 |
| `lse91` | `lse-f-91`, `lse91` | 381 | 2,726 | 10,918 | 0.06 | 18 | 635 |
| `pur93` | `pur-s-93`, `pur93` | 2,419 | 30,032* | 120,681 | 0.03 | 42 | 5,000 |
| `rye93` | `rye-s-93`, `rye-f-92`, `rye93`, `rye92` | 486 | 11,483 | 45,051 | 0.07 | 23 | 2,055 |
| `sta83` | `sta-f-83`, `sta83` | 139 | 611 | 5,751 | 0.14 | 13 | 465 |
| `tre92` | `tre-s-92`, `tre92` | 261 | 4,360 | 14,901 | 0.18 | 35 | 655 |
| `uta92` | `uta-s-92`, `uta92` | 622 | 21,266 | 58,979 | 0.13 | 35 | 2,800 |
| `ute92` | `ute-s-92`, `ute92` | 184 | 2,750 | 11,793 | 0.08 | 10 | 1,240 |
| `yor83` | `yor-f-83`, `yor83` | 181 | 941 | 6,034 | 0.29 | 21 | 300 |

\* `pur-s-93.stu` contains 30,032 lines in Version I (30,029 non-empty student lines and 3 blank lines).

> **Note on slot counts:** `car91` (51 slots) and `tre92` (35 slots) use the standard Capacitated Toronto slot counts (Burke et al., 1996; Abdullah et al., 2007; Qu et al., 2009); under the 1,550-seat limit, uncapacitated `car91` (35 slots $\times$ 1,550 = 54,250 < 56,877 enrollments) is infeasible.

## Stage-1 Mapping & Objective Alignment

- Each exam maps to one `Exam` with `credits = 1` and one `ExamSection` of size $|S_k|$.
- Consecutive slots are spaced 1 day apart (`86,400 s`), evaluated with `penalty_decay_base = 2.0`, `max_penalty_days = 6.0` (hard cutoff), and `high_load_penalty_weight = 0.0`.
- Per-slot seat capacity $C_{\text{slot}}$ is enforced exactly in Stage-1 Pool 0 (`run_stage_2 = False`).
- Because `credits = 1` sets `conflict_weight = 2 * shared_students` per unordered pair, the canonical Carter/Toronto normalized proximity penalty satisfies:

$$\text{Toronto Penalty} = \frac{1}{N} \sum_{i < j,\; 1 \le |t_i - t_j| \le 5} c_{ij} \, 2^{5 - |t_i - t_j|} = \frac{16 \cdot \text{Raw Solver Penalty}}{N}$$

## Running the Campaign & Verifying Integrity

```bash
# 1. Verify dataset integrity across all 13 instances
pytest tests/benchmarks/test_toronto_dataset.py

# 2. Run the full 13-instance Stage-1 campaign (resumable JSONL)
python -m benchmarks --preset toronto --resume

# 3. Export formatted Markdown / LaTeX / CSV summary tables
python -m benchmarks.tables results/toronto.jsonl --toronto --output-dir results/tables --stem toronto_summary
```
