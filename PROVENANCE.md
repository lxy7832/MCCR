# PROVENANCE

| 论文位置 | 结果文件 | 方法/模型 | 数据集 | 种子 | 指标 |
|---|---|---|---|---|---|
| Tables 2–3; Table 5 | `results/historical/sthgcn_formal_summary.json` | STHGCN / STHGCN+MCCR | NYC / Main5 | 1,2,7,11,42 | Recall@1/5/10/20, NDCG@5, MRR; mean/sample SD |
| Table 4(a) | `results/historical/lstpm_formal_rank_metrics.json` | LSTPM / LSTPM+MCCR | NYC / Main5 | NYC:1; Main5:0,1,2 | Recall@1/5/10/20, NDCG@5, MRR |
| Table 4(b) | `results/historical/cross_model_bootstrap_results.json` | LSTPM+MCCR − LSTPM (LSTPM comparison rows) | NYC / Main5 | NYC:1; Main5:0,1,2; bootstrap:42 | paired delta, 95% CI, randomization p; Recall@1/5, NDCG@5, MRR |
| Table 4(b), recalculation | `results/recomputed/lstpm_bootstrap_seed42.json` | LSTPM paired Bootstrap (LSTPM comparison rows) | NYC / Main5 | NYC:1; Main5:0,1,2; bootstrap:42 | paired delta, 95% CI, randomization p |
| Supplementary reranking baselines | `results/historical/simple_baselines_comparison_eaffe35f.json` | Base / MCCR / named baseline branches | NYC / Main5 cities | 1,2,7,11,42 | Recall@1/5/10/20, NDCG@5, MRR |
| Table 5, paired comparisons | `results/historical/paired_bootstrap_results.json` | MCCR − DLCM / SetRank (named comparison rows) | NYC / Main5 | 1,2,7,11,42; bootstrap:42 | paired delta, 95% CI; absolute DLCM/SetRank means and parameter counts not supplied here |
| Supplementary reranking baselines | `results/historical/additive_fusion_results.json` | Additive Fusion (six selected columns; listwise linear fusion) | NYC / Main5 cities | 1,2,7,11,42 | Recall@1/5/10/20, NDCG@5, MRR |
| Supplementary reranking baselines | `results/historical/linear_listwise_results.json` | LinearDirect (16 inputs; listwise CE) | NYC / Main5 cities | 1,2,7,11,42 | Recall@1/5/10/20, NDCG@5, MRR |
| Supplementary reranking baselines | `results/historical/logistic_pointwise_results.json` | LogisticPointwise (16 inputs; pointwise logistic regression) | NYC / Main5 cities | 1,2,7,11,42 | Recall@1/5/10/20, NDCG@5, MRR |
| Supplementary reranking baselines | `results/historical/lambdamart_results.json` | LambdaMART | NYC / Main5 cities | 1,2,7,11,42 | Recall@1/5/10/20, NDCG@5, MRR |
| Table 6, available historical branches | `results/historical/table6_input_ablation_available.json` | ContextOnly / FullContext; BaseScoreOnly missing | NYC / Main5 cities | 1,2,7,11,42 | Recall@1/5/10/20, NDCG@5, MRR |
| Table 6, separate new calculation | `results/recomputed/table6_input_ablation.json` | BaseScoreOnly / ContextOnly / FullContext | NYC / Main5 | 1,2,7,11,42 | Recall@1/5/10/20, NDCG@5, MRR; mean/sample SD |
| Table 7 | `results/historical/feature_ablation_detailed.json` | Five context-group removals | NYC / Main5 cities | 1,2,7,11,42 | Recall@1/5/10/20, NDCG@5, MRR, NDCG@10 |
| Table 8 | `results/historical/recovery_damage_per_city.json` | STHGCN → MCCR | NYC / Main5 cities | 1,2,7,11,42 | recovery, damage, unchanged, net_correct, conditional rates |
| Figure 2 | `results/historical/k_sensitivity_evidence_f1a0ec35.json` | MCCR candidate-size branches | NYC / Main5 cities | 1,2,7,11,42 | candidate_coverage, base/model Recall@1, delta |
| Latency, historical | `results/historical/online_efficiency_results.json` | MCCR K20; per-stage / total online rerank | NYC | 1; 4041 observations | mean/p50/p95 ms, queries/s |
| Latency, new environment | `results/recomputed/latency_results.json` | MCCR K20; online rerank | NYC | 1; 4041 observations | mean/p50/p95/std ms |

Historical source paths and SHA256 are retained in `results/source_manifest.json` and individual result records. Raw-data hashes are in `results/raw_data_manifest.json`. Main5 uses equal city weights within each seed, followed by five-seed mean and sample SD.

Table 6 historical BaseScoreOnly results were not found; the complete new calculation is stored separately and does not replace paper values. Table 8 recovery-rank-bin counts are not present in the per-city result file.

## Source identifiers and current-file checksums

`external://mccr-source/<path>` identifies an asset under the original MCCR source-project root. Resolve it only against a separately supplied original project; these assets are not included in this repository. The retained suffix distinguishes the city, seed, model and artifact. Historical relative source identifiers (for example `CAMERA_READY_AUTORUN_20261120/` and `nextpoi/`) use the same original-project namespace unless they name an existing packaged file. The NYC archive source is identified by its GETNext upstream URL and original archive hash.

Hashes embedded in historical result records and `results/source_manifest.json` identify the original generating inputs or source records, not edited public copies. They remain unchanged. `SHA256SUMS.txt` gives current packaged-file hashes. Absolute machine paths in historical `source`, `evidence` and artifact records were converted to external identifiers without changing metrics, seeds or model parameters. The internal scorer acceptance-count summary was removed; all paper result records remain in the files mapped above.
