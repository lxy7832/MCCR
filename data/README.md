# Data

| Files | Source and purpose |
| --- | --- |
| `NYC/NYC_train.csv`, `NYC/NYC_val.csv`, `NYC/NYC_test.csv` | Foursquare-NYC tables distributed by [GETNext](https://github.com/songyangme/GETNext/blob/master/dataset/NYC.zip); supplied upstream train/validation/test partitions |
| `Main5/melbourne_checkins.csv`, `Main5/sydney_checkins.csv`, `Main5/palembang_checkins.csv`, `Main5/tokyo_checkins.csv`, `Main5/tangerang_checkins.csv` | Five city check-in tables from [Massive-STEPS](https://github.com/cruiseresearchgroup/Massive-STEPS), commit `233aaee03230ec830e18051abfca778e2a39c4b4`; inputs to backbone-specific preprocessing |

NYC columns include `user_id`, `POI_id`, category identifiers/names, latitude/longitude, UTC/local time, trajectory ID and normalized time fields. Main5 columns include `trail_id`, `user_id`, `venue_id`, location/category/city metadata and `timestamp`. Each row is a check-in; preserve source identifiers and time semantics when preprocessing. The Main5 `name` and `address` columns describe venues. City files are not interchangeable with generated model samples or prediction caches.

## Fixed protocol inputs

Palembang published partitions are in `configs/protocol_inputs/published_splits/` at the repository root: `palembang_checkins_train.csv`, `palembang_checkins_validation.csv`, `palembang_checkins_test.csv`. The STHGCN three-fold assignment is `configs/protocol_inputs/protocol/OOF_CANONICAL_ASSIGNMENT.csv` (`sample_id`, `trajectory_id`, `label`, `fold_id`). Do not regenerate those partitions or substitute a different raw CSV for that fixed assignment.

`configs/protocol_inputs/protocol/input_sha256.json` binds those files to the bundled Palembang raw CSV and protocol. STHGCN uses the packaged seed-1 settings and `training.json`; LSTPM uses `code/configs/palembang_seed0_formal.json` and `code/configs/formal_training.json`. Their preprocessing and folds follow their respective implementations. The unified CLI's complete raw-data route covers these Palembang configurations; other cities require their corresponding external formal inputs/configurations.

## Source identity and use

`NYC/source_manifest.json` retains the source archive hash and hashes of its three extracted CSVs. `results/raw_data_manifest.json` at the repository root records all eight CSV hashes and byte counts. Raw bytes are unchanged from the accepted delivery. The NYC source is an upstream preprocessed distribution, not a claim to original collection or a new split. Refer to GETNext/STHGCN for the Foursquare data lineage and Massive-STEPS for the five-city collection and processing conventions.

Check-ins contain user identifiers, times and geographic coordinates. Use them under the upstream providers' terms and applicable privacy requirements; this repository grants no additional dataset rights. Code licenses do not automatically license the datasets. No separate dataset permission beyond the upstream distribution has been established here.
