import sys

import polars as p

for name in ["test", "train"]:
    d = p.read_csv(sys.argv[1] + "/" + name + ".csv.gz", infer_schema_length=20000)
    print(d.shape, d.schema)
    d.write_parquet(name + ".parquet")
