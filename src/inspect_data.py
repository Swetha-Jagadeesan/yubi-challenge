import pyarrow.parquet as pq

path = "data/raw/osbap_2017_2025.parquet"

file = pq.ParquetFile(path)

print("Rows:", file.metadata.num_rows)
print("Columns:", file.metadata.num_columns)
print("Row groups:", file.num_row_groups)
print("Column names:", file.schema.names)
print(file.schema)