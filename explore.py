import os
import pyarrow.parquet as pq
import pandas as pd

def load_day(folder):
    frames = []
    for f in os.listdir(folder):
        filepath = os.path.join(folder, f)
        try:
            t = pq.read_table(filepath)
            frames.append(t.to_pandas())
        except:
            continue
    return pd.concat(frames, ignore_index=True)

df = load_day("data/February_10")

# Decode event column
df['event'] = df['event'].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)

print("✅ All data loaded!")
print("Total rows:", len(df))
print("Maps:", df['map_id'].unique())
print("Events:", df['event'].unique())
print("Sample:")
print(df.head(3))