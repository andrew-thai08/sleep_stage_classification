import pandas as pd

df = pd.read_parquet('/Users/andrewthai/dev/sleep_stage_XG/data/all_participants_combined.parquet')

print(df.columns)

df2 = pd.read_csv('/Users/andrewthai/dev/sleep_stage_XG/data/participant_info_processed.csv')
print(df2.columns)