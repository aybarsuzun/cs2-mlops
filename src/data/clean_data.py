import glob
import os
import pandas as pd


def clean_data():
  # Locate the raw dataset automatically
  raw_files = glob.glob('data/raw/*.csv')
  if not raw_files:
    print('ERROR: No CSV file found in data/raw directory!')
    return

  raw_path = raw_files[0]
  print(f'1. Ingesting raw dataset from: {raw_path}')
  df = pd.read_csv(raw_path)
  print(f'Original dimensions: {df.shape}')

  # A) Map-level filtering (isolate independent matches)
  if 'is_total' in df.columns:
    df = df[df['is_total'] == False].copy()
    print(f'Dimensions after map-level filtering: {len(df)}')

  # B) Target label verification
  if 'team1_win1' in df.columns:
    df = df.dropna(subset=['team1_win1']).copy()
    df['team1_win1'] = df['team1_win1'].astype(int)
    print('Target label (team1_win1) validated.')

  # C) Feature Engineering: Team differential metrics
  t1_adr = [c for c in df.columns if 't1' in c.lower() and 'adr' in c.lower()]
  t2_adr = [c for c in df.columns if 't2' in c.lower() and 'adr' in c.lower()]
  if t1_adr and t2_adr:
    df['diff_adr'] = df[t1_adr].mean(axis=1) - df[t2_adr].mean(axis=1)
    print('Generated feature: diff_adr')

  t1_kast = [c for c in df.columns if 't1' in c.lower() and 'kast' in c.lower()]
  t2_kast = [c for c in df.columns if 't2' in c.lower() and 'kast' in c.lower()]
  if t1_kast and t2_kast:
    df['diff_kast'] = df[t1_kast].mean(axis=1) - df[t2_kast].mean(axis=1)
    print('Generated feature: diff_kast')

  # D) Data Leakage Prevention: Drop match-ending scores and round counts
  leak_cols = [
      c
      for c in df.columns
      if any(
          bad in c.lower()
          for bad in ['score', 'winner', 'result', 'round_win', 'ot_']
      )
      and c != 'team1_win1'
  ]
  df = df.drop(columns=leak_cols, errors='ignore')
  print(f'Removed {len(leak_cols)} potential data leakage columns.')

  # E) Save processed artifact
  out_dir = 'data/processed'
  os.makedirs(out_dir, exist_ok=True)
  out_path = os.path.join(out_dir, 'clean_cs2_matches.csv')
  df.to_csv(out_path, index=False)
  print(f'\n2. Processed dataset saved -> {out_path}')
  print(f'Final dimensions: {df.shape}')


if __name__ == '__main__':
  clean_data()