import os
import pandas as pd
import re

RESULTS_DIR = 'results/'
LENGTH_PATTERN = re.compile(r"^(?P<value>\d+)(?P<suffix>[kKmM]?)$")

def parse_length(value):
    """Parse result length values such as 0, 8000, 8k, or 1m."""
    value = value.strip()
    match = LENGTH_PATTERN.match(value)
    if not match:
        raise ValueError(f"Invalid length value: {value!r}")

    length = int(match.group("value"))
    suffix = match.group("suffix").lower()
    if suffix == "k":
        return length * 1000
    if suffix == "m":
        return length * 1000000
    return length

def process_results(results_dir=RESULTS_DIR):
    data = []
    filename_pattern = re.compile(r"^result_(?P<dataset>[A-Za-z0-9_\.]+)_(?P<model>[A-Za-z0-9\-\.]+)\.txt$")

    for filename in os.listdir(results_dir):
        match = filename_pattern.match(filename)
        if not match:
            continue

        dataset = match.group("dataset")
        model = match.group("model")
        filepath = os.path.join(results_dir, filename)

        try:
            with open(filepath, 'r') as file:
                for line in file:
                    parts = line.strip().split(',')
                    length = parse_length(parts[0].split(':')[1])

                    has_subset_info = any('template:' in part for part in parts) or any('mode:' in part for part in parts)

                    op_part = parts[1].strip()
                    if op_part.startswith('op:'):
                        N = int(op_part.split(':')[1].strip())
                    elif op_part.startswith('N:'):
                        N = int(op_part.split(':')[1].strip())
                    else:
                        raise ValueError(f"Unexpected format for operation: {op_part}")

                    acc_part = next(part for part in parts if 'acc:' in part)
                    acc = float(acc_part.split(':')[1].strip())

                    entry = {
                        'dataset': dataset,
                        'model': model,
                        'length': length,
                        'N': N,
                        'accuracy': acc,
                        'has_subset_info': has_subset_info
                    }

                    if has_subset_info:
                        for part in parts[2:]:
                            if 'num_examples:' in part:
                                entry['num_examples'] = int(part.split(':')[1].strip())
                            elif 'template:' in part:
                                entry['template'] = part.split(':')[1].strip()
                            elif 'mode:' in part:
                                entry['mode'] = part.split(':')[1].strip()

                    data.append(entry)

        except Exception as e:
            print(f"Error processing {filepath}: {e}")
            raise

    return pd.DataFrame(data)

def main():
    df = process_results()

    if 'template' in df.columns:
        df['template'].fillna('default', inplace=True)
    if 'mode' in df.columns:
        df['mode'].fillna('default', inplace=True)
    if 'num_examples' in df.columns:
        df['num_examples'].fillna(-1, inplace=True)

    df.to_csv('results/processed_results.csv', index=False)
    print(f"Processed {len(df)} data points from {len(df['dataset'].unique())} datasets and {len(df['model'].unique())} models.")

if __name__ == '__main__':
    main()
