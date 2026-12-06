import pandas as pd
import json
import glob
import os

# 1. Find all JSON files in the current directory
json_files = glob.glob('*.json')
all_data = []

# 2. Loop through and load the data
for file in json_files:
    with open(file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
        # If your JSON is a single dictionary, append it. 
        # If it's a list of dictionaries, use all_data.extend(data)
        if isinstance(data, list):
            all_data.extend(data)
        else:
            all_data.append(data)

# 3. Convert to a Pandas DataFrame
df = pd.DataFrame(all_data)

# 4. Export to a highly readable CSV
output_filename = "compiled_llm_results.csv"
df.to_csv(output_filename, index=False)

print(f"Success! Converted {len(json_files)} files into {output_filename}.")