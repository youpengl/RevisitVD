# Collect CVEs from NVD
python collect_cve_from_NVD.py

# Extract commit metadata (e.g., commit data, commit messages) using github api
python extract_commit_metadata_from_github.py

# Split patch commits (with only one file changed) to vulnerable and non-vulnerable functions
python extract_c_cpp_functions.py

# Transform the function file to the final data (i.e., jsonl file) for model training
python file2jsonl.py