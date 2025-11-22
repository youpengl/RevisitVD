import pandas as pd
import os
# Load the CSV into a DataFrame
df = pd.read_csv('commits.csv')
os.remove('commits.csv')
# CSV file name
csv_file = "commits.csv"

# Display the first few rows
data = df.to_dict(orient='records')
# Access specific columns

import requests

# GitHub Personal Access Token
token = "<INPUT YOUR TOKEN>"

def get_commit_files(commit_info, api_url):
    headers = {
        "Authorization": f"token {token}"
    }

    # Send a request to the API URL with the authorization header
    response = requests.get(api_url, headers=headers)

    # Check if the request was successful
    if response.status_code == 200:
        commit_data = response.json()
        commit_info['commit_date'] = commit_data['commit']['committer']['date']
        commit_info['commit_message'] = commit_data['commit']['message']
        # Extract the 'files' key, which contains information about the modified files
        files = commit_data.get('files', [])
        if files:
            files_changed = ''
            for f_idx, file in enumerate(files):
                files_changed += str(file)
                if f_idx != len(files) - 1:
                    files_changed += "<_**next**_>"
            commit_info['files_changed'] = files_changed
            print(f"Successful: {api_url}")
        else:
            print(f"No files found in the commit: {api_url}")
            no_files_in_commit.append(commit_info)
    else:
        print(f"Failed to retrieve commit data: {api_url}")
        failed_load.append(commit_info)
        # print(response.json())  # Print error message from GitHub API
    return commit_info

no_files_in_commit = []
failed_load = []

for i, d in enumerate(data):
    print(f"{i+1}/{len(data)}")
    api_url = f"https://api.github.com/repos/{d['repository']}/{d['project']}/commits/{d['commit_id']}"
    d = get_commit_files(d, api_url)
    
import csv

# Extract the fieldnames from the keys of the first dictionary
fieldnames = data[0].keys()

# Writing to the CSV file
with open(csv_file, mode='w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)

    # Write the header
    writer.writeheader()

    # Write the rows
    writer.writerows(data)