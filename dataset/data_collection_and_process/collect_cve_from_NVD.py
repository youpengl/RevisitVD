#!/usr/bin/env python
# coding: utf-8

import requests
import gzip
import shutil
import os

years = list(range(2024, 2026))
for year in years:
    url = f"https://nvd.nist.gov/feeds/json/cve/2.0/nvdcve-2.0-{str(year)}.json.gz"
    if os.path.exists(f"nvdcve-2.0-{str(year)}.json.gz"):
        continue

    response = requests.get(url)

    if response.status_code == 200:

        with open(f'nvdcve-2.0-{str(year)}.json.gz', 'wb') as file:
            file.write(response.content)
        print("File downloaded.")
        with gzip.open(f'nvdcve-2.0-{str(year)}.json.gz', "rb") as f_in:
            with open(f'nvdcve-2.0-{str(year)}.json', "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
    else:
        print(f"Failed to download file. Status code: {response.status_code}")


import json
import csv

def read_all_json_files(directory):
    json_data_list = []
    for filename in os.listdir(directory):
        if filename.endswith('.json'):
            filepath = os.path.join(directory, filename)
            with open(filepath, 'r', encoding='utf-8') as file:
                try:
                    data = json.load(file)
                    json_data_list.append(data)
                except json.JSONDecodeError as e:
                    print(f"Error reading {filename}: {e}")
    return json_data_list


fname = "commits.csv"
if not os.path.exists(fname):
    directory_path = '.'

    dt = [
        ['idx', 'CWE ID', 'CVE ID', 'repository', 'project', 'commit_id', 'codeLink'],
    ]
    j = 0
    years = list(range(2024, 2026))
    for year in years:
        with open(f'nvdcve-2.0-{str(year)}.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        for cve_data in data['vulnerabilities']:
            if cve_data['cve']['references'] == []:
                continue
            urls = set()
            commits = []
            for ref_data in cve_data['cve']['references']:
                if 'github' in ref_data['url'] and '/commit/' in ref_data['url']:
                    urls.add(ref_data['url'])
                    commits.append(ref_data)
            if len(urls) == 1: # single commits
                if 'weaknesses' in cve_data['cve'].keys():
                    cwe_type = [cw['description'][0]['value'] for cw in cve_data['cve']['weaknesses'] if cw['type']=='Primary']
                    cwe_type = [ct for ct in cwe_type if ct not in ['NVD-CWE-Other', 'NVD-CWE-noinfo'] and 'CWE' in ct]
                    if cwe_type != [] and len(cwe_type) == 1:
                        commit_url = list(urls)[0]
                        patterns = commit_url.split('/')
                        repo = patterns[3]
                        project = patterns[4]
                        commit_id = patterns[-1]
                        cve_id = cve_data['cve']['id']
                        dt.append([str(j), cwe_type[0], cve_id, repo, project, commit_id, commit_url])
                        j += 1 

    print('finish')
    with open(fname, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)

        writer.writerows(dt)

