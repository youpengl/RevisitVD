import json
import os
import re

def replacer(match):
    s = match.group(0)
    if s.startswith('/'):
        return " " # note: a space and not an empty string
    else:
        return s
    
def remove_comments(source):

    pattern = re.compile(
        r'//.*?$|/\*.*?\*/|\'(?:\\.|[^\\\'])*\'|"(?:\\.|[^\\"])*"',
        re.DOTALL | re.MULTILINE
    )
    temp=[]
    for x in re.sub(pattern, replacer, source).split('\n'):
        if x.strip()!="":
            temp.append(x)
    return '\n'.join(temp)

def load_jsonl_file(filename):
    with open(filename, 'r') as f:
        data = []
        for line in f:
            # Convert each line into a JSON object
            data_object = json.loads(line)
            data.append(data_object)
    return data

def save_to_jsonl(data, filename):
  with open(filename, 'w') as f:
    for item in data:
      # Convert dictionary to JSON string
      json_string = json.dumps(item)
      # Write the JSON string with a newline character
      f.write(json_string + '\n')
      
classes = ['nonevul', 'vul']
data = []
idx = 0
vul = 0
non_vul = 0
CWE = {}
fname = "data"
dir = f"split_{fname}"
for i, target in enumerate(classes):
    dir1 = os.listdir(f'{dir}/{target}')
    for project in dir1:
        path = f"{dir}/{target}/{project}"
        dir2 = os.listdir(path)
        for file in dir2:
            if i == 0:
                non_vul+=1
            elif i == 1:
                vul+=1

            item = {}
            filename_split = file.split('__')
            commit_date = filename_split[0]
            cwe = filename_split[1]
            if cwe not in CWE.keys():
                CWE[cwe] = 0
            CWE[cwe] += 1
            filename = filename_split[-1]
            with open(f"{path}/{file}") as f:
                func = f.read()
            func = remove_comments(func)
            item['func'] = func
            item['idx'] = idx
            item['project'] = project
            item['file_name'] = filename
            item['commit_date'] = commit_date
            item['cwe'] = cwe
            item['target'] = i
            idx += 1
            data.append(item)
            
print(f"vul: {vul}, non_vul: {non_vul}")
CWE = dict(sorted(CWE.items(), key=lambda item: item[1], reverse=True))  
print(CWE)
save_to_jsonl(data, f'{fname}.jsonl')