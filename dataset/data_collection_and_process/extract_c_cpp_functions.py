#!/usr/bin/env python
# coding: utf-8

import numpy as np
import pandas as pd
import ast
import os
import sys
import string
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from bs4 import BeautifulSoup
import time
import datetime
import ssl
import numpy as np
import pandas as pd
import traceback
import csv
ssl._create_default_https_context = ssl._create_unverified_context
import json
import subprocess
import glob

# GitHub Personal Access Token
token = "<INPUT YOUR TOKEN>"
def get_sourcefiles(url):
    try:
        file = urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0',
               'Authorization': f'token {token}',
               'Content-Type':'application/json',
               'Accept':'application/json'})).read()
        return file.decode("utf-8","ignore") 
    except HTTPError as e:
        if e.code == 429:
            time.sleep(10)
            return get_sourcefiles(url)
        if e.code == 404:
            print("\n not found:" + url+ "!")
            return ""
        if e.code == 403:
            print("403 please wait")
            print(url)
            return ""
        raise
    except Exception as e:
        traceback.print_exc(file=sys.stdout)
        print("reason", e)
        print("\n skip get_response:"+url+ "!")
        return ""

# find all the line numbers that the functions begins
def get_line_numbers(filename,lang_type):
    # found = False
    #cmd = "ctags -x --c-kinds=fp " + filename + " | grep " + funcname
    cmd = "ctags -x --"+lang_type+"-kinds=f " + filename

    output = subprocess.getoutput(cmd)
    lines = output.splitlines()
    line_nums = []
    for line in lines:
        line = line.split(" ")
        char = list(filter(None, line))
        line_num = char[2]
        line_nums.append(int(line_num))
    return line_nums

# given the file name and  line number(start), return the code of the line number and the endline num
def process_file(filename, line_num):

    code = ""
    cnt_braket = 0
    found_start = False
    found_end = False

    with open(filename, "r") as f:
        for i, line in enumerate(f):
            if(i >= (line_num - 1)):
                code += line

                if (not line.startswith("//")) and line.count("{") > 0:
                    found_start = True
                    cnt_braket += line.count("{")

                if (not line.startswith("//")) and line.count("}") > 0:
                    cnt_braket -= line.count("}")

                if cnt_braket == 0 and found_start == True:
                    found_end = True
                    return code, i+1

def get_diff_num(filename):
    diff_start_lines = []
    with open(filename, "r") as patch:
        for i, line in enumerate(patch):
            if line.startswith("@@ "):
                if not i == 0:
                    diff_start_lines.append(i)
        diff_start_lines.append(i+1)
    return diff_start_lines

def get_enumerate(filename):
    patch = open(filename, "r")
    return enumerate(patch)

def get_diff_information(filename,diff_start_lines):
    block_num = 0
    archor = []
    count = 0
    for diff_start_line in diff_start_lines:
        # reset some values
        count+=1
        minus_count = 0
        plus_count = 0
        before = None
        after = None
        start_line_num = None
        minus_pos = []
        plus_pos = []
        patch=[]
        for j, l in get_enumerate(filename):
            if count == len (diff_start_lines):
                if j == diff_start_line - 1:
                    patch.append(l)
                    if l.startswith("-"):
                        minus_count += 1
                        minus_pos.append(j-start_line_num)
                    if l.startswith("+"):
                        plus_count += 1
                        plus_pos.append(j-start_line_num)
                    block_num = j
                    before = list(map(int, before))
                    after = list(map(int, after))
                    if len(archor)==0:
                        archor.append([before, after, minus_count, plus_count, minus_pos, plus_pos, patch,after[0],minus_count,0])
                    else:
                        diff_value = archor[-1][8]+ minus_count
                        insert_after = after[0] + archor[-1][8]
                        last_end = archor[-1][1][0]+archor[-1][1][1]-1
                        archor.append([before, after, minus_count,plus_count,minus_pos,plus_pos,patch,insert_after,diff_value,last_end])
                    break

                if block_num <= j < diff_start_line-1:
                    patch.append(l)
                    if l.startswith("@@ "):
                        start_line_num = j
                        pos = l.find("@@ ")
                        end = l.find(" @@ ")
                        modified = l[pos + 3:end]
                        modified = modified.split(" ")
                        before = modified[0]
                        before = before.replace("-", "")
                        before = before.split(",")
                        after = modified[1]
                        after = after.replace("+", "")
                        after = after.split(",")
                        # now our source files are after-modified

                    if l.startswith("-"):
                        minus_count += 1
                        minus_pos.append(j-start_line_num)

                    if l.startswith("+"):
                        plus_count += 1
                        plus_pos.append(j-start_line_num)
                elif j<block_num:
                    continue
                else:
                    block_num = j
                    before = list(map(int, before))
                    after = list(map(int, after))
                    if len(archor) == 0:
                        archor.append(
                            [before, after, minus_count, plus_count, minus_pos, plus_pos, patch, after[0], minus_count,
                             0])
                    else:
                        diff_value = archor[-1][8] + minus_count
                        insert_after = after[0] + archor[-1][8]
                        last_end = archor[-1][1][0] + archor[-1][1][1] - 1
                        archor.append([before, after, minus_count, plus_count, minus_pos, plus_pos, patch, insert_after,
                                       diff_value, last_end])
                    break
            else:
                if block_num <= j < diff_start_line:
                    patch.append(l)
                    if l.startswith("@@ "):
                        start_line_num = j
                        pos = l.find("@@ ")
                        end = l.find(" @@ ")
                        modified = l[pos + 3:end]
                        modified = modified.split(" ")
                        before = modified[0]
                        before = before.replace("-", "")
                        before = before.split(",")
                        after = modified[1]
                        after = after.replace("+", "")
                        after = after.split(",")
                        # now our source files are after-modified

                    if l.startswith("-"):
                        minus_count += 1
                        minus_pos.append(j-start_line_num)

                    if l.startswith("+"):
                        plus_count += 1
                        plus_pos.append(j-start_line_num)
                elif j<block_num:
                    continue
                else:
                    block_num = j
                    before = list(map(int, before))
                    after = list(map(int, after))
                    if len(archor) == 0:
                        archor.append(
                            [before, after, minus_count, plus_count, minus_pos, plus_pos, patch, after[0], minus_count,
                             0])
                    else:
                        diff_value = archor[-1][8] + minus_count
                        insert_after = after[0] + archor[-1][8]
                        last_end = archor[-1][1][0] + archor[-1][1][1] - 1
                        archor.append([before, after, minus_count, plus_count, minus_pos, plus_pos, patch, insert_after,
                                       diff_value, last_end])
                    break

    return archor

c_cpp_csv = pd.read_csv("commits.csv")
vul_number=0
path = "data/"
split_path = "split_data/"
for index, row in c_cpp_csv.iterrows(): #commit_id, files_changed, CWE ID, project, CVE ID, Summary, commit_message, codeLink
    print(index, '/', len(c_cpp_csv))
    try:
        commit_id = row["commit_id"]
        commit_date = row["commit_date"]
        diff = row["files_changed"]
        if not(row["CWE ID"] is None) and not(row["CWE ID"]=="none"):
            CWE_ID = str(row["CWE ID"])
        else:
            CWE_ID = "others"
        files_changed = []
        project = row["project"]
        for i in diff.split("<_**next**_>"):
            files_changed.append(ast.literal_eval(i))
        # discard the patch changing multiple files
        if len(files_changed) > 1:
            continue
        for file in files_changed:
            file_with_dir = file["filename"]
            pos = file_with_dir.rfind('/')
            if pos > 0:
                filename = file_with_dir[pos+1:]
                file_dir = commit_id + "/"+ file_with_dir[:pos]
            elif pos == 0:
                filename = file_with_dir[1:]
                file_dir = commit_id
            else:
                filename = file_with_dir
                file_dir = commit_id
            raw_url = file["raw_url"]
            if "patch" in file:
                patch = file["patch"]
            else:
                patch = ""
            type_pos = filename.find('.')
            if type_pos > 0:
                only_name = filename[:type_pos]
                only_type = filename[type_pos+1:]
            else:
                only_name = filename
                only_type = "not know"
                
            if only_type in ["c", "C","cc","cxx","cpp","c++","Cpp"]:
                sourcefiles = get_sourcefiles(raw_url)
                if not os.path.exists(path+only_type + '/'+project + '/'+ CWE_ID + '/'+file_dir):
                    os.makedirs(path+only_type + '/'+project + '/'+ CWE_ID + '/'+file_dir)
                sourcefile_dir = path+ only_type + '/'+project + '/'+ CWE_ID +'/'+ file_dir + '/' + filename 
                patchfile_dir = path + only_type + '/'+project + '/'+ CWE_ID +'/'+ file_dir + '/' + only_name + '_' + 'patch.txt'
                with open(sourcefile_dir,"w+") as source_file, open(patchfile_dir,"w+") as patch_file:
                    source_file.write(sourcefiles)
                    patch_file.write(patch)
            #get functions: if vul? not vul?
            if only_type=="c":
                num = get_diff_num(patchfile_dir)
                archors = get_diff_information(patchfile_dir,num)
                block_num = 0
                block_total = len(archors)
                for archor in archors:
                    block_num+=1
                    del_line_pos = archor[4]
                    add_line_pos = archor[5]
                    patch_start = int(archor[1][0])
               
                    patch_lines = int(archor[0][1])+archor[3]
                    patch_end = patch_start + patch_lines -1
                    source_end = patch_start + int(archor[1][1])-1
                    last_end = archor[9]
                    wrote = False
         
                    add_patch_file_dir = path+ only_type + '/'+project +'/'+ CWE_ID+ '/'+ file_dir + '/' +"add_patch_"+filename 
                    with open(sourcefile_dir,"r") as before, open(add_patch_file_dir,"a") as after:
                        lines = before.readlines()
                        flen = len(lines)
                        for i in range(flen):
                            if last_end-1 < i <= source_end - 1:
                                if i ==0:
                                    after.write(lines[i])
                                    continue
                                if (patch_start-1<= i <= source_end-1):
                                    if wrote == False:
                                        for patch_line in archor[6][1:]:
                                            if patch_line.startswith("+"):
                                                patch_line = patch_line.replace("+","//fix_flaw_line_below:\n//",1)
                                            if patch_line.startswith("-"):
                                                patch_line = patch_line.replace("-","//flaw_line_below:\n",1)
                                            if not patch_line.endswith("\n"):
                                                patch_line = patch_line + "\n"
                                            after.write(patch_line)
                                        wrote = True
                                else:
                                    after.write(lines[i])
                            if block_num == block_total and source_end<flen and i > source_end - 1:
                                after.write(lines[i])
                line_nums = get_line_numbers(add_patch_file_dir,"c")
                if len(line_nums) > 0:
                    for line_num in line_nums:
                        code,i = process_file(add_patch_file_dir, line_num)
                        if "//flaw_line_below:" in code or "//fix_flaw_line_below:\n//" in code:
                            vul_number+=1
                            split_vul_dir = f"./{split_path}vul"+ '/'+project
                            if not os.path.exists(split_vul_dir):
                                os.makedirs(split_vul_dir)
                            split_vul_file = split_vul_dir+'/'+commit_date+"__"+CWE_ID+"__"+"line"+str(i)+"__"+filename
                            with open (split_vul_file,"w+") as vulFun:
                                vulFun.write(code)
                        else:
                            split_nonevul_dir = f"./{split_path}nonevul" + '/'+project 
                            if not os.path.exists(split_nonevul_dir):
                                os.makedirs(split_nonevul_dir)
                            split_nonevul_file = split_nonevul_dir+'/'+commit_date+"__"+CWE_ID+"__"+"line"+str(i)+"__"+filename
                            with open (split_nonevul_file,"w+") as nonVulFun:
                                nonVulFun.write(code)
                   
                    
            elif only_type in ["C","cc","cxx","cpp","c++","Cpp"]:
                print("\n\n\n cppcppcppcppcppcppcppcppcppcppcppcppcppcppcppcpp \n\n\n")
                num = get_diff_num(patchfile_dir)
                archors = get_diff_information(patchfile_dir,num)
                block_num = 0
                block_total = len(archors)
                for archor in archors:
                    block_num+=1
                    del_line_pos = archor[4]
                    add_line_pos = archor[5]
                    patch_start = int(archor[1][0])

                    patch_lines = int(archor[0][1])+archor[3]
                    patch_end = patch_start + patch_lines -1
                    source_end = patch_start + int(archor[1][1])-1
                    last_end = archor[9]
                    wrote = False

                    add_patch_file_dir = path+ only_type + '/'+project +'/'+ CWE_ID+ '/'+ file_dir + '/' +"add_patch_"+filename 
                    with open(sourcefile_dir,"r") as before, open(add_patch_file_dir,"a") as after:
                        lines = before.readlines()
                        flen = len(lines)
                        for i in range(flen):
                            if last_end-1 < i <= source_end - 1:
                                if i ==0:
                                    after.write(lines[i])
                                    continue
                                if (patch_start-1<= i <= source_end-1):
                                    if wrote == False:
                                        for patch_line in archor[6][1:]:
                                            if patch_line.startswith("+"):
                                                patch_line = patch_line.replace("+","//fix_flaw_line_below:\n//",1)
                                            if patch_line.startswith("-"):
                                                patch_line = patch_line.replace("-","//flaw_line_below:\n",1)
                                            if not patch_line.endswith("\n"):
                                                patch_line = patch_line + "\n"
                                            after.write(patch_line)
                                        wrote = True
                                else:
                                    after.write(lines[i])
                            if block_num == block_total and source_end<flen and i > source_end - 1:
                                after.write(lines[i])
                line_nums = get_line_numbers(add_patch_file_dir,"c++")
                if len(line_nums) > 0:
                    for line_num in line_nums:
                        code,i = process_file(add_patch_file_dir, line_num)
                        if "//flaw_line_below:" in code or "//fix_flaw_line_below:\n//" in code:
                            vul_number+=1
                            split_vul_dir = f"./{split_path}vul"+ '/'+project
                            if not os.path.exists(split_vul_dir):
                                os.makedirs(split_vul_dir)
                            split_vul_file = split_vul_dir+'/'+commit_date+"__"+CWE_ID+"__"+"line"+str(i)+"__"+filename
                            with open (split_vul_file,"w+") as vulFun:
                                vulFun.write(code)
                        else:
                            split_nonevul_dir = f"./{split_path}nonevul" + '/'+project 
                            if not os.path.exists(split_nonevul_dir):
                                os.makedirs(split_nonevul_dir)
                            split_nonevul_file = split_nonevul_dir+'/'+commit_date+"__"+CWE_ID+"__"+"line"+str(i)+"__"+filename
                            with open (split_nonevul_file,"w+") as nonVulFun:
                                nonVulFun.write(code)
      
    except Exception as e:
        traceback.print_exc(file=sys.stdout)
        print("reason", e)
        print("\n commit_id:"+str(commit_id)+ "!")
        print("\n index:"+str(index)+ "!")
        continue