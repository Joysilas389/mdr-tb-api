#!/usr/bin/env python3
"""
DR-TB Extractor — Scenario A: MDR-TB (code 6) vs Sensitive (code 1)
Run: cd ~/storage/downloads && python3 extract_mdr_vs_sensitive.py
"""
import csv, os, random, sys

random.seed(2026)

DL = os.path.expanduser("~/storage/downloads")
INPUT_FILE = os.path.join(DL, "Brazilian_SINAN-TB_original_2001-01_2020-04.csv")
OUTPUT_FILE = os.path.join(DL, "drtb_mdr_vs_sensitive.csv")

if not os.path.isfile(INPUT_FILE):
    print(f"ERROR: {INPUT_FILE} not found"); sys.exit(1)

print(f"Input:  {INPUT_FILE}")
print(f"Output: {OUTPUT_FILE}")
print("Extracting: MDR-TB (code 6) vs Drug-Sensitive (code 1)")

with open(INPUT_FILE, "r", encoding="latin-1") as f:
    header_line = f.readline().strip()

SEP = ";"
cols = [c.strip().strip('"') for c in header_line.split(SEP)]
col_idx = {c: i for i, c in enumerate(cols)}

IDX = {
    "TEST_SENSI": col_idx["TEST_SENSI"],
    "NU_IDADE_N": col_idx.get("NU_IDADE_N"),
    "IDADE": col_idx.get("IDADE"),
    "CS_SEXO": col_idx.get("CS_SEXO"),
    "TRATAMENTO": col_idx.get("TRATAMENTO"),
    "RAIOX_TORA": col_idx.get("RAIOX_TORA"),
    "FORMA": col_idx.get("FORMA"),
    "AGRAVAIDS": col_idx.get("AGRAVAIDS"),
    "HIV": col_idx.get("HIV"),
    "AGRAVALCOO": col_idx.get("AGRAVALCOO"),
    "AGRAVDIABE": col_idx.get("AGRAVDIABE"),
    "AGRAVTABAC": col_idx.get("AGRAVTABAC"),
    "AGRAVDROGA": col_idx.get("AGRAVDROGA"),
    "BACILOSC_E": col_idx.get("BACILOSC_E"),
    "CULTURA_ES": col_idx.get("CULTURA_ES"),
    "TRAT_SUPER": col_idx.get("TRAT_SUPER"),
    "TRATSUP_AT": col_idx.get("TRATSUP_AT"),
}

def g(fields, key):
    i = IDX.get(key)
    if i is None or i >= len(fields): return ""
    return fields[i].strip().strip('"')

def parse_age(fields):
    a = g(fields, "IDADE")
    if a:
        try:
            v = int(float(a))
            if 1 <= v <= 110: return v
        except: pass
    a = g(fields, "NU_IDADE_N")
    if a:
        try:
            code = int(float(a))
            unit = code // 1000; val = code % 1000
            if unit == 4 and 1 <= val <= 110: return val
            elif unit == 3: return max(1, val // 12)
        except: pass
    return None

TX = {"1":"New","2":"Relapse","3":"Re_entry","5":"Transfer"}
SX = {"0":"Female","1":"Male","F":"Female","M":"Male","2":"Female"}
YN = {"1":"Yes","2":"No"}
HV = {"1":"Positive","2":"Negative"}
SM = {"1":"Positive","2":"Negative"}
CU = {"1":"Positive","2":"Negative"}
XR = {"1":"Suspicious","2":"Normal","3":"Other"}
FM = {"1":"Pulmonary","2":"Extrapulmonary","3":"Both"}

sensitive = []
mdr = []
total = 0

print("\nReading...")
with open(INPUT_FILE, "r", encoding="latin-1") as f:
    f.readline()
    for line in f:
        total += 1
        if total % 300000 == 0:
            print(f"  {total:,} rows... DS={len(sensitive):,} MDR={len(mdr):,}")
        fields = line.strip().split(SEP)
        tv = g(fields, "TEST_SENSI")

        # ONLY code 1 (sensitive) and code 6 (MDR)
        if tv == "1":
            dr = 0
        elif tv == "6":
            dr = 1
        else:
            continue

        age = parse_age(fields)
        if age is None: continue

        hiv_raw = g(fields, "HIV") or g(fields, "AGRAVAIDS")
        sup_raw = g(fields, "TRAT_SUPER") or g(fields, "TRATSUP_AT")

        row = {
            "drug_resistance": dr, "age": age,
            "sex": SX.get(g(fields, "CS_SEXO"), ""),
            "hiv_status": HV.get(hiv_raw, ""),
            "treatment_history": TX.get(g(fields, "TRATAMENTO"), ""),
            "smear_result": SM.get(g(fields, "BACILOSC_E"), ""),
            "diabetes": YN.get(g(fields, "AGRAVDIABE"), ""),
            "alcohol_use": YN.get(g(fields, "AGRAVALCOO"), ""),
            "smoking": YN.get(g(fields, "AGRAVTABAC"), ""),
            "illicit_drugs": YN.get(g(fields, "AGRAVDROGA"), ""),
            "tb_form": FM.get(g(fields, "FORMA"), ""),
            "chest_xray": XR.get(g(fields, "RAIOX_TORA"), ""),
            "culture_result": CU.get(g(fields, "CULTURA_ES"), ""),
        }

        if dr == 0: sensitive.append(row)
        else: mdr.append(row)

print(f"\nTotal rows: {total:,}")
print(f"Sensitive (code 1): {len(sensitive):,}")
print(f"MDR-TB (code 6):    {len(mdr):,}")

# Balance
n_each = min(len(sensitive), len(mdr))
print(f"Sampling {n_each} per class = {n_each*2} total")

random.shuffle(sensitive); random.shuffle(mdr)
sampled = sensitive[:n_each] + mdr[:n_each]
random.shuffle(sampled)

fieldnames = ["drug_resistance","age","sex","hiv_status","treatment_history",
    "smear_result","diabetes","alcohol_use","smoking","illicit_drugs",
    "tb_form","chest_xray","culture_result"]

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in sampled: writer.writerow(row)

ds = sum(1 for r in sampled if r["drug_resistance"]==0)
drc = sum(1 for r in sampled if r["drug_resistance"]==1)
print(f"\nSaved: {OUTPUT_FILE}")
print(f"DS-TB: {ds}, MDR-TB: {drc}, Total: {len(sampled)}")
print("\nUpload 'drtb_mdr_vs_sensitive.csv' to Claude.")
