"""Build data version v3 from the public sources named in CW1.

Label:    is_exploited = 1 if the CVE is in the CISA Known Exploited Vulnerabilities catalogue
Features: only information available when the CVE is PUBLISHED (from the NVD record):
          CVSS v3.x vector + scores (CNA score preferred), CWE, assigner (CNA), vendor,
          description keywords, publication timing.

Leakage guards (deliberately EXCLUDED because they are added after exploitation is known):
  cisaExploitAdd / cisaActionDue / cisaRequiredAction, SSVC 'exploitation' decision,
  reference tags (e.g. 'Exploit'), vulnStatus / lastModified, EPSS (itself an exploitation model).

    python src/build_v3.py --nvd-dir ext/ --kev ext/kev.csv --out data/vuln_v3.csv
"""
import argparse
import glob
import json
import lzma
import os

import pandas as pd

KEYWORDS = {
    "kw_rce": ["remote code execution", "execute arbitrary code", "arbitrary code execution"],
    "kw_auth_bypass": ["authentication bypass", "bypass authentication", "unauthenticated"],
    "kw_sqli": ["sql injection"],
    "kw_cmd_injection": ["command injection", "os command"],
    "kw_priv_esc": ["privilege escalation", "escalate privileges", "elevation of privilege"],
    "kw_path_traversal": ["path traversal", "directory traversal"],
    "kw_xss": ["cross-site scripting", "xss"],
    "kw_dos": ["denial of service"],
    "kw_memory": ["buffer overflow", "out-of-bounds", "use-after-free", "use after free"],
    "kw_wordpress_plugin": ["wordpress plugin", "plugin for wordpress"],
}
V3_FIELDS = ["attackVector", "attackComplexity", "privilegesRequired", "userInteraction",
             "scope", "confidentialityImpact", "integrityImpact", "availabilityImpact"]


def pick_cvss(metrics: dict):
    """Prefer the CNA's (Secondary) score: it exists at publication time, whereas NVD's
    own (Primary) analysis is prioritised for high-profile CVEs and would leak signal."""
    for key in ("cvssMetricV31", "cvssMetricV30"):
        rows = metrics.get(key) or []
        for typ in ("Secondary", "Primary"):
            for m in rows:
                if m.get("type") == typ:
                    return m
    return None


def parse_item(it: dict) -> dict:
    desc = next((d["value"] for d in it.get("descriptions", []) if d["lang"] == "en"), "")
    low = desc.lower()
    m = pick_cvss(it.get("metrics", {}))
    row = {
        "cve_id": it["id"],
        "pub_date": it["published"][:10],
        "assigner": it.get("sourceIdentifier", "unknown"),
        "vendor": "unknown",
        "cwe": "NVD-CWE-noinfo",
        "desc_len": len(desc),
        "has_cvss": int(m is not None),
        "cvss_score": m["cvssData"]["baseScore"] if m else None,
        "exploitability_score": m.get("exploitabilityScore") if m else None,
        "impact_score": m.get("impactScore") if m else None,
    }
    for f in V3_FIELDS:
        row[f] = m["cvssData"].get(f, "NONE_GIVEN") if m else "NONE_GIVEN"
    for aff in it.get("affected", []):
        for a in aff.get("affectedData", []):
            if a.get("vendor"):
                row["vendor"] = a["vendor"].strip().lower()
                break
    for w in it.get("weaknesses", []):
        vals = [d["value"] for d in w.get("description", []) if d["value"].startswith("CWE-")]
        if vals:
            row["cwe"] = vals[0]
            break
    for k, words in KEYWORDS.items():
        row[k] = int(any(w in low for w in words))
    return row


def load_nvd(nvd_dir: str) -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(nvd_dir, "CVE-20*.json.xz"))):
        data = json.load(lzma.open(path))
        for it in data["cve_items"]:
            if it.get("vulnStatus") == "Rejected":
                continue
            rows.append(parse_item(it))
        print(f"{os.path.basename(path)}: {len(rows):,} rows so far")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvd-dir", required=True)
    ap.add_argument("--kev", required=True)
    ap.add_argument("--out", default="data/vuln_v3.csv")
    ap.add_argument("--start", default="2022-01-01")
    args = ap.parse_args()

    df = load_nvd(args.nvd_dir)
    df = df[df["pub_date"] >= args.start].drop_duplicates("cve_id")
    kev = pd.read_csv(args.kev, usecols=["cveID", "dateAdded"])
    df["is_exploited"] = df["cve_id"].isin(set(kev["cveID"])).astype(int)
    df.to_csv(args.out, index=False)
    print(f"v3: {df.shape}, exploited={df['is_exploited'].sum():,} "
          f"({df['is_exploited'].mean():.3%}), "
          f"{df['pub_date'].min()} -> {df['pub_date'].max()}")


if __name__ == "__main__":
    main()
