"""Blind hand-labelling sheet: which vn_phishing_live hosts are legitimate sites that were broken into?

WHY. A feed row says "phishing was reported on this host", not "this host was registered to phish".
One host reported on 3/12/2026 is a long-running shop whose root page is an ordinary online
store; treating its registration and age as an attacker's would put a victim's properties in the
phishing class. A rule split (4/12) put ~112 of 1,666 hosts in "compromised,
confident" and 88 more in "subdomain of an old apex", the second group visibly mixed with
platforms that HOSTED_SUFFIXES does not list. This sheet asks a person to decide both groups.

RULE (exploratory, not preregistered), per unique host:
  out    platform-hosted (hosting.classify), unparsable, or a legacy URL-in-domain row
  out    the apex label carries a lure or brand token (vn_filter tokens + a global list)
  out    a subdomain whose apex has >= 3 distinct subdomains in the feed (platform or attacker infra)
  A      apex host, and registered >= 365 days before first report OR root capture is a multi-page
         site (>= 20 internal links and a CMS marker or > 100 kB)
  B      subdomain of an apex meeting the same age-or-site test
Groups A and B go on the sheet, shuffled, with the group written only to the key file.

INPUTS are copies pulled from the Jetson (data/raw is not synced here):
  --detections  data/raw/vn_phishing_live/detections.csv
  --host-infra  data/raw/host_infra/host_infra.csv
  --page-stats  output of the page-stats pass over landing_live (domain,bytes,int_links,cms,pw,forms)
  --whois       data/interim/whois_vn_ledger.csv (local)
  --titles      dom_file,html_title read from the <title> of each capture. The detections `title`
                column is not usable on July rows: they wrote js_count into that position.
"""
import argparse
import random
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "core" / "lib"))
import hosting  # noqa: E402
import psl  # noqa: E402
import vn_filter  # noqa: E402

GLOBAL_LURE = re.compile(
    r"facebook|faceb|fb-|meta|insta|whatsapp|telegram|zalo|garena|freefire|lienquan|pubg|roblox|steam|"
    r"paypal|apple|icloud|microsoft|office|outlook|onedrive|sharepoint|netflix|amazon|google|gmail|yahoo|"
    r"binance|metamask|coinbase|trust|wallet|crypto|bank|login|signin|verify|verif|secure|account|update|"
    r"support|dhl|fedex|ups|usps|post|spedizion|track|delivery|parcel|toll|refund|claim|bonus|reward|gift|"
    r"prize|airdrop", re.I)

LABELS = ["hacked_legit", "platform_tenant", "attacker_owned", "official", "unclear"]
SEED = 20261204


def lure(apex_label):
    return bool(GLOBAL_LURE.search(apex_label)) or vn_filter._match_tokens(apex_label)


def classify(det, infra, pages, whois):
    d = det.copy()
    d["fd"] = pd.to_datetime(d.first_detected, errors="coerce")
    d = d.sort_values("fd").groupby("domain", as_index=False).first()
    d = d[~d.domain.str.contains(r"[/:]", regex=True)].copy()
    d["cls"] = [hosting.classify(x)[0] for x in d.domain]
    d["rd"] = [psl.registered_domain(x) for x in d.domain]
    d["lure_apex"] = [lure(r.split(".")[0]) for r in d.rd]

    infra = infra.assign(c=pd.to_datetime(infra.whois_created, errors="coerce", utc=True).dt.tz_localize(None))
    created = infra.dropna(subset=["c"]).groupby("registered_domain").c.min()
    whois = whois.assign(c=pd.to_datetime(whois.created, errors="coerce", format="mixed", dayfirst=True,
                                          utc=True).dt.tz_localize(None))
    created = pd.concat([created, whois.dropna(subset=["c"]).groupby("domain").c.min()]).groupby(level=0).min()
    d["created"] = d.rd.map(created)
    d["age_days"] = (d.fd - d.created).dt.days

    d = d.join(pages.groupby("domain").max(), on="domain")
    d["site_like"] = (d.int_links >= 20) & ((d.cms == 1) | (d.bytes > 100_000))
    subs = d[d.cls == "uncertain"].groupby("rd").domain.nunique()
    d["apex_subs"] = d.rd.map(subs).fillna(0).astype(int)
    d["period"] = (d.fd < "2026-07-16").map({True: "dump_2026-07-15", False: "live"})

    def group(r):
        if r.cls in ("platform_hosted", "unclassified") or r.lure_apex:
            return ""
        evidence = (r.age_days >= 365 if pd.notna(r.age_days) else False) or bool(r.site_like)
        old = r.age_days >= 365 if pd.notna(r.age_days) else False
        if r.cls == "uncertain":
            return "B_subdomain_old_apex" if r.apex_subs < 3 and evidence else ""
        return "A_apex_old_or_site" if (old or r.site_like) else ""

    d["rule_group"] = d.apply(group, axis=1)
    return d[d.rule_group != ""].copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", required=True)
    ap.add_argument("--host-infra", required=True)
    ap.add_argument("--page-stats", required=True)
    ap.add_argument("--titles", required=True)
    ap.add_argument("--whois", default=str(ROOT / "data/interim/whois_vn_ledger.csv"))
    ap.add_argument("--out", default=str(ROOT / "data/processed/feed_compromised_review"))
    a = ap.parse_args()

    det = pd.read_csv(a.detections)
    infra = pd.read_csv(a.host_infra, low_memory=False,
                        usecols=["registered_domain", "whois_created"])
    sel = classify(det, infra, pd.read_csv(a.page_stats), pd.read_csv(a.whois))

    titles = pd.read_csv(a.titles).drop_duplicates("dom_file").set_index("dom_file").html_title
    sel["html_title"] = sel.dom_file.map(titles)

    rng = random.Random(SEED)
    order = list(sel.index)
    rng.shuffle(order)
    sel = sel.loc[order].reset_index(drop=True)
    sel["item_id"] = [f"c{i + 1:03d}" for i in range(len(sel))]
    sel["shot_local"] = [f"evidence/{i}.png" if isinstance(s, str) and s else ""
                         for i, s in zip(sel.item_id, sel.shot_file)]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sel[["item_id", "domain", "rd", "shot_file", "dom_file", "scan_uuid"]].to_csv(out / "evidence_map.csv", index=False)
    sel[["item_id", "domain", "rd", "cls", "rule_group", "period", "age_days", "int_links", "cms", "bytes",
         "apex_subs"]].to_csv(out / "rule_key_KEEP_BLINDED.csv", index=False)

    sheet = pd.DataFrame({
        "item_id": sel.item_id,
        "host": sel.domain,
        "registered_domain": sel.rd,
        "first_reported": sel.first_detected,
        "feed_source": sel.sources,
        "page_title_at_capture": sel.html_title,
        "apex_registered": sel.created.dt.strftime("%Y-%m-%d"),
        "screenshot": sel.shot_local,
        "label": "",
        "what_was_hacked_or_owner": "",
        "rationale": "",
    })
    xlsx = out / "compromised_review_sheet.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        sheet.to_excel(xw, index=False, sheet_name="label")
        guide = pd.DataFrame({"label": LABELS, "meaning": [
            "a legitimate site (business, school, blog) that existed before and was broken into",
            "a user page on a hosting or site-builder platform not yet in HOSTED_SUFFIXES",
            "a domain the phisher controls: aged/parked/bought domain, or their own lure infrastructure",
            "the brand's own domain, the feed reported it by mistake",
            "the evidence cannot decide"]})
        guide.to_excel(xw, index=False, sheet_name="guide")
        ws = xw.sheets["label"]
        from openpyxl.worksheet.datavalidation import DataValidation
        dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"I2:I{len(sheet) + 1}")
        for row, path in enumerate(sheet.screenshot, start=2):
            if path:
                c = ws.cell(row=row, column=8)
                c.hyperlink = path
                c.style = "Hyperlink"
        for col, width in zip("ABCDEFGHIJK", (7, 38, 24, 20, 12, 45, 12, 22, 16, 30, 40)):
            ws.column_dimensions[col].width = width
        ws.freeze_panes = "C2"
    print(f"{len(sheet)} items -> {xlsx}")
    print(sel.rule_group.value_counts().to_string())


if __name__ == "__main__":
    main()
