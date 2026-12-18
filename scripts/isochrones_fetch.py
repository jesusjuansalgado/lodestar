"""
Download the pre-main-sequence isochrone grids used for the subgroup ages, into data/isochrones/ (gzip), with a
provenance file recording sources, parameters and checksums.

  PARSEC v1.2S   CMD 3.9 web form (stev.oapd.inaf.it), Gaia DR4 passbands, solar metallicity (Z = 0.0152),
                 log age 5.8-7.7 in steps of 0.01 dex, Kroupa IMF (the IMF does not change the isochrones)
  BHAC15         Baraffe et al. (2015), Gaia G, G_BP, G_RP file from the authors' site (passband version not
                 stated in the file; DR2 era)
  SPOTS          Somers et al. (2020), Zenodo record 3593339: unspotted (f000) and spotted isochrones with
                 spot filling factors 0.34 (f034) and 0.51 (f051), Gaia G, BP, RP. Spots make young stars look
                 younger in the HR diagram, as magnetic inhibition of convection does (Feiden 2016), whose grids
                 are not used here.

The PARSEC server sends its own certificate without the intermediate (ZeroSSL RSA DV SSL CA 2, issued by Sectigo
Public Server Authentication Root R46). If verification fails, put that intermediate in a CA bundle and pass it
with REQUESTS_CA_BUNDLE; never disable verification.

    python scripts/isochrones_fetch.py   -> data/isochrones/{parsec_v1.2S_gaiaDR4,bhac15_gaia,spots_f000,...}.gz
"""
import gzip
import hashlib
import json
import re
import time
from pathlib import Path

import requests

from lodestar.paths import DATA

OUT = Path(DATA) / "isochrones"
CMD = "https://stev.oapd.inaf.it/cgi-bin/cmd"
PARSEC_FORM = dict(
    cmd_version="3.9", track_parsec="parsec_CAF09_v1.2S", track_colibri="parsec_CAF09_v1.2S_S_LMC_08_web",
    track_postagb="no", n_inTPC="10", eta_reimers="0.2", kind_interp="1", kind_postagb="-1",
    photsys_file="tab_mag_odfnew/tab_mag_gaiaDR4.dat", photsys_version="YBCnewVega",
    dust_sourceM="dpmod60alox40", dust_sourceC="AMCSIC15", kind_mag="2", kind_dust="0",
    extinction_av="0.0", extinction_coeff="constant", extinction_curve="cardelli", kind_LPV="1",
    imf_file="tab_imf/imf_kroupa_orig.dat", isoc_isagelog="1", isoc_lagelow="5.8", isoc_lageupp="7.7",
    isoc_dlage="0.01", isoc_ismetlog="0", isoc_zlow="0.0152", isoc_zupp="0.0152", isoc_dz="0.0",
    output_kind="0", output_evstage="1", output_gzip="0", submit_form="Submit")
BHAC15 = "https://perso.ens-lyon.fr/isabelle.baraffe/BHAC15dir/BHAC15_iso.GAIA"
SPOTS = "https://zenodo.org/api/records/3593339/files/{}.isoc/content"
HEADERS = {"User-Agent": "lodestar-isochrones/1.0"}          # Zenodo refuses the default client name


def save(name, text, source, extra=None):
    OUT.mkdir(parents=True, exist_ok=True)
    raw = text.encode()
    (OUT / f"{name}.gz").write_bytes(gzip.compress(raw, mtime=0))
    rec = dict(file=f"{name}.gz", source=source, sha256_uncompressed=hashlib.sha256(raw).hexdigest(),
               bytes_uncompressed=len(raw), retrieved=time.strftime("%Y-%m-%d"))
    if extra:
        rec.update(extra)
    print(f"  {name}: {len(raw)} bytes")
    return rec


def parsec():
    r = requests.post(CMD, data=PARSEC_FORM, timeout=600)
    r.raise_for_status()
    m = re.search(r"href=\"?(\.\./tmp/output\d+\.dat)", r.text)
    if not m:
        raise SystemExit("CMD did not return an output file:\n" + r.text[:2000])
    # extinction coefficients A_lambda/A_V that CMD reports for this photometric system
    ext = re.search(r"A<sub>&lambda;</sub>/A<sub>V</sub></th>(.*?)</tr>", r.text, re.S)
    coeff = re.findall(r"<td>([0-9.]+)</td>", ext.group(1)) if ext else []
    f = requests.get("https://stev.oapd.inaf.it/" + m.group(1).replace("../", ""), timeout=600)
    f.raise_for_status()
    return save("parsec_v1.2S_gaiaDR4", f.text, CMD,
                dict(form=PARSEC_FORM, A_lambda_over_A_V=dict(zip(["G", "G_BP", "G_RP", "G_RVS"], coeff))))


def main():
    prov = {"parsec_v1.2S_gaiaDR4": parsec()}
    r = requests.get(BHAC15, timeout=300)
    r.raise_for_status()
    prov["bhac15_gaia"] = save("bhac15_gaia", r.text, BHAC15)
    for f in ("f000", "f034", "f051"):
        r = requests.get(SPOTS.format(f), headers=HEADERS, timeout=300)
        r.raise_for_status()
        prov[f"spots_{f}"] = save(f"spots_{f}", r.text, SPOTS.format(f))
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"wrote {OUT}/provenance.json")


if __name__ == "__main__":
    main()
