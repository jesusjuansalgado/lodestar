import requests, io, sys

VIZ = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"

def query(url, adql, fmt="csv", timeout=600):
    r = requests.post(url, data={"REQUEST":"doQuery","LANG":"ADQL","FORMAT":fmt,"QUERY":adql}, timeout=timeout)
    r.raise_for_status()
    return r.text

if __name__ == "__main__":
    print(query(VIZ, sys.argv[1]))
