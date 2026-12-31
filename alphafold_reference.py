import json
import hashlib
from pathlib import Path
from Bio import SeqIO
from Bio.PDB import MMCIFParser
from Bio.PDB.DSSP import make_dssp_dict
from Bio.SeqUtils import seq1
import pandas as pd

cif = Path("data/raw/alphafold_P04637.cif")
dssp_file = Path("data/processed/alphafold_P04637.dssp")

sequence = str(
    SeqIO.read("data/raw/P04637.fasta", "fasta").seq
)

structure = MMCIFParser(QUIET=True).get_structure(
    "p53", str(cif)
)

chain = structure[0]["A"]

dssp, _ = make_dssp_dict(str(dssp_file))

def to_q3(ss):
    if ss in {"H", "G", "I"}:
        return "H"
    if ss in {"E", "B"}:
        return "E"
    return "C"

rows = []

for pos in range(1, 394):

    residue = chain[pos]
    aa = seq1(residue.resname)

    assert aa == sequence[pos - 1]

    annotation = dssp[("A", (" ", pos, " "))]

    dssp_aa = annotation[0]
    assert (
        dssp_aa == aa
        or (dssp_aa.islower() and aa == "C")
    )

    rows.append({
        "position": pos,
        "amino_acid": aa,
        "DSSP": annotation[1],
        "Q3": to_q3(annotation[1]),
        "pLDDT": residue["CA"].bfactor,
        "accessible_surface_A2": annotation[2],
        "phi": annotation[3],
        "psi": annotation[4]
    })

df = pd.DataFrame(rows)

df.to_csv(
    "results/alphafold_p53_reference.csv",
    index=False
)

domain = df[df.position.between(94, 312)]

summary = {
    "source": "RCSB Mol* export, AF_AFP04637F1",
    "uniprot": "P04637",
    "cif_sha256": hashlib.sha256(
        cif.read_bytes()
    ).hexdigest(),
    "total_residues": len(df),
    "global_mean_pLDDT": df.pLDDT.mean(),
    "domain_residues": len(domain),
    "domain_mean_pLDDT": domain.pLDDT.mean(),
    "mutation_sites": df[
        df.position.isin([175, 220, 273])
    ].to_dict(orient="records")
}

Path(
    "results/alphafold_summary.json"
).write_text(json.dumps(summary, indent=2))

print(json.dumps(summary, indent=2))
