"""Build a nitrogen-free CH4/O2 sub-mechanism of GRI-Mech 3.0.

GRI-Mech 3.0 (Smith et al., http://combustion.berkeley.edu/gri-mech/) ships with
Cantera (BSD-3). For oxy-methane (no air) every N- and Ar-containing species is
inert or absent, so we drop them: 34 species, 217 reactions.
"""
from pathlib import Path
import cantera as ct

OUT = Path(__file__).resolve().parent / "ch4_o2.yaml"


def build(path: Path = OUT) -> ct.Solution:
    full = ct.Solution("gri30.yaml")
    species = [s for s in full.species()
               if "N" not in s.composition and "Ar" not in s.composition]
    names = {s.name for s in species}
    reactions = []
    for r in full.reactions():
        if not all(k in names for k in {**r.reactants, **r.products}):
            continue
        reactions.append(r)
    gas = ct.Solution(thermo="ideal-gas", kinetics="gas", species=species,
                      reactions=reactions, transport_model="mixture-averaged")
    gas.write_yaml(str(path), skip_user_defined=False)
    return gas


def load() -> ct.Solution:
    if not OUT.exists():
        build()
    return ct.Solution(str(OUT))


if __name__ == "__main__":
    g = build()
    print(f"wrote {OUT}: {g.n_species} species, {g.n_reactions} reactions")
