# Surveillance

Surveillance and phylogenetics, with agents: pathogen genomes that evolve along the chains of transmission (`ssl.Genomes`), and samples of cases (`ssl.CaseSampler`) and of the environment, such as wastewater (`ssl.EnvironmentalSampler`). With `Genomes`, each sample has its genomes; without, its strains, if the disease has them.

- `genomes.py`: `Genomes`, and reading FASTA files
- `samplers.py`: `CaseSampler` and `EnvironmentalSampler`
