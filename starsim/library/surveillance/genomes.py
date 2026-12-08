"""
Pathogen genomes that evolve along the chains of transmission, for phylogenetics

Each infection's genome is its source's, with the mutations drawn along the branch between them.
Only the mutations are kept, as each genome's differences from a reference sequence.

Used with: agents; declared and coded modules
"""
import os
import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss

__all__ = ['Genomes']

base_bytes = np.frombuffer(b'ACGT', dtype=np.uint8) # For writing sequences quickly
base_index = {b:i for i,b in enumerate('ACGT')}
fasta_exts = ('.fasta', '.fa', '.fas', '.fna')


def read_fasta(fasta):
    """
    Read the sequences of a FASTA file (or text)

    Args:
        fasta (str): the name of a FASTA file, or its text

    Returns:
        A dict of sequences (strings), by the name of each record
    """
    text = sc.loadtext(fasta) if os.path.isfile(fasta) else fasta
    out = {}
    name = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('>'):
            name = line[1:].split()[0] if len(line) > 1 else str(len(out))
            out[name] = []
        elif line:
            if name is None:
                name = '0'
                out[name] = []
            out[name].append(line)
    return {k:''.join(v).upper() for k,v in out.items()}


def as_sequence(seq, what):
    """ A sequence as a string: as given, or the only record of a FASTA file """
    if seq.endswith(fasta_exts) or os.path.isfile(seq):
        records = read_fasta(seq)
        if len(records) != 1:
            errormsg = f'The FASTA file for {what} has {len(records)} records, not one'
            raise ValueError(errormsg)
        seq = list(records.values())[0]
    return seq.upper()


def as_time(t):
    """ A time of a timeline as a date or a plain number (on its own axis), as in an infection log (see `ss.diseases.InfectionLog.to_df()`) """
    return float(t.value) if isinstance(t, ss.Duration) else t


class Genomes(ss.Connector):
    """
    The genome of the pathogen of each infection, evolving along the chains of transmission

    Each infection's genome is that of the infection of its source (as it was when the source was infected),
    with the mutations along the branch between them: their number drawn from a Poisson distribution with
    a mean of the number of sites times the `rate` times the time between the two infections, at sites drawn
    at random, each changing to one of the other three bases at random (the Jukes–Cantor model; override
    `substitutions()` for another). Seeds start with the founding genome of their strain (`founders`), or the
    reference. An infection whose source is unknown (e.g. by a mixing pool, or with no network) is taken to
    be a seed, so for chains of transmission, use networks.

    Only each genome's differences from the reference are kept, and identical genomes are one haplotype
    (`haplotypes`); each infection is a row of `to_df()`, and each agent's current or last infection is the
    state `infection`. Sequences come from `sequence()` and `to_fasta()`, and the tree of a sample of
    infections from `to_newick()`, for phylogenetic tools; the samplers `ssl.CaseSampler` and
    `ssl.EnvironmentalSampler` record which ones are sampled.

    With `fitness`, each genome has a fitness, the exponential of the sum of the fitness of each of its bases,
    relative to those of the reference (override `fitness_of()` for another model), and each agent's is the state
    `rel_fitness`. The disease's transmissibility (`rel_trans`) of each agent is multiplied by the fitness of their
    current genome, from the step after they are infected, so selection acts on the mutations.

    It is a connector, since it links the disease's infections to their transmissibility; give it as `connectors=`.

    Note: not CRN safe; the mutations of one infection change those drawn for the rest.

    Args:
        disease (str): the disease whose infections are followed (default: the only one)
        length (int): the number of sites (default 1000), if `reference` is not given
        rate (float/`ss.Rate`): the rate of substitutions per site (a number is per year)
        reference (str): the reference sequence, of bases A, C, G, and T, or a FASTA file of one; by default, a random one
        founders (dict): the founding genome of each strain (by its label; see `ss.Strains`), as a sequence or a FASTA file, if not the reference; any base other than A, C, G, or T (e.g. N) is the reference's
        fitness (dataframe/str/array): the fitness of each base at each site, on a log scale (0 for no effect): a dataframe or CSV file with columns `site` (counted from 1), `nt` (the base), and `fitness`, or an array of sites by bases (A, C, G, T)
        kwargs (dict): passed to `ss.Connector`

    Examples:
        ```python
        import starsim as ss
        import starsim.library as ssl

        genomes = ssl.Genomes(length=10_000, rate=ss.peryear(1e-3))
        cases = ssl.CaseSampler(times=[50, 100], n=20)
        sim = ss.Sim(n_agents=5000, diseases='sis', networks='random', connectors=genomes, analyzers=cases, dur=150)
        sim.run()
        genomes, cases = sim.connectors.genomes, sim.analyzers.casesampler
        print(genomes.to_fasta(cases.samples))
        print(genomes.to_newick(cases.samples))
        ```
    """
    needs_infection_log = True

    def __init__(self, disease=None, length=1000, rate=1e-3, reference=None, founders=None, fitness=None, **kwargs):
        super().__init__(**kwargs)
        self.disease = disease
        self.length = length
        self.rate = rate
        self.reference = reference
        self.founders = founders
        self.fitness = fitness
        self.dist = ss.Dist(distname='Genomes') # The random numbers of the mutations
        self.define_states(
            ss.IntArr('infection', default=-1, label='Current or last infection'),
            ss.FloatArr('rel_fitness', default=1.0, label='Fitness of the current or last infection'),
        )
        return

    def init_pre(self, sim):
        """ Find the disease, and read the reference, founders, and fitness """
        super().init_pre(sim)
        if self.disease is None:
            if len(sim.diseases) != 1:
                errormsg = f'The sim has {len(sim.diseases)} diseases, so give ssl.Genomes(disease=...) one of {sc.strjoin(sim.diseases.keys())}'
                raise ValueError(errormsg)
            self.disease = sim.diseases[0].name
        self.dis = sim.diseases[self.disease]
        self.rate_per_year = float(self.rate.to('year').value) if isinstance(self.rate, ss.TimePar) else float(self.rate)
        if self.reference is not None:
            self.reference = as_sequence(self.reference, 'the reference')
            self.length = len(self.reference)
            self.ref = self.encode(self.reference, 'the reference')
        else:
            self.ref = None # Drawn in init_post(), once the random numbers are ready

        # Fitness, as an array of sites by bases
        fit = self.fitness
        if isinstance(fit, str):
            fit = pd.read_csv(fit)
        if isinstance(fit, pd.DataFrame):
            arr = np.zeros((self.length, 4))
            arr[fit['site'].to_numpy(dtype=int) - 1, [base_index[b.upper()] for b in fit['nt']]] = fit['fitness'].to_numpy(dtype=float)
            fit = arr
        if fit is not None:
            fit = np.asarray(fit, dtype=float)
            if fit.shape != (self.length, 4):
                errormsg = f'The fitness has the shape {fit.shape}, but the genome has {self.length} sites, so it would be ({self.length}, 4)'
                raise ValueError(errormsg)
        self.log_fitness = fit

        # The infections, one entry each (the first `n` of each array), and the haplotypes
        self.n = 0
        self.rows = sc.objdict(target=np.int64, parent=np.int64, ti=np.int64, branch_length=float, n_mutations=np.int64, haplotype=np.int64, strain=object)
        for key,dtype in self.rows.items():
            self.rows[key] = np.empty(0, dtype=dtype)
        self.haplotypes = [] # The mutations of each haplotype, as a dict of {site: base} where it differs from the reference
        self.hap_index = {} # The index of each haplotype, by its mutations
        self.hap_fitness = []
        return

    def init_post(self):
        """ Draw the reference sequence, if not given, and the founders' mutations """
        super().init_post()
        if self.ref is None:
            self.ref = self.dist.rng.integers(0, 4, self.length).astype(np.uint8)
            self.dist.jump()
            self.reference = base_bytes[self.ref].tobytes().decode()
        self.ref_list = self.ref.tolist() # For quick lookups, one site at a time
        self.founder_muts = {}
        for label,seq in (self.founders or {}).items():
            seq = as_sequence(seq, f'the founder of "{label}"')
            arr = self.encode(seq, f'the founder of "{label}"', missing=True)
            sites = np.flatnonzero((arr != self.ref) & (arr < 4))
            self.founder_muts[label] = {int(s):int(arr[s]) for s in sites}
        self.founder_haps = {None:self.add_haplotype({})} # The reference, the founder of strains without their own
        self.founder_haps |= {label:self.add_haplotype(muts) for label,muts in self.founder_muts.items()}
        return

    def encode(self, seq, what, missing=False):
        """ A sequence as an array of bases (0 to 3 for A, C, G, T); with `missing`, any other base is 4 """
        if len(seq) != self.length:
            errormsg = f'{what} has {len(seq)} bases, but the genome has {self.length}; align it to the reference first'
            raise ValueError(errormsg)
        arr = np.frombuffer(seq.encode(), dtype=np.uint8)
        out = np.full(len(arr), 4, dtype=np.uint8)
        for b,i in base_index.items():
            out[arr == ord(b)] = i
        if not missing and (out == 4).any():
            errormsg = f'{what} has bases other than A, C, G, and T, e.g. at site {np.flatnonzero(out == 4)[0] + 1}'
            raise ValueError(errormsg)
        return out

    def substitutions(self, n, rng):
        """
        Draw substitutions, by the Jukes–Cantor model: each at a site drawn at random, to one of the other three bases at random; override for another

        For example, Kimura's model draws a shift of 2 (a transition: A to G, C to T, and back) more often than one of 1 or 3 (a transversion).

        Args:
            n (int): how many to draw
            rng (`np.random.Generator`): the random numbers to use

        Returns:
            sites (array): the site of each
            shifts (array): how far along A, C, G, T (and around again) each moves the base at its site: 1, 2, or 3
        """
        return rng.integers(0, self.length, n), rng.integers(1, 4, n)

    def fitness_of(self, mutations):
        """ The fitness of a genome (its mutations, as a dict by site), as a multiplier on transmissibility: the exponential of the sum of the fitness of its bases, relative to the reference's; 1 with no fitness given """
        if self.log_fitness is None or not mutations:
            return 1.0
        sites = np.fromiter(mutations.keys(), dtype=int)
        alts = np.fromiter(mutations.values(), dtype=int)
        return float(np.exp((self.log_fitness[sites, alts] - self.log_fitness[sites, self.ref[sites]]).sum()))

    def add_haplotype(self, mutations):
        """ The index of a haplotype, adding it if new """
        key = frozenset(mutations.items())
        hap = self.hap_index.get(key)
        if hap is None:
            hap = len(self.haplotypes)
            self.hap_index[key] = hap
            self.haplotypes.append(mutations)
            self.hap_fitness.append(self.fitness_of(mutations))
        return hap

    def step(self):
        """ Give each infection since the last step its genome (see `update()`), before this step's transmission """
        self.update()
        return

    def finalize(self):
        """ Give the infections of the last step their genomes """
        self.update()
        super().finalize()
        return

    def update(self):
        """ Give each infection logged since the last call its genome, and its agent their fitness: called on each step, and by the samplers, which sample after the step's infections """
        dis = self.dis
        log = dis.infection_log
        n = self.n
        if len(log) == n:
            return
        new = log.entries(start=n)
        k = len(new['target'])
        rng = self.dist.rng
        rows = self.rows
        years = dis.t.yearvec
        targets = new['target'].astype(np.int64)
        sources = new['source'].astype(float)
        strains = new['strain'].astype(object) if 'strain' in new else np.full(k, None, dtype=object)
        tis = new['ti']

        # The parent of each: the current infection of the source (which may be among these), if known, else none (a seed)
        parent = np.full(k, -1, dtype=np.int64)
        known = sources >= 0 # NaN compares False
        parent[known] = self.infection.raw[sources[known].astype(np.int64)]
        within = np.flatnonzero(known & np.isin(sources, targets))
        if len(within): # Infected by someone infected among these: their latest infection before this one
            latest = {}
            ends = np.flatnonzero(np.isin(targets, sources[within]))
            infected_within = set(within.tolist())
            for j in np.union1d(within, ends).tolist():
                if j in infected_within and sources[j] in latest:
                    parent[j] = latest[sources[j]]
                latest[targets[j]] = n + j
        if n + k > len(rows.target): # Grow the arrays, doubling them
            for key,arr in rows.items():
                rows[key] = np.concatenate([arr, np.empty(max(n + k, 2*len(arr)) - len(arr), dtype=arr.dtype)])
        rows.ti[n:n+k] = tis
        has = parent >= 0
        branch = np.where(has, years[tis] - years[rows.ti[np.maximum(parent, 0)]], 0.0)
        haps = np.array([self.founder_haps.get(s, self.founder_haps[None]) for s in strains], dtype=np.int64) if self.founder_muts else np.full(k, self.founder_haps[None], dtype=np.int64)
        before = has & (parent < n)
        haps[before] = rows.haplotype[parent[before]]

        # The mutations along each branch: their number, then each in turn
        n_muts = rng.poisson(self.length*self.rate_per_year*branch)
        sites, shifts = self.substitutions(int(n_muts.sum()), rng)
        sites, shifts = sites.tolist(), shifts.tolist()
        ref = self.ref_list
        starts = np.concatenate([[0], np.cumsum(n_muts)]).tolist()
        for j in np.flatnonzero((n_muts > 0) | (parent >= n)).tolist(): # In order, so a parent among these is done before its children
            if parent[j] >= n:
                haps[j] = haps[parent[j] - n]
            if n_muts[j]:
                muts = dict(self.haplotypes[haps[j]])
                for site,shift in zip(sites[starts[j]:starts[j+1]], shifts[starts[j]:starts[j+1]]):
                    base = (muts.get(site, ref[site]) + shift) % 4
                    if base == ref[site]:
                        muts.pop(site, None)
                    else:
                        muts[site] = base
                haps[j] = self.add_haplotype(muts)
        self.dist.jump()

        # Record them
        for key,val in dict(target=targets, parent=parent, branch_length=branch, n_mutations=n_muts, haplotype=haps, strain=strains).items():
            rows[key][n:n+k] = val
        self.n = n + k
        self.infection.raw[targets] = np.arange(n, n + k)

        # Fitness: each agent's transmissibility is that of their current genome
        if self.log_fitness is not None or type(self).fitness_of is not Genomes.fitness_of:
            uids = ss.uids(targets)
            fit = np.array(self.hap_fitness)[haps]
            dis.rel_trans[uids] = dis.rel_trans[uids]*fit/self.rel_fitness[uids]
            self.rel_fitness[uids] = fit
        return

    def col(self, key):
        """ A column of the infections, as an array (see `to_df()`) """
        return self.rows[key][:self.n]

    def to_df(self):
        """ A table of the infections: who was infected (`target`), the infection of their source (`parent`, -1 for a seed), the time, the strain, the length of the branch (in years) and the number of mutations on it, and the haplotype """
        df = sc.dataframe({k:self.col(k) for k in self.rows.keys() if k != 'ti'})
        tvec = self.dis.t.tvec
        df.insert(0, 't', [as_time(tvec[ti]) for ti in self.col('ti')])
        df.index.name = 'infection'
        if 'strain' in df.columns and df['strain'].isna().all():
            df = df.drop(columns='strain')
        return df

    def infections(self, which):
        """ Infection indices from a sampler's samples (a dataframe with a column `infection`), or as given """
        if isinstance(which, pd.DataFrame):
            which = which['infection']
        return np.asarray(which, dtype=np.int64)

    def sequence(self, haplotype):
        """ The sequence of a haplotype (see `haplotypes`), as a string """
        seq = self.ref.copy()
        muts = self.haplotypes[haplotype]
        if muts:
            seq[np.fromiter(muts.keys(), dtype=int)] = np.fromiter(muts.values(), dtype=int)
        return base_bytes[seq].tobytes().decode()

    def label(self, infection):
        """ The name of an infection, in FASTA and Newick: the agent and the infection """
        infection = int(infection)
        return f'agent{self.rows.target[infection]}_inf{infection}'

    def to_fasta(self, infections=None, haplotypes=None, filename=None):
        """
        The sequences of some infections (or haplotypes), as FASTA text

        Args:
            infections (array/dataframe): the infections (by index; see `to_df()`), or the samples of a sampler (`ssl.CaseSampler.samples`); by default, every infection
            haplotypes (array): haplotypes instead (e.g. those of `ssl.EnvironmentalSampler.samples`), named by their index
            filename (str): if given, also save it to this file

        Returns:
            The FASTA text
        """
        lines = []
        if haplotypes is not None:
            for h in np.unique(np.asarray(haplotypes, dtype=int)):
                lines += [f'>haplotype{h}', self.sequence(h)]
        else:
            infs = np.arange(self.n) if infections is None else self.infections(infections)
            for i in infs:
                lines += [f'>{self.label(i)}', self.sequence(self.rows.haplotype[i])]
        text = '\n'.join(lines) + '\n'
        if filename is not None:
            sc.savetext(filename, text)
        return text

    def to_newick(self, infections=None, times=None, filename=None):
        """
        The genealogy of some infections, as a Newick tree, with branch lengths in years

        Each transmission splits a lineage in two: the source's, which goes on, and the new infection's. The tips are
        the infections given, at the times they were sampled, and lineages that lead to none of them are left out. With
        more than one seed, their trees are joined at the time of the first seed.

        Args:
            infections (array/dataframe): the infections to put at the tips (by index), or the samples of a sampler (`ssl.CaseSampler.samples`, whose times are used); by default, every infection
            times (array): when each was sampled, as a time index (default: when each was infected)
            filename (str): if given, also save it to this file

        Returns:
            The Newick text
        """
        years = self.dis.t.yearvec
        parent, when = self.col('parent'), years[self.col('ti')]
        if infections is None:
            infs = np.arange(self.n)
        else:
            if isinstance(infections, pd.DataFrame) and times is None:
                times = infections['ti'].to_numpy()
            infs = self.infections(infections)
        tip_time = {} # The time each sampled infection is a tip at (the first time, if sampled more than once)
        for k,inf in enumerate(infs.tolist()):
            tip_time.setdefault(inf, when[inf] if times is None else years[int(times[k])])

        # The lineages that lead to a tip, and the events along each: the infections it causes (of those), and its sampling
        keep = np.zeros(self.n, dtype=bool)
        todo = np.array(list(tip_time), dtype=np.int64)
        while len(todo): # Up the tree, a generation at a time
            todo = todo[~keep[todo]]
            keep[todo] = True
            todo = parent[todo][parent[todo] >= 0]
        events = {i:[] for i in np.flatnonzero(keep).tolist()}
        for i in np.flatnonzero(keep & (parent >= 0)).tolist():
            events[int(parent[i])].append((when[i], 0, i))
        for i,t in tip_time.items():
            events[i].append((t, 1, i))

        # The tree of each lineage, last first, so that each infection's tree is ready before its parent's (which is earlier)
        sub = {} # Each lineage's tree: (text, time of its top)
        join = lambda a, b, t: a if b is None else b if a is None else (f'({a[0]}:{a[1] - t:.6g},{b[0]}:{b[1] - t:.6g})', t)
        for i in sorted(events, reverse=True):
            tree = None
            for t,kind,j in sorted(events[i], reverse=True): # From the last event back
                tree = join(tree, (self.label(i), t) if kind else sub.pop(j), t)
            sub[i] = tree
        roots = [sub[i] for i in sorted(sub)]
        if not roots:
            return ';'
        start = when[parent < 0].min()
        if len(roots) == 1:
            text, t = roots[0]
            text = f'{text}:{t - start:.6g};' if t > start else f'{text};'
        else:
            text = '(' + ','.join(f'{r[0]}:{r[1] - start:.6g}' for r in roots) + ');'
        if filename is not None:
            sc.savetext(filename, text)
        return text
