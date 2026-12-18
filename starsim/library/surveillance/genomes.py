"""
Pathogen genomes that evolve along the chains of transmission, for phylogenetics

Each infection's genome is its source's, with the substitutions drawn along the branch between them.
Only the substitutions of each branch are kept, and a genome is read off by following the branches
back to its seed, so that nothing is stored per infection but its branch.

Used with: agents; declared and coded modules
"""
import os
import math
import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss

__all__ = ['Genomes']

bases = 'ACGT'
base_bytes = np.frombuffer(b'ACGT', dtype=np.uint8) # For writing sequences quickly
base_index = {b:i for i,b in enumerate(bases)}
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


def as_snp(site, frm, to):
    """ A substitution in the usual notation, counting sites from 1: e.g. `C241T`, the base `C` at site 241 becoming `T` """
    return f'{bases[frm]}{site + 1}{bases[to]}'


def grow(arr, n):
    """ An array with room for `n` entries, doubling its length if it is too short """
    if n > len(arr):
        arr = np.concatenate([arr, np.empty(max(n, 2*len(arr)) - len(arr), dtype=arr.dtype)])
    return arr


class Genomes(ss.Connector):
    """
    The genome of the pathogen of each infection, evolving along the chains of transmission

    Each infection's genome is that of the infection of its source (as it was when the source was infected),
    with the substitutions along the branch between them: their number drawn from a Poisson distribution with
    a mean of the number of sites times the `rate` times the time between the two infections, at sites drawn
    at random, each changing to one of the other three bases at random (the Jukes–Cantor model; override
    `substitutions()` for another). Seeds start with the founding genome of their strain (`founders`), or the
    reference. An infection whose source is unknown (e.g. by a mixing pool, or with no network) is taken to
    be a seed, so for chains of transmission, use networks.

    Each infection is a row of `to_df()`, with the number of substitutions along its branch (`n_mutations`),
    and `to_df(mutations=True)` adds the substitutions themselves, in the usual notation (`C241T`, the base
    `C` at site 241 becoming `T`); the substitutions of one branch are `branch_mutations()`, and a genome's
    differences from the reference are `mutations()`. Only the branches are stored, and a genome is read off
    by following them back to its seed, so a run costs little more than the infection log it follows.
    Each agent's current or last infection is the state `infection`. Sequences come from `sequence()` and
    `to_fasta()`, and the tree of a sample of infections from `to_newick()`, for phylogenetic tools; the
    samplers `ssl.CaseSampler` and `ssl.EnvironmentalSampler` record which ones are sampled. Identical
    genomes are one haplotype, numbered by `haplotype()` as they are asked for (`haplotypes`).

    With `fitness`, each genome has a fitness, the exponential of the sum of the fitness of each of its bases,
    relative to those of the reference (override `fitness_of()` for another model), and each agent's is the state
    `rel_fitness`. The disease's transmissibility (`rel_trans`) of each agent is multiplied by the fitness of their
    current genome, from the step after they are infected, so selection acts on the mutations. Fitness is the one
    way the genomes act back on the epidemic: without it, they are an output, and change nothing about the run.

    It is a connector, since it links the disease's infections to their transmissibility; give it as `connectors=`.

    Note: not CRN safe; the mutations of one infection change those drawn for the rest.

    Args:
        disease (str): the disease whose infections are followed (default: the only one)
        length (int): the number of sites (default 1000), if `reference` is not given
        rate (float/`ss.Rate`): the rate of substitutions per site (a number is per year)
        reference (str): the reference sequence, of bases A, C, G, and T, or a FASTA file of one; by default, a random one
        founders (dict): the founding genome of each strain (by its label; see `ss.Strains`, or for a disease written as code, `ss.Disease.log_infections()`), as a sequence or a FASTA file, if not the reference; any base other than A, C, G, or T (e.g. N) is the reference's
        fitness (dataframe/str/array): the fitness of each base at each site, on a log scale (0 for no effect): a dataframe or CSV file with columns `site` (counted from 1), `nt` (the base), and `fitness`, or an array of sites by bases (A, C, G, T)
        scale (float): what to multiply the fitness by, for data on a different scale (e.g. 0.1 to temper its effect)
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
        print(genomes.to_df(mutations=True).head())
        print(genomes.to_fasta(cases.samples))
        print(genomes.to_newick(cases.samples))

        # A founding genome for each strain (the strains go to the disease); N is the reference's base
        founders = dict(A='ref.fasta', B='B.fasta') # Or sequences, e.g. B='N'*240 + 'T' + 'N'*759
        genomes = ssl.Genomes(reference='ref.fasta', founders=founders)
        sim = ss.Sim(diseases=ss.SIS(strains=ss.Strains(['A', 'B'])), networks='random', connectors=genomes)
        ```
    """
    needs_infection_log = True

    def __init__(self, disease=None, length=1000, rate=1e-3, reference=None, founders=None, fitness=None, scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.disease = disease
        self.length = length
        self.rate = rate
        self.reference = reference
        self.founders = founders
        self.fitness = fitness
        self.scale = scale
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
            fit = np.asarray(fit, dtype=float)*self.scale
            if fit.shape != (self.length, 4):
                errormsg = f'The fitness has the shape {fit.shape}, but the genome has {self.length} sites, so it would be ({self.length}, 4)'
                raise ValueError(errormsg)
        self.fitness_table = fit
        self.has_fitness = fit is not None or type(self).fitness_of is not Genomes.fitness_of

        # The infections, one entry each (the first `n` of each array)
        self.n = 0 # How many infections
        self.rows = sc.objdict(target=np.int64, parent=np.int64, ti=np.int64, branch_length=float, n_mutations=np.int64, fitness=float, strain=object)
        for key,dtype in self.rows.items():
            self.rows[key] = np.empty(0, dtype=dtype)

        # The substitutions of every branch, in one flat array, each infection's being `mut_start[i]` to `mut_start[i+1]`
        self.n_mut = 0 # How many substitutions
        self.mut_site = np.empty(0, dtype=np.int64)
        self.mut_shift = np.empty(0, dtype=np.int64)
        self.mut_start = np.zeros(1, dtype=np.int64)

        # The haplotypes, numbered as they are asked for (see `haplotype()`)
        self.haplotypes = [] # The mutations of each, as a dict of {site: base} where it differs from the reference
        self.hap_index = {} # The number of each, by its mutations
        return

    def init_post(self):
        """ Draw the reference sequence, if not given, and work out the founders' mutations and fitness """
        super().init_post()
        if self.ref is None:
            self.ref = self.dist.rng.integers(0, 4, self.length).astype(np.uint8)
            self.dist.jump()
            self.reference = base_bytes[self.ref].tobytes().decode()
        self.ref_list = self.ref.tolist() # For quick lookups, one site at a time
        self.fit_flat = self.fitness_table.ravel().tolist() if self.fitness_table is not None else None # Likewise, as site*4 + base
        self.founder_muts = {None:{}} # The mutations of the founder of each strain, and of a strain without one
        for label,seq in (self.founders or {}).items():
            seq = as_sequence(seq, f'the founder of "{label}"')
            arr = self.encode(seq, f'the founder of "{label}"', missing=True)
            sites = np.flatnonzero((arr != self.ref) & (arr < 4))
            self.founder_muts[label] = {int(s):int(arr[s]) for s in sites}
        self.founder_logfit = {k:np.log(self.fitness_of(m)) for k,m in self.founder_muts.items()} if self.has_fitness else {}
        self.agent_muts = {} # The mutations of each agent's current genome, kept only to work out fitness as it changes
        self.agent_logfit = {} # Likewise their log fitness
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

        Each is a site and a shift: how far the base at that site moves along A, C, G, T, and around again, which
        is 1, 2, or 3 for any of the other three bases. A shift says what happens to whatever base is there, so it
        does not need the genome it acts on, and is applied when the genome is read off (see `mutations()`).

        For example, Kimura's model draws a shift of 2 (a transition: A to G, C to T, and back) more often than one
        of 1 or 3 (a transversion), which is `rng.choice([1, 2, 3], n, p=[q, 1 - 2*q, q])` for a transversion rate `q`.

        Args:
            n (int): how many to draw
            rng (`np.random.Generator`): the random numbers to use

        Returns:
            sites (array): the site of each
            shifts (array): how far along A, C, G, T (and around again) each moves the base at its site: 1, 2, or 3
        """
        return rng.integers(0, self.length, n), rng.integers(1, 4, n)

    def fitness_of(self, mutations):
        """ The fitness of a genome (its mutations, as a dict of {site: base}), as a multiplier on transmissibility: the exponential of the sum of the fitness of its bases, relative to the reference's; 1 with no fitness given """
        if self.fitness_table is None or not mutations:
            return 1.0
        sites = np.fromiter(mutations.keys(), dtype=int, count=len(mutations))
        alts = np.fromiter(mutations.values(), dtype=int, count=len(mutations))
        return float(np.exp((self.fitness_table[sites, alts] - self.fitness_table[sites, self.ref[sites]]).sum()))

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
        """ Give each infection logged since the last call the substitutions of its branch, and its agent their fitness: called on each step, and by the samplers, which sample after the step's infections """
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
        if n + k > len(rows.target): # Grow the arrays, doubling them
            for key,arr in rows.items():
                rows[key] = grow(arr, n + k)
        rows.ti[n:n+k] = tis
        rows.target[n:n+k] = targets
        rows.strain[n:n+k] = strains

        # The parent of each: the current infection of the source (which may be among these), if known, else none (a seed)
        parent = np.full(k, -1, dtype=np.int64)
        known = sources >= 0 # NaN compares False
        parent[known] = self.infection.raw[sources[known].astype(np.int64)]
        within = np.flatnonzero(known & np.isin(sources, targets)) # Infected by someone infected among these
        if len(within): # Their parent is their source's latest infection before this one, which is not yet in `infection`
            latest = {}
            ends = np.flatnonzero(np.isin(targets, sources[within])) # Where those sources were themselves infected
            infected_within = set(within.tolist())
            for j in np.union1d(within, ends).tolist(): # In order, so each source's latest infection is known by then
                if j in infected_within and sources[j] in latest:
                    parent[j] = latest[sources[j]]
                latest[targets[j]] = n + j
        rows.parent[n:n+k] = parent

        # The substitutions along the branch to each: their number, then each as a site and a shift
        has = parent >= 0
        branch = np.where(has, years[tis] - years[rows.ti[np.maximum(parent, 0)]], 0.0)
        n_muts = rng.poisson(self.length*self.rate_per_year*branch)
        sites, shifts = self.substitutions(int(n_muts.sum()), rng)
        self.dist.jump()
        m0 = self.n_mut
        self.mut_site = grow(self.mut_site, m0 + len(sites))
        self.mut_shift = grow(self.mut_shift, m0 + len(shifts))
        self.mut_start = grow(self.mut_start, n + k + 1)
        self.mut_site[m0:m0+len(sites)] = sites
        self.mut_shift[m0:m0+len(shifts)] = shifts
        self.mut_start[n+1:n+k+1] = m0 + np.cumsum(n_muts)
        self.n_mut = m0 + len(sites)
        rows.branch_length[n:n+k] = branch
        rows.n_mutations[n:n+k] = n_muts
        self.n = n + k
        self.infection.raw[targets] = np.arange(n, n + k)

        # Fitness: each agent's transmissibility is that of their current genome. This is the only part that needs
        # the genomes themselves, so it is the only part done one infection at a time, and only when there is fitness.
        if self.has_fitness:
            rows.fitness[n:n+k] = self.update_fitness(targets, sources, parent, strains, n_muts, sites, shifts)
        else:
            rows.fitness[n:n+k] = 1.0
        return

    def update_fitness(self, targets, sources, parent, strains, n_muts, sites, shifts):
        """ The fitness of each new infection, and of its agent: that of its parent, with the effect of the substitutions along the branch (which telescopes, so it holds through any reversion) """
        dis = self.dis
        custom = type(self).fitness_of is not Genomes.fitness_of
        muts_of, logfit_of, fit_flat, ref = self.agent_muts, self.agent_logfit, self.fit_flat, self.ref_list
        site_list, shift_list = sites.tolist(), shifts.tolist()
        starts = np.concatenate([[0], np.cumsum(n_muts)]).tolist()
        parents, srcs, labels = parent.tolist(), sources.tolist(), strains.tolist() # Lists, since this loop runs once per infection
        founder_muts, founder_logfit, no_muts = self.founder_muts, self.founder_logfit, self.founder_muts[None]
        logfit = []
        for j,target in enumerate(targets.tolist()):
            if parents[j] >= 0: # From the source's genome
                source = int(srcs[j])
                muts = muts_of.get(source, no_muts)
                lf = logfit_of.get(source, 0.0)
            else: # A seed: the founding genome of its strain
                muts = founder_muts.get(labels[j], no_muts)
                lf = founder_logfit.get(labels[j], 0.0)
            start, end = starts[j], starts[j+1]
            if start != end: # Otherwise the genome is its parent's, and the same dict can stand for both
                muts = dict(muts)
                for i in range(start, end):
                    site = site_list[i]
                    frm = muts.get(site, ref[site])
                    to = (frm + shift_list[i]) % 4
                    if fit_flat is not None:
                        lf += fit_flat[4*site + to] - fit_flat[4*site + frm]
                    if to == ref[site]:
                        muts.pop(site, None) # Back to the reference
                    else:
                        muts[site] = to
            muts_of[target] = muts
            logfit_of[target] = lf
            logfit.append(math.log(self.fitness_of(muts)) if custom else lf)
        fit = np.exp(logfit)
        uids = ss.uids(targets)
        dis.rel_trans[uids] = dis.rel_trans[uids]*fit/self.rel_fitness[uids]
        self.rel_fitness[uids] = fit
        return fit

    def col(self, key):
        """ A column of the infections, as an array (see `to_df()`) """
        return self.rows[key][:self.n]

    def lineage(self, infection):
        """ An infection and every one before it in its chain of transmission, from the infection itself back to its seed """
        out = []
        i = int(infection)
        while i >= 0:
            out.append(i)
            i = self.rows.parent[i]
        return out

    def mutations(self, infection):
        """
        The differences of an infection's genome from the reference, as a dict of `{site: base}`, with sites counted from 0

        The genome is read off by following the chain of transmission back to its seed, and applying the
        substitutions of each branch in turn to the founding genome of the seed's strain.
        """
        path = self.lineage(infection)
        muts = dict(self.founder_muts.get(self.rows.strain[path[-1]], self.founder_muts[None]))
        ref, start = self.ref_list, self.mut_start
        for i in reversed(path):
            for site,shift in zip(self.mut_site[start[i]:start[i+1]].tolist(), self.mut_shift[start[i]:start[i+1]].tolist()):
                base = (muts.get(site, ref[site]) + shift) % 4
                if base == ref[site]:
                    muts.pop(site, None) # Back to the reference
                else:
                    muts[site] = base
        return muts

    def branch_mutations(self, infection):
        """ The substitutions along the branch to an infection from its source, each as `(site, from, to)`, with sites counted from 0; see `to_df(mutations=True)` for them in the usual notation """
        i = int(infection)
        start = self.mut_start
        if start[i] == start[i+1]:
            return []
        parent = self.rows.parent[i]
        muts = self.mutations(parent) if parent >= 0 else dict(self.founder_muts.get(self.rows.strain[i], self.founder_muts[None]))
        ref, out = self.ref_list, []
        for site,shift in zip(self.mut_site[start[i]:start[i+1]].tolist(), self.mut_shift[start[i]:start[i+1]].tolist()):
            frm = muts.get(site, ref[site])
            to = (frm + shift) % 4
            out.append((site, frm, to))
            if to == ref[site]:
                muts.pop(site, None)
            else:
                muts[site] = to
        return out

    def haplotype(self, infections):
        """ The haplotype of each of some infections: the number of its genome among those asked for so far, numbering any that are new (see `haplotypes`) """
        out = []
        for i in self.infections(infections).tolist():
            muts = self.mutations(i)
            key = frozenset(muts.items())
            hap = self.hap_index.get(key)
            if hap is None:
                hap = len(self.haplotypes)
                self.hap_index[key] = hap
                self.haplotypes.append(muts)
            out.append(hap)
        return np.array(out, dtype=np.int64)

    def to_df(self, mutations=False):
        """
        A table of the infections: who was infected (`target`), the infection of their source (`parent`, -1 for a seed), the time, the strain, the length of the branch (in years) and the number of substitutions along it, and the fitness of the genome

        Args:
            mutations (bool): also give the substitutions along each branch, in the usual notation (e.g. `C241T A3029G`); this reads off each genome, so it is slower
        """
        df = sc.dataframe({k:self.col(k) for k in self.rows.keys() if k != 'ti'})
        tvec = self.dis.t.tvec
        df.insert(0, 't', [as_time(tvec[ti]) for ti in self.col('ti')])
        df.index.name = 'infection'
        if mutations:
            df['mutations'] = [' '.join(as_snp(*m) for m in self.branch_mutations(i)) for i in range(self.n)]
        if not self.has_fitness:
            df = df.drop(columns='fitness')
        if 'strain' in df.columns and df['strain'].isna().all():
            df = df.drop(columns='strain')
        return df

    def infections(self, which):
        """ Infection indices from a sampler's samples (a dataframe with a column `infection`), or as given """
        if isinstance(which, pd.DataFrame):
            which = which['infection']
        return np.asarray(which, dtype=np.int64)

    def sequence(self, infection=None, haplotype=None):
        """ The sequence of an infection's genome (or of a haplotype, by number; see `haplotype()`), as a string """
        muts = self.haplotypes[haplotype] if infection is None else self.mutations(infection)
        seq = self.ref.copy()
        if muts:
            seq[np.fromiter(muts.keys(), dtype=int, count=len(muts))] = np.fromiter(muts.values(), dtype=int, count=len(muts))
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
            haplotypes (array): haplotypes instead (e.g. those of `ssl.EnvironmentalSampler.samples`), named by their number
            filename (str): if given, also save it to this file

        Returns:
            The FASTA text
        """
        lines = []
        if haplotypes is not None:
            for h in np.unique(np.asarray(haplotypes, dtype=int)):
                lines += [f'>haplotype{h}', self.sequence(haplotype=h)]
        else:
            infs = np.arange(self.n) if infections is None else self.infections(infections)
            for i in infs:
                lines += [f'>{self.label(i)}', self.sequence(i)]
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
