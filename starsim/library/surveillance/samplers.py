"""
Surveillance: samples of cases, and of the environment (e.g. wastewater), as a surveillance system takes them

With `ssl.Genomes`, each sample has its genomes, for phylogenetics; without, its strains, if the disease has them.

Used with: agents; declared and coded modules
"""
import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
from .genomes import Genomes, as_time

__all__ = ['CaseSampler', 'EnvironmentalSampler']


class Sampler(ss.Analyzer):
    """ What the samplers share: the disease, the times, who can be sampled, and the genomes or strains of those sampled """
    compartmental = False # Samples agents

    def __init__(self, times, pool=None, disease=None, **kwargs):
        super().__init__(**kwargs)
        self.times = times
        self.pool = pool
        self.disease = disease
        self.rows = []
        return

    def init_post(self):
        """ Find the disease, the genomes (if any), and the step of each time """
        super().init_post()
        sim = self.sim
        if self.disease is None:
            if len(sim.diseases) != 1:
                errormsg = f'The sim has {len(sim.diseases)} diseases, so give {type(self).__name__}(disease=...) one of {sc.strjoin(sim.diseases.keys())}'
                raise ValueError(errormsg)
            self.disease = sim.diseases[0].name
        self.dis = sim.diseases[self.disease]
        found = [c for c in sim.connectors.values() if isinstance(c, Genomes) and c.dis is self.dis]
        self.genomes = found[0] if found else None
        self.steps = [ss.connectors.to_ti(sim, t, name=f'the time {t} of {type(self).__name__}') for t in sc.tolist(self.times)]
        return

    def pool_uids(self):
        """ Who can be sampled: the agents in `pool` (a state of the disease, by name, or a function of the sim), or by default, those infectious """
        dis, pool = self.dis, self.pool
        if callable(pool):
            out = pool(self.sim)
        elif pool is not None:
            out = dis[pool]
        elif getattr(dis, 'graph', None) is not None and dis.graph.infectious:
            out = ss.uids.concatenate([dis[s.name].uids for s in dis.graph.infectious]).unique()
        else:
            out = dis.infectious
        if isinstance(out, ss.BoolArr):
            out = out.uids
        return ss.uids(out)

    def describe_uids(self, uids):
        """ The infection, haplotype, and strain of each of some agents, as columns """
        out = {}
        if self.genomes is not None:
            self.genomes.update() # Give this step's infections their genomes
            inf = self.genomes.infection.raw[uids]
            out['infection'] = inf
            haps = np.full(len(inf), -1, dtype=np.int64)
            has = inf >= 0
            haps[has] = self.genomes.haplotype(inf[has]) # Numbered as they are sampled
            out['haplotype'] = haps
        strains = getattr(self.dis, 'strains', None)
        if strains is not None:
            strat = next(s for s in self.sim.groups.strats if s.name == strains.name)
            out['strain'] = np.array(strat.labels, dtype=object)[np.asarray(self.sim.people[strat.attr].raw[uids], dtype=int)] # The strains each carries (e.g. 'A+B' for two)
        else: # A disease with strains of its own records them in its infection log (see ss.Disease.log_infections())
            log = getattr(self.dis, 'infection_log', None)
            entries = log.entries() if log is not None else {}
            if 'strain' in entries:
                last = pd.Series(entries['strain'], index=entries['target']).groupby(level=0).last() # The strain of each agent's last infection
                out['strain'] = last.reindex(np.asarray(uids)).to_numpy(dtype=object)
        return out

    def now(self):
        """ The time of this step, as a date or a number (as in an infection log) """
        return as_time(self.t.tvec[self.ti])

    @property
    def samples(self):
        """ The samples, as a dataframe """
        return sc.dataframe(pd.concat(self.rows, ignore_index=True) if self.rows else pd.DataFrame())


class CaseSampler(Sampler):
    """
    Samples of cases: on each of some days, a number of agents drawn at random from a pool (by default, those infectious), as routine sequencing of positive tests does

    Each sample (a row of `samples`) has the time and time index (`ti`), the agent, and with `ssl.Genomes`, their
    infection and haplotype (for `ssl.Genomes.to_fasta()` and `to_newick()`), and with strains, their strain. With
    fewer agents in the pool than wanted, all of them are sampled.

    Args:
        times (list): when to take samples: dates, or times on the sim's timeline (see `ss.Timeline.to_time()`)
        n (int/list): how many to sample each time, or at each of the times
        pool (str/func): who can be sampled: a state of the disease, by name (e.g. `'diagnosed'`), or a function of the sim giving UIDs or a boolean state; by default, those infectious
        disease (str): the disease (default: the only one)
        kwargs (dict): passed to `ss.Analyzer`

    Examples:
        ```python
        cases = ssl.CaseSampler(times=['2020-03-01', '2020-04-01'], n=50)
        sim = ss.Sim(start='2020-01-01', dur=120, n_agents=5000, diseases='sis', networks='random', connectors=ssl.Genomes(), analyzers=cases)
        sim.run()
        sim.analyzers.casesampler.samples
        ```
    """
    def __init__(self, times, n=10, pool=None, disease=None, **kwargs):
        super().__init__(times, pool=pool, disease=disease, **kwargs)
        self.n = n
        self.choose = ss.random(name='choose') # A random number for each agent, the smallest of which are sampled
        return

    def init_post(self):
        super().init_post()
        self.n_by_step = dict(zip(self.steps, np.broadcast_to(self.n, len(self.steps)).tolist()))
        return

    def step(self):
        """ Take a sample, if it is time to """
        n = self.n_by_step.get(self.ti)
        if n is None:
            return
        uids = self.pool_uids()
        if len(uids) > n:
            uids = uids[np.sort(np.argsort(self.choose.rvs(uids), kind='stable')[:n])]
        row = dict(t=[self.now()]*len(uids), ti=self.ti, uid=uids) | self.describe_uids(uids)
        self.rows.append(pd.DataFrame(row))
        return


class EnvironmentalSampler(Sampler):
    """
    Samples of the environment, such as wastewater: on each of some days, the total shed by the agents in each catchment, and what it holds

    Each row of `samples` is one strain (or, with `ssl.Genomes`, one haplotype) in one catchment at one time: its
    total shedding (`load`), its fraction of the catchment's total (`fraction`), and the number of agents shedding it.
    This suits wastewater surveillance (e.g. of SARS-CoV-2 or polio) and other samples of a shared environment.

    Args:
        times (list): when to take samples: dates, or times on the sim's timeline (see `ss.Timeline.to_time()`)
        shedding (str/func): how much each agent in the pool sheds: a state of the disease, by name (e.g. a viral load), or a function of the sim and the UIDs; by default, 1 each
        catchments (`ss.geo.geography`/func): the catchment each agent is in: the shapes of a geography, at the points of the agents (from the sim's network with points, such as `ssl.RankNet`), or a function of the sim giving the catchment of every agent (by UID; -1 for none); by default, one catchment for all
        pool (str/func): who sheds: as for `ssl.CaseSampler` (by default, those infectious)
        disease (str): the disease (default: the only one)
        kwargs (dict): passed to `ss.Analyzer`

    Examples:
        ```python
        sheds = ss.geo.geography('sewersheds.geojson')
        ww = ssl.EnvironmentalSampler(times=range(10, 100, 7), catchments=sheds)
        sim = ss.Sim(n_agents=5000, diseases='sis', networks=ssl.RankNet(places=sheds), connectors=ssl.Genomes(), analyzers=ww)
        sim.run()
        sim.analyzers.environmentalsampler.samples
        ```
    """
    def __init__(self, times, shedding=None, catchments=None, pool=None, disease=None, **kwargs):
        super().__init__(times, pool=pool, disease=disease, **kwargs)
        self.shedding = shedding
        self.catchments = catchments
        return

    def catchment_of(self, uids):
        """ The catchment of each of some agents """
        c = self.catchments
        if c is None:
            return np.zeros(len(uids), dtype=int)
        if callable(c):
            return np.asarray(c(self.sim))[uids]
        nets = [net for net in self.sim.networks.values() if hasattr(net, 'x') and hasattr(net, 'y')]
        if len(nets) != 1:
            errormsg = f'Finding the catchments of a geography needs the points of the agents, from the one network that has them (e.g. ssl.RankNet), but the sim has {len(nets)}; give catchments as a function of the sim instead'
            raise ValueError(errormsg)
        return c.locate(nets[0].x.raw[uids], nets[0].y.raw[uids])

    def step(self):
        """ Take a sample, if it is time to """
        if self.ti not in self.steps:
            return
        uids = self.pool_uids()
        if callable(self.shedding):
            load = np.asarray(self.shedding(self.sim, uids), dtype=float)
        elif self.shedding is not None:
            load = np.asarray(self.dis[self.shedding].raw[uids], dtype=float)
        else:
            load = np.ones(len(uids))
        df = pd.DataFrame(dict(catchment=self.catchment_of(uids), load=load) | self.describe_uids(uids))
        df = df[df.catchment >= 0]
        keys = ['catchment'] + [k for k in ['haplotype', 'strain'] if k in df.columns]
        out = df.groupby(keys, sort=True).agg(load=('load', 'sum'), n=('load', 'size')).reset_index()
        out = out[out.load > 0]
        out['fraction'] = out.load/out.groupby('catchment').load.transform('sum')
        out.insert(0, 'ti', self.ti)
        out.insert(0, 't', [self.now()]*len(out))
        self.rows.append(out)
        return
