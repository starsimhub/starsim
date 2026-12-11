"""
Spatial networks, in which contacts are determined by where agents are.

These exist for models in which distance matters. A compartmental run can use `GeoNet` only by its mean number of contacts, which leaves out where people are; `DiskNet` and `GridNet` run as agents only. For contacts across real places in a model of any kind, stratify by place instead (`sir.stratify(patch=ss.levels(ss.geo.geography('Kenya'), mobility=ss.geo.gravity(away=0.1)))`): an `ss.RandomNet` then pairs people within each place, with a fraction of their contacts in other places, as a compartmental run does.

Used with: agents and compartments; declared and coded modules
"""
import numpy as np
import numba as nb
import scipy.sparse as spsp
import scipy.spatial as spsl
import sciris as sc
import starsim as ss
from .theoretical import StaticNet

__all__ = ['DiskNet', 'GeoNet', 'GridNet', 'RankNet']

_ = None # Sentinel for "not provided" default arguments

class DiskNet(ss.Network):
    """
    Disk graph in which edges are made between agents located within a user-defined radius.

    Interactions take place within a square with edge length of 1. Agents are
    initialized to have a random position and orientation within this square. On
    each time step, agents advance v*dt in the direction they are pointed. When
    encountering a wall, agents are reflected.

    Edges are formed between two agents if they are within r distance of each other.

    Note: CRN safe.

    Args:
        n_contacts (float): the mean number of contacts of each agent, which sets the radius if `r` is not given (r = sqrt(n_contacts/(pi*N)) for N agents)
        r (float):  radius within which edges are formed, if given (each agent then has about N*pi*r^2 contacts, more as the population grows)
        v (rate):   speed at which agents move, a distance per unit time (e.g. `ss.freqperday(0.05)`)
        pars (dict): the same parameters, as a dict

    Attributes:
        x (FloatArr):       x position, in [0, 1]
        y (FloatArr):       y position, in [0, 1]
        theta (FloatArr):   direction of travel, in radians

    Examples:
        ```python
        import starsim as ss
        import starsim.library as ssl

        sim = ss.Sim(diseases='sis', networks=ssl.DiskNet(r=0.05))
        sim.run()
        ```
    """
    def __init__(self, pars=None, **kwargs):
        """ Initialize """
        super().__init__()
        self.define_pars(
            n_contacts = 10, # Mean contacts per agent, which sets the radius
            r = None, # Radius; if given, used instead of n_contacts
            v = ss.freqperday(0.05), # Velocity
        )
        self.update_pars(pars, **kwargs)
        self.define_states(
            ss.FloatArr('x', default=ss.random(), label='X position'),
            ss.FloatArr('y', default=ss.random(), label='Y position'),
            ss.FloatArr('theta', default=ss.uniform(high=2*np.pi), label='Heading'),
        )
        return

    def step(self):
        # Motion step
        vdt = self.pars.v.to_events(self.t.dt) # The distance moved in the step
        x = (self.x + vdt * np.cos(self.theta)) % 2
        y = (self.y + vdt * np.sin(self.theta)) % 2

        # Wall bounce: after the modulo, positions in (1, 2) have bounced an odd number of times, so reflect them and their heading
        bx = x > 1
        by = y > 1
        self.x[:] = np.where(bx, 2 - x, x)
        self.y[:] = np.where(by, 2 - y, y)
        self.theta[:] = np.where(bx, np.pi - self.theta, self.theta)
        self.theta[:] = np.where(by, -self.theta, self.theta)

        self.add_pairs()
        return

    def add_pairs(self):
        """ Generate contacts """
        uids = self.sim.people.auids
        xy = np.column_stack([self.x.values, self.y.values])
        r = self.pars.r if self.pars.r is not None else np.sqrt(self.pars.n_contacts/(np.pi*max(len(uids), 1)))
        tree = spsl.cKDTree(xy, balanced_tree=False, compact_nodes=False) # Faster to build, for one query
        pairs = tree.query_pairs(r, output_type='ndarray') # Only the pairs within r, rather than every pair; the same positions give the same pairs in the same order
        self.edges['p1'] = uids[pairs[:,0]]
        self.edges['p2'] = uids[pairs[:,1]]
        self.edges['weight'] = np.ones(len(self.p1), dtype=ss.dtypes.float)

        return


class GeoNet(ss.RandomNet):
    """
    Random contacts between real places

    Each agent lives in a place, in proportion to its population. Most of an agent's
    contacts are in their own place, and the rest are in other places, more of them in
    places that are large and near, as in a gravity model: the fraction going from place i
    to place j is in proportion to `pop_j/distance_ij**distance_power`. Within each place, contacts
    are paired at random. A country's places need no download (see `ss.geo.geography`).

    The place of each agent is the state `place`, an index into `geo.names`. Like
    `ss.RandomNet`, this is not CRN safe when people are born or die.

    Args:
        places (str/`ss.geo.geography`): a country by name, or a geography with populations and distances
        level (int): for a country, the administrative level (see `ss.geo.geography`)
        local (float): the fraction of contacts in an agent's own place
        distance_power (float): how quickly contacts fall off with distance: the exponent of the distance, as in `ss.geo.gravity()`
        kwargs (dict): passed to `ss.RandomNet`, e.g. `n_contacts` and `dur`
        pars (dict): the same parameters, as a dict

    Examples:
        ```python
        import starsim as ss
        import starsim.library as ssl

        sim = ss.Sim(n_agents=10_000, diseases='sis', networks=ssl.GeoNet('Kenya', n_contacts=10))
        sim.run()
        ```
    """
    def __init__(self, places='Kenya', level=1, local=0.9, distance_power=2.0, pars=None, **kwargs):
        super().__init__(pars, **kwargs)
        self.geo = places if isinstance(places, ss.geo.geography) else ss.geo.geography(places, level=level)
        if self.geo.populations is None or self.geo.distances is None:
            errormsg = f'ssl.GeoNet() needs the populations and distances of its places, which {self.geo} does not have'
            raise ValueError(errormsg)
        self.local = local
        self.distance_power = distance_power
        self.frac = self.contact_fracs()
        self.define_states(
            ss.IntArr('place', default=ss.choice(a=len(self.geo), p=self.geo.populations/self.geo.populations.sum()), label='Place'),
        )
        return

    def contact_fracs(self):
        """ The fraction of the contacts of the people of each place (rows) that are in each place (columns), as a sparse array """
        pop, dist = self.geo.populations, self.geo.distances
        with np.errstate(divide='ignore'):
            away = pop[None, :]/dist**self.distance_power
        away[~np.isfinite(away)] = 0 # Including each place itself
        totals = away.sum(axis=1, keepdims=True)
        away = np.divide(away, totals, out=np.zeros_like(away), where=totals > 0)
        local = np.where(totals.ravel() > 0, self.local, 1.0) # With nowhere else to go, all are local
        return spsp.csr_array((1 - local)[:, None]*away + np.diag(local))

    def pair(self, inds, n_contacts):
        """ Find edges (see `ss.RandomNet.pair()`): each contact is in a place drawn from the fractions of the agent's own place """
        stubs = np.repeat(inds, n_contacts)
        place = self.draw_places(self.frac, self.place.raw[stubs], self.dist.rng.random(len(stubs)))
        self.dist.jump()
        return self.pair_within(stubs, place, len(self.geo), inds, n_contacts)


def lattice(n, diagonal=False, periodic=False):
    """ A graph of `n` points on a square grid, numbered row by row (see `ssl.GridNet`) """
    import networkx as nx # Lazy import since slow
    side = int(np.ceil(np.sqrt(n)))
    steps = [(0, 1), (1, 0)] + [(1, 1), (1, -1)]*diagonal
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for i in range(n):
        row, col = divmod(i, side)
        for dr, dc in steps:
            r, c = row + dr, col + dc
            if periodic:
                r, c = r % side, c % side
            if 0 <= r < side and 0 <= c < side and r*side + c < n and r*side + c != i:
                graph.add_edge(i, r*side + c)
    return graph


class GridNet(StaticNet):
    """
    Agents on a square grid, in contact with their neighbors

    Agents are placed row by row on the smallest square that holds them, as in lattice
    models of spatial spread. The network is fixed, so agents born later have no
    contacts. Note: CRN safe.

    Args:
        diagonal (bool): if True, agents have 8 neighbors rather than 4
        periodic (bool): if True, the edges of the grid wrap around, so that everyone has the same number of neighbors
        pars (dict): the same parameters, as a dict

    Examples:
        ```python
        import starsim as ss
        import starsim.library as ssl

        sim = ss.Sim(n_agents=2500, diseases='sir', networks=ssl.GridNet(periodic=True))
        sim.run()
        ```
    """
    own_graph = True

    def __init__(self, diagonal=False, periodic=False, pars=None, **kwargs):
        super().__init__(graph=lattice, pars=pars, diagonal=diagonal, periodic=periodic, **kwargs)
        return

    @staticmethod
    def graph_pars():
        return dict(diagonal=False, periodic=False)


class RankNet(ss.RandomNet):
    """
    Contacts mostly with people who live nearby, by rank rather than by distance

    Each agent lives at a point, and each of their contacts is with the person at a random rank
    of distance from them (the nearest person has rank 1), with the chance of rank r in proportion
    to 1/r^alpha, as in the rank-based friendship of Liben-Nowell et al. (2005),
    https://doi.org/10.1073/pnas.0503018102. Since it is rank and not distance that matters,
    contacts are short in dense areas and long in sparse ones.

    The points are the states `x` and `y`: within the shapes of `places` (each agent's place,
    the state `place`, drawn in proportion to their populations), following `density` if given;
    from `density` alone; or, with neither, uniformly in a unit square. With places or a density
    in longitude and latitude, the points are in degrees, and are ranked by distance on the globe.
    Agents without a point (e.g. those born later) are given one when they next form contacts.

    The contacts are made once (`dynamic=False`), unless given `dynamic=True`; a pair who choose each
    other are one contact, so the mean number of contacts is a little below `n_contacts`. Finding
    the contacts takes time in proportion to the square of the number of agents (about ten seconds for
    100,000 agents), using several threads (see `ss.options.threads`).

    Args:
        places (`ss.geo.geography`): places with shapes, to put the agents in (see `ss.geo.geography.sample()`)
        density (str/dict): a population density for the points (see `ss.geo.geography.sample()`)
        alpha (float): how strongly contacts favor those nearby: 0 ignores distance, 1 is the value of Liben-Nowell et al., and more is more local
        kwargs (dict): passed to `ss.RandomNet`, e.g. `n_contacts`
        pars (dict): the same parameters, as a dict

    Examples:
        ```python
        import starsim as ss
        import starsim.library as ssl

        sim = ss.Sim(n_agents=5000, diseases='sis', networks=ssl.RankNet(n_contacts=10))
        sim.run()

        county = ss.geo.geography('Kenya', level=1, places=['Nairobi', 'Kiambu'])
        net = ssl.RankNet(places=county, n_contacts=10) # Agents within the counties' boundaries
        ```
    """
    def __init__(self, places=None, density=None, alpha=1.0, pars=None, **kwargs):
        super().__init__(pars, **sc.mergedicts(dict(dynamic=False), kwargs))
        self.places = places
        self.density = density
        self.alpha = alpha
        self.degrees = (places.lon is not None) if places is not None else (density is not None and not isinstance(density, dict)) # Longitude and latitude, ranked on the globe
        self.placer = ss.Dist(distname='RankNet_points') # Random numbers for the points
        self.define_states(
            ss.FloatArr('x', label='X position (longitude)'),
            ss.FloatArr('y', label='Y position (latitude)'),
            ss.IntArr('place', default=-1, label='Place'),
        )
        return

    def place_agents(self, uids):
        """ Give some agents their points (and places), as the class docstring says """
        rng = self.placer.rng
        n = len(uids)
        if self.places is not None:
            pops = self.places.populations
            p = None if pops is None else pops/pops.sum()
            place = rng.choice(len(self.places), size=n, p=p)
            self.place[uids] = place
            x, y = self.places.sample(place, density=self.density, rng=rng)
        elif self.density is not None:
            grid = ss.geo.read_density(self.density)
            x, y = ss.geo.pixel_points(grid, grid['counts'], n, rng)
        else:
            x, y = rng.random(n), rng.random(n)
        self.x[uids] = x
        self.y[uids] = y
        self.placer.jump() # Reset the RNG manually, as ss.RandomNet does
        return

    def coords(self, uids):
        """ The points of some agents as 3D coordinates, whose straight-line distances rank them as distances on the globe would (in degrees) or on the plane """
        x, y = self.x.raw[uids].astype(float), self.y.raw[uids].astype(float)
        if not self.degrees:
            return x, y, np.zeros_like(x)
        lon, lat = np.radians(x), np.radians(y)
        return np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)

    def pair(self, inds, n_contacts):
        """ Find edges (see `ss.RandomNet.pair()`): each contact of each agent is with the agent at a rank drawn for it, among the agents in `inds` """
        inds = ss.uids(inds)
        missing = inds[np.isnan(self.x.raw[inds])]
        if len(missing):
            self.place_agents(missing)
        n = len(inds)
        counts = np.broadcast_to(np.asarray(n_contacts, dtype=np.int64), (n,))
        if n < 2 or not counts.sum():
            return ss.uids(), ss.uids()
        weights = np.arange(1, n, dtype=float)**(-self.alpha)
        cdf = np.cumsum(weights)
        ranks = np.minimum(np.searchsorted(cdf/cdf[-1], self.dist.rng.random(int(counts.sum()))) + 1, n - 1) # Rank 1 is the nearest
        self.dist.jump()
        starts = np.concatenate([[0], np.cumsum(counts)])
        friends = rank_contacts(*self.coords(inds), starts, ranks)
        p1, p2 = np.repeat(np.arange(n), counts), friends
        pairs = np.unique(np.column_stack([np.minimum(p1, p2), np.maximum(p1, p2)]), axis=0) # A pair who chose each other is one contact
        return inds[pairs[:, 0]], inds[pairs[:, 1]]


@ss.jit(parallel=True)
def rank_contacts(x, y, z, starts, ranks):
    """ For each agent i, the agents at the ranks `ranks[starts[i]:starts[i+1]]` of distance from them (1 = the nearest), by index """
    n = len(x)
    friends = np.empty(len(ranks), dtype=np.int64)
    for i in nb.prange(n):
        a, b = starts[i], starts[i+1]
        if b == a:
            continue
        d = (x - x[i])**2 + (y - y[i])**2 + (z - z[i])**2
        d[i] = np.inf # Not themselves
        idx = np.arange(n)
        want = ranks[a:b]
        order = np.argsort(-want) # Largest rank first: the smaller ones are then among the nearest found
        end = n
        for k in order:
            r = want[k]
            select(d, idx, r - 1, end)
            friends[a + k] = idx[r - 1]
            end = r
    return friends


@ss.jit
def select(d, idx, k, end):
    """ Rearrange `d[:end]` (and `idx` with it) so that item k is the (k+1)th smallest, those before it no larger and those after no smaller (quickselect) """
    lo, hi = 0, end - 1
    while lo < hi:
        pivot = d[(lo + hi)//2]
        i, j = lo, hi
        while i <= j:
            while d[i] < pivot:
                i += 1
            while d[j] > pivot:
                j -= 1
            if i <= j:
                d[i], d[j] = d[j], d[i]
                idx[i], idx[j] = idx[j], idx[i]
                i += 1
                j -= 1
        if k <= j:
            hi = j
        elif k >= i:
            lo = i
        else:
            break
    return
