"""
Arrays of agents' values: states such as age or infection status, and the UIDs that index them

A state holds a value for every agent, and reads only the active ones, so code can use it like a NumPy array as agents are born and die.
A few classes here stand in for them when a run has groups of people rather than agents (`GroupAges`, `GroupAlive`).

Used with: agents and compartments; declared and coded modules
"""
import operator
import itertools
import numbers
import numpy as np
import numba as nb
import sciris as sc
import starsim as ss

# Shorter names for the data types (ss.dtypes)
ss_float   = ss.dtypes.float
ss_nbfloat = ss.dtypes.nbfloat
ss_int     = ss.dtypes.int
ss_uid     = ss.dtypes.uid
ss_nbint   = ss.dtypes.nbint
ss_bool    = ss.dtypes.bool
int_nan    = ss.dtypes.int_nan
numba_indexing = 2000 # The number of indices above which Numba (rather than NumPy) indexes arrays: it wins for both gather and compaction above ~2k; see https://github.com/starsimhub/starsim/issues/1005

bool_ops = {'==': operator.eq, '>': operator.gt, '<': operator.lt, '>=': operator.ge, '<=': operator.le, '!=': operator.ne, '&': operator.and_, '|': operator.or_, '^': operator.xor} # For Arr._boolmath(); Numba doesn't make these faster
math_ufuncs = {'+': np.add, '-': np.subtract, '*': np.multiply, '/': np.divide, '//': np.floor_divide, '**': np.power, '%': np.mod} # For Arr._math()


def nan_of(dtype):
    """ The value that stands for NaN in an array of this dtype, e.g. `int_nan` for integers (or the smallest value, for integers too small to hold it); None for objects """
    dtype = np.dtype(dtype)
    if dtype.kind == 'i':
        return max(int_nan, np.iinfo(dtype).min)
    return {'b':False, 'f':np.nan, 'U':''}.get(dtype.kind)


def np_indexer(arr, inds):
    """ Much faster than Numba for small numbers of indices (<1k); for `Arr._index()` """
    return arr[inds]

@nb.jit(fastmath=True, parallel=False, cache=True)
def nb_indexer(arr, inds):
    """ Roughly 30% faster than NumPy for large numbers of indices (>10k); for `Arr._index()`

    NB: in some versions of Numba (>0.62), the explicit loop is much faster than array indexing.
    """
    out = np.empty(inds.size, dtype=arr.dtype)
    for i in range(inds.size):
        out[i] = arr[inds[i]]
    return out

@nb.jit(cache=True) # No fastmath: it assumes no NaNs, which would break the truthiness test for NaN floats
def nb_true_raw(auids, raw, want):
    """ The active agents whose `bool(raw[uid])` equals `want`, in one branchless pass over the full array, so the values of the active agents are not gathered first (`raw[uid] != 0` matches `.astype(bool)`, including NaN being truthy) """
    n = auids.shape[0]
    out = np.empty(n, dtype=auids.dtype)
    m = 0
    for k in range(n):
        uid = auids[k]
        out[m] = uid # Written every iteration (branchless); only kept if m advances
        m += (raw[uid] != 0) == want
    return out[:m]

@nb.jit(cache=True)
def nb_count(auids, raw):
    """ The number of active agents whose value is truthy (as `np.count_nonzero()`), without gathering the values first """
    m = 0
    for k in range(auids.shape[0]):
        m += raw[auids[k]] != 0
    return m


class BaseArr(np.lib.mixins.NDArrayOperatorsMixin):
    """
    An object that acts exactly like a NumPy array, except stores the values in self.values.

    It exists so that a state works in NumPy expressions while carrying what Starsim keeps with its values.
    """
    columns = None # Column names for 2D arrays, e.g. ['wild', 'alpha']

    def __init__(self, values, *args, **kwargs):
        self.values = np.array(values, *args, **kwargs)
        return

    def __getattr__(self, attr):
        """ Make it behave like a regular array mostly -- enables things like sum(), mean(), etc. -- and allow e.g. arr.alpha for a named column """
        if attr in ['__deepcopy__', '__getstate__', '__setstate__']:
            return self.__getattribute__(attr)
        elif self.columns is not None and attr in self.columns:
            return self[attr] # The column, as a 1D array or result
        try:
            return object.__getattribute__(self, 'values').__getattribute__(attr) # Be explicit to avoid possible recursion
        except AttributeError:
            ss.internals.v3_deprecations.check_attr(type(self), attr) # One of Starsim v3's, e.g. count()
            raise

    def __setattr__(self, attr, value):
        """ Set the values of a named column, e.g. arr.alpha = 0; also needed so arr.alpha += 1 doesn't store the column as an attribute """
        if self.columns is not None and attr in self.columns:
            self[attr][:] = value
        else:
            object.__setattr__(self, attr, value)
        return

    def validate_columns(self):
        """ Check that column names are unique strings that don't clash with attributes, e.g. "low" """
        if self.columns is not None:
            self.columns = list(self.columns)
            if len(set(self.columns)) != len(self.columns):
                errormsg = f'Column names for "{self.name}" must be unique: {self.columns}'
                raise ValueError(errormsg)
            for col in self.columns:
                if not isinstance(col, str) or col in self.__dict__ or hasattr(type(self), col) or hasattr(np.ndarray, col):
                    errormsg = f'Invalid column name "{col}" for "{self.name}": column names must be strings that are not attributes'
                    raise ValueError(errormsg)
        return

    def _col_index(self, v):
        """ Convert a column name to its index, e.g. 'alpha' → 1; other values are returned unchanged """
        if not isinstance(v, str):
            return v
        if self.columns is None:
            errormsg = f'Cannot get column "{v}" since "{self.name}" does not have named columns; use e.g. columns=["a", "b"] to name them'
            raise KeyError(errormsg)
        elif v not in self.columns:
            errormsg = f'Column "{v}" not found in "{self.name}"; available columns are {self.columns}'
            raise KeyError(errormsg)
        return self.columns.index(v)

    # Define more base methods
    def __len__(self):   return self.values.__len__()
    def __bool__(self):  return self.values.__bool__()
    def __int__(self):   return self.values.__int__()
    def __float__(self): return self.values.__float__()
    def __contains__(self, key): return self.values.__contains__(key)

    def convert(self, obj):
        """ Check if an object is an array, and convert if so """
        if isinstance(obj, np.ndarray):
            return self.asnew(obj)
        elif isinstance(obj, BaseArr):
            return self.asnew(obj.values)
        return obj

    @staticmethod
    def _arr(obj):
        """ Helper function to efficiently extract values from a BaseArr, or return the original object """
        if isinstance(obj, BaseArr):
            return obj.values
        return obj

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """ To handle all numpy operations, e.g. arr1*arr2 """
        # Convert all inputs to their .values if they are BaseArr, otherwise leave unchanged
        inputs = [self._arr(x) for x in inputs]
        kwargs = {k:self._arr(v) for k,v in kwargs.items()}
        for x in itertools.chain(inputs, kwargs.values()):
            if isinstance(x, ss.TimePar):
                return NotImplemented # Operations involving a TimePar and a BaseArr won't return a BaseArr, and will be handled by a TimePar operator
        result = getattr(ufunc, method)(*inputs, **kwargs)

        # If result is a tuple (e.g., for divmod or ufuncs that return multiple values), convert all results to BaseArr
        if isinstance(result, tuple):
            return tuple(self.convert(x) for x in result)

        result = self.convert(result)
        return result

    def __iter__(self):
        """ For iterating correctly, e.g. for sum() """
        return iter(self.values)

    def __getitem__(self, index):
        """ For indexing and slicing, e.g. arr[inds] """
        return self.values[index]

    def __setitem__(self, index, value):
        """ Assign values, e.g. arr1[inds] = arr2 """
        self.values[index] = value
        return

    def __array__(self, *args, **kwargs):
        """ To ensure isinstance(arr, BaseArr) passes when creating new instances """
        return np.array(self.values, *args, **kwargs)

    def __repr__(self):
        return f"{self.__class__.__name__}({self.values})"

    def disp(self):
        """ Full display of object """
        return sc.pr(self)

    def asnew(self, values=None, cls=None, **kwargs):
        """
        Duplicate and copy (rather than link) data.

        Args:
            values (array): replacement data; if None, copies existing values
            cls (type): class to use for the new instance; defaults to the current class
            kwargs: additional attributes to set on the new instance
        """
        if cls is None: # Use the current class if none is provided
            cls = self.__class__
        new = object.__new__(cls) # Create a new Arr instance
        new.__dict__ = self.__dict__.copy() # Copy pointers
        new.__dict__.update(kwargs)
        new.values = values if values is not None else sc.cp(new.values)
        return new

    def update(self, skip_none=True, overwrite=True, force=False, **kwargs):
        """ Update the attributes, skipping None values and raising an error if extra keys are added """
        if skip_none: # Remove None inputs
            kwargs = {k:v for k,v in kwargs.items() if v is not None}
        if not overwrite: # Don't overwrite non-None values
            kwargs = {k:v for k,v in kwargs.items() if getattr(self, k, None) is None}
        if not force: # Check if we'd be creating any new keys
            kw_keys = set(kwargs.keys())
            self_keys = set(self.__dict__.keys())
            diff = kw_keys - self_keys
            if diff:
                errormsg = f'Invalid arguments to {self}: {diff}'
                raise ValueError(errormsg)
        self.__dict__.update(kwargs) # Actually perform the update
        return self

    def to_json(self):
        """ Return a dictionary representation of the Arr """
        out = dict(
            classname = self.__class__.__name__,
            values = sc.jsonify(self.values),
        )
        return out


class Arr(BaseArr):
    """
    Store a state of the agents (e.g. age, infection status, etc.) as an array.

    In practice, `Arr` objects can be used interchangeably with NumPy arrays.
    They have two main data interfaces: `Arr.raw` contains the "raw", underlying
    NumPy array of the data. `Arr.values` contains the "active" values, which
    usually corresponds to agents who are alive.

    By default, operations are performed on active agents only (specified by `Arr.auids`,
    which is a pointer to `sim.people.auids`). For example, `sim.people.age.mean()`
    will only use the ages of active agents. Thus, `sim.people.age.mean()`
    is equal to `sim.people.age.values.mean()`, not `sim.people.age.raw.mean()`.

    `Arr.raw` includes agents who have died, and also has slots that are not
    people yet: room at the end for agents born later, which hold the array's
    `nan` (NaN for an `ss.FloatArr`, not its default). So `np.sum(arr.raw)` can be
    NaN for a float array; to sum, count, or average over the people, use the
    array itself (`arr.sum()`, `arr.mean()`) or `arr.values`, and to read
    particular agents, index by UID (`arr[uids]`).

    If indexing by an int, integer array, or `ss.uids` object, `Arr.raw` is used
    (i.e. the ints are treated as UIDs). If indexing by a full slice (`[:]`) or a
    boolean array, `Arr.values` is used. `Arr` objects can't be directly indexed
    by a list, as this would be ambiguous about whether `values` or `raw` is
    intended. For example, if there are 1000 people in a simulation and
    100 of them have died, `sim.people.age[999]` and `sim.people.age[ss.uids(999)]`
    both return the age of the agent with UID 999, whereas `sim.people.age.values[899]`
    returns the age of the last active agent.

    Note on terminology: the term "states" is often used to refer to *all* `ss.Arr` objects,
    (e.g. in `module.define_states()`), whether or not they are boolean.

    Args:
        name (str): The name for the state (also used as the dictionary key, so should not have spaces etc.)
        dtype (class): The dtype to use for this instance (if None, infer from `raw` or `default`; `str` is stored as `object`)
        default (any): Specify default value for new agents. This can be:

            * A scalar with the same dtype (or castable to the same dtype) as the Arr;
            * A callable, with a single argument for the number of values to produce;
            * An `ss.Dist` instance.
        nan (any): the value to use to represent NaN (not a number); also used as the default value if not supplied (if None, inferred from the dtype, e.g. `int_nan` for integers)
        label (str): The human-readable name for the state
        raw (array): If provided, initialize the array with these raw values
        skip_init (bool): Whether to skip initialization with the People object (used for uid and slot states)
        people (`ss.People`): Optionally specify an initialized People object, used to construct temporary Arr instances
        mock (int): if provided, initialize the array with the people of a small sim (of `mock` agents, unless `raw` is provided; see `ss.internals.debugtools.mock_sim()`), for testing and debugging
        columns (int/list): if provided, create a 2D array with this many columns (e.g. one per variant), or a list of column names (e.g. `['wildtype', 'mutant']`)
        shared (bool/Arr): if True, the array takes no memory per agent until a value is set (other than by its default, which must be a scalar): until then every agent has the default, and `raw` is a read-only view of it; if an `Arr`, the same with that array's values (as `people.slot` reads `people.uid`)

    For 2D arrays (i.e. if `columns` is supplied), `arr[uids]` returns an array of shape `(len(uids), ncols)`,
    `arr[uids, v]` or `arr[:, v]` returns column `v`, and `arr.col(v)` returns column `v` as a 1D `Arr`. If the columns
    are named, `v` can also be a name, e.g. `arr.col('mutant')`, `arr['mutant']`, or `arr.mutant`. A scalar default fills every column, and a callable
    default should return an array of shape `(n, ncols)`. Arrays with more dimensions are also supported via a tuple,
    e.g. `columns=(2,3)` gives a raw array of shape `(len_tot, 2, 3)`.

    Examples:
        ```python
        # Create a standalone Arr for quick testing
        age = ss.Arr('age', default=0, mock=5) # 5 = length if not supplying a real People object
        age[:] = [20, 30, 40, 50, 60]
        age.mean()  # Returns 40.0

        # Use within a simulation
        sim = ss.Sim(n_agents=100).init()
        sim.people.age.mean()  # Mean age of active agents

        # Create a 2D array, e.g. immunity to each of 3 variants
        imm = ss.FloatArr('imm', default=0, columns=3, mock=5)
        imm[ss.uids([0, 1]), 2] = 0.8 # Set immunity to variant 2 for agents 0 and 1
        imm[ss.uids([0, 1])] # Returns an array of shape (2, 3)
        (imm.col(2) > 0.5).uids  # Returns ss.uids([0, 1])

        # Create a 2D array with named columns
        imm = ss.FloatArr('imm', default=0, columns=['wildtype', 'mutant'], mock=5)
        imm[ss.uids([0, 1]), 'mutant'] = 0.8 # Same as imm[ss.uids([0, 1]), 1] = 0.8
        (imm.col('mutant') > 0.5).uids  # Returns ss.uids([0, 1])
        ```
    """
    mod = None # The module whose state this is, if any; set by Module.define_states(), so a condition on it (e.g. hiv.cd4 < 200) can find it
    shared = None # Whether it has no memory of its own yet: see own()
    internal = False # Bookkeeping of a solver rather than a property of people, left out of people.plot() by default

    def __init__(self, name=None, dtype=None, default=None, nan=None, label=None, raw=None, skip_init=False, people=None, mock=None, columns=None, shared=False):
        # Set attributes
        self.name = name
        self.shared = None if shared is False else shared # True or an Arr until a value is set: see own()
        self.label = label or name
        self.default = default
        if dtype is None: dtype = np.asarray(raw).dtype if raw is not None else np.asarray(default).dtype if np.isscalar(default) else ss_float # Infer from the values
        if dtype is str: dtype = object # NumPy's str holds 1 character
        if nan is None: nan = nan_of(dtype) # E.g. None for objects
        self.dtype = dtype
        self.nan = nan
        self.nan_eq = (nan == nan) # Distinguish between NaN placeholder values (e.g. int), and ones where equality is impossible (e.g. float)
        self.people = people # Used solely for accessing people.auids

        # Handle 2D (or higher) arrays; item_shape is the shape of each agent's values, e.g. (3,) for columns=3
        colnames = None # Set at the end, since column names are treated as attributes
        if isinstance(columns, (list, tuple)) and all(isinstance(col, str) for col in columns): # Named columns, e.g. columns=['wildtype', 'mutant']
            colnames = columns
            columns = len(columns)
        self.item_shape = () if columns is None else tuple(np.atleast_1d(columns))
        self.ndim = 1 + len(self.item_shape)
        if self.ndim > 1:
            self._index = np_indexer # Numba indexing is 1D only; set here so there's no extra check on each access
            if isinstance(default, ss.Dist):
                errormsg = f'A distribution cannot be used as the default for 2D array "{name}"; use a callable returning an array of shape (n, ncols) instead'
                raise TypeError(errormsg)

        if self.people is None: # Defined in advance (e.g. as a module state), and linked to the people (to grow with them) when the sim is initialized
            self.len_used = 0
            self.len_tot = 0
            self.initialized = skip_init
            if raw is None:
                self.raw = np.empty((0, *self.item_shape), dtype=self.dtype)
            else:
                self.raw = raw # Can't check length since we don't have the People object yet
        else: # A temporary array indexed by UID, for a calculation: it reads the people, but does not grow with them
            self.len_used = self.people.uid.len_used
            self.len_tot = self.people.uid.len_tot
            self.initialized = True
            if raw is None:
                self.raw = np.full((self.len_tot, *self.item_shape), dtype=self.dtype, fill_value=self.nan)
            else:
                if len(raw) == self.len_tot:
                    self.raw = raw # Do not coerce dtype
                else:
                    errormsg = f'Cannot populate array of length {self.len_tot} with values of length {len(raw)}'
                    raise ValueError(errormsg)

        # With the people of a small sim, initialize the values
        if mock:
            n_agents = len(raw) if raw is not None else mock
            self.people = ss.internals.debugtools.mock_people(n_agents)
            if raw is None:
                self.init_vals()
            else:
                self.initialized = True # Its values are given, so arithmetic on it is not a lazy condition

        self.columns = colnames
        self.validate_columns() # Do this last, so column names can be checked against all attributes
        return

    def __repr__(self):
        auids = self.auids
        if auids.size and len(self.raw) <= auids.max(): # Not initialized yet: checked first, since indexing past the end of raw can fail in a compiled kernel
            arr_str = f'(not initialized; raw={self.raw})'
        else:
            arr_str = np.array2string(self.values, max_line_width=200)
        if self.name:
            string = f'<{self.__class__.__name__} "{str(self.name)}", len={len(self)}, {arr_str}>'
        else:
            string = f'<{self.__class__.__name__}, len={len(self)}, {arr_str}>'
        return string

    def __len__(self):
        return len(self.auids)

    def _convert_key(self, key):
        """
        Used for getitem and setitem to determine whether the key is indexing
        the raw array (`raw`) or the active agents (`values`), and to convert
        the key to array indices if needed.

        Note that values[key] = raw[self.auids[key]]

        In short:
            - ss.uids, integer, or integer array: raw
            - BoolArr, boolean array, or full slice: values
            - tuple (for 2D arrays, e.g. `arr[uids, v]`): the first element is converted as above, and the second can be a column name
        """
        if isinstance(key, (uids, int, ss_int, ss_uid)) or (isinstance(key, np.ndarray) and key.dtype in (ss_int, ss_uid)): # Catch immediately for speed
            return key
        elif isinstance(key, tuple):
            rows = self._convert_key(key[0])
            cols = tuple(self._col_index(k) for k in key[1:])
            if isinstance(key[0], slice) and any(np.ndim(c) for c in cols): # E.g. arr[:, [0,2]]: select the columns for every row, rather than pairing the rows and columns
                rows = rows[:, None]
            return (rows,) + cols
        elif isinstance(key, (BoolArr, IndexArr)):
            return key.uids
        elif isinstance(key, slice):
            if key.start is None and key.stop is None:
                return self.auids[key]
            elif isinstance(key.start, uids) and isinstance(key.stop, uids):
                return key
            else:
                errormsg = f'Using {key} on an array is ambiguous. Use arr.values[slice] for alive agents, or arr.raw[slice] for all agents.'
                raise ValueError(errormsg)
        elif not np.isscalar(key) and len(key) == 0: # Handle [], np.array([]), etc.
            return uids()
        elif isinstance(key, np.ndarray) and key.dtype == bool: # Not commonly used since would usually use BoolArr, which is handled separately
            return self.auids[key]
        elif isinstance(key, np.ndarray) and ss.options.reticulate: # TODO: fix ss.uids so it works from R/reticulate
            return key.astype(int)
        else:
            errormsg = f'Indexing an Arr ({self.name}) by ({key}) is ambiguous or not supported. Use ss.uids() instead, or index Arr.raw or Arr.values.'
            raise TypeError(errormsg)

    def _index(self, arr, inds):
        """ Index the array using the most efficient method for the current array size """
        if isinstance(inds, np.ndarray) and inds.size >= numba_indexing:
            return nb_indexer(arr, inds)
        else:
            return np_indexer(arr, inds)

    def __getitem__(self, key):
        if not isinstance(key, uids): # Shortcut since main pathway
            if isinstance(key, str): # Named column, e.g. arr['mutant']
                return self.col(key)
            key = self._convert_key(key)
        return self._index(self.raw, key)

    def __setitem__(self, key, value):
        if isinstance(key, slice) and key == slice(None) and np.ndim(value) == 0 and not isinstance(self, BoolArr): # One value for everyone (e.g. rel_sus[:] = 1): every agent's place, since the inactive's values are never read as theirs (a state's are its members, so not for one)
            key = slice(0, self.len_used) # Every agent made, not the room for those not yet made, which holds NaN
        elif not isinstance(key, uids):
            if isinstance(key, str): # Named column for all active agents, e.g. arr['mutant'] = 0.5
                key = (slice(None), key)
            key = self._convert_key(key)
        if self.shared is not None:
            self.own()
        self.raw[key] = value
        return

    def _boolmath(self, op, other, inplace=False):
        """ Helper function for boolean operations.

        Args:
            op: A string with the operator e.g., ">", "&" etc.
            other: The object operating on the BoolArr e.g., Arr, np.ndarray.
            inplace: If True, overwrite the current object rather than returning a new one.

        Returns:
            A BoolArr with the result of the operation.
        """
        if not self.initialized and not inplace: # Before the sim exists, this builds a lazy condition instead: see ss.internals.conditions.Cond
            return ss.internals.conditions.lazy(op, self, other)
        self_raw = self.raw # Always size N
        both_raw = True # Assume this by default
        if isinstance(other, Arr):
            other_raw = other.raw # Also always size N
        elif isinstance(other, numbers.Number):
            other_raw = other # If it's a scalar, we don't have to worry about array size
        elif isinstance(other, ss.date):
            other_raw = other.years
        elif isinstance(other, np.ndarray): # It's a NumPy array, we have to check the size
            both_raw = self_raw.size == other.size # It's raw if it's the same size, values otherwise
            other_raw = other
        else:
            self._type_error(other)

        func = bool_ops.get(op)
        if func is None:
            errormsg = f'Unrecognized operator "{op}"'
            raise ValueError(errormsg)

        if both_raw: # On every agent's value
            result_raw = func(self_raw, other_raw)
        else: # On the active agents' values, spread to their places (False elsewhere)
            result_raw = np.zeros(self_raw.shape, dtype=np.bool_)
            result_raw[self.auids] = func(self.values, other)

        if inplace:
            if self.shared is not None:
                self.own()
            self.raw[:] = result_raw
            return self
        else:
            return self.asnew(result_raw, cls=BoolArr, copy=False)

    def __gt__(self, other): return self._boolmath('>', other)
    def __lt__(self, other): return self._boolmath('<', other)
    def __ge__(self, other): return self._boolmath('>=', other)
    def __le__(self, other): return self._boolmath('<=', other)
    def __eq__(self, other): return self._boolmath('==', other)
    def __ne__(self, other): return self._boolmath('!=', other)

    def __and__(self, other): raise ss.errors.BooleanOperationError(self)
    def __or__(self, other):  raise ss.errors.BooleanOperationError(self)
    def __xor__(self, other): raise ss.errors.BooleanOperationError(self)
    def __invert__(self):     raise ss.errors.BooleanOperationError(self)

    def isin(self, values):
        """
        Return a `BoolArr` that is True wherever the array's value is in `values`, as `np.isin()` (faster for a few values)

        Args:
            values: a scalar, or an array-like (list/tuple/array) of values to test against.

        Returns:
            BoolArr: True wherever the array's value equals one of `values`.

        Example:
            ```python
            active = disease.state.isin([State.MILD, State.SEVERE]).uids
            ```
        """
        if not self.initialized: # Before the sim exists, this builds a lazy condition instead: see ss.internals.conditions.Cond
            return ss.internals.conditions.from_arr(self).isin(sc.tolist(values))
        values = np.atleast_1d(sc.toarray(values)) # Normalize scalars/lists/arrays to 1D (matches np.isin for other inputs)
        if values.dtype == object: # A set, dict, or generator is wrapped as a single object, which np.isin would silently treat as no-match; be louder
            errormsg = f'isin() expects a scalar or array-like object (list/tuple/array), not {values}'
            raise TypeError(errormsg)
        raw = self.raw # Always size N, so the result has correct full-size raw
        n = len(values)
        if n == 0:
            result = np.zeros(raw.shape, dtype=np.bool_)
        elif n <= 10: # OR-of-equality beats np.isin for small sets (measured crossover ~11)
            result = (raw == values[0])
            for v in values[1:]:
                result |= (raw == v)
        else:
            result = np.isin(raw, values)
        return self.asnew(result, cls=BoolArr, copy=False)

    def _math(self, op, other=None, inplace=False, reverse=False):
        """ Helper function for numeric operations, on the raw arrays (an array of values for the active agents only is spread to their places) """

        if not self.initialized and not inplace and op in ss.internals.conditions.ops: # Before the sim exists, this builds a lazy condition instead, as a comparison does (or, with a typed value, an expression for a rate): see ss.internals.conditions.Cond
            arr = ss.internals.conditions.from_arr(self)
            return ss.internals.conditions.Cond.arith(op, other, arr) if reverse else ss.internals.conditions.Cond.arith(op, arr, other)
        if isinstance(other, (ss.TimePar, ss.date)):
            return NotImplemented # Not implemented here, at least for now. But allow falling back to the other classes if they have an implementation

        if inplace and self.shared is not None:
            self.own()
        a = self.raw # On every agent's value, as _boolmath() does: those of the inactive (the dead, and room for births) are never read as theirs
        if isinstance(other, Arr):
            b = other.raw
        elif isinstance(other, BaseArr):
            b = other.values
        else:
            b = other
        if isinstance(b, np.ndarray) and b.shape[:1] != a.shape[:1]: # Values for the active agents only (e.g. arr.values*2): spread to every agent's place
            full = np.zeros(a.shape[:1] + b.shape[1:], dtype=b.dtype)
            full[self.auids] = b
            b = full

        if reverse:
            a, b = b, a

        ufunc = math_ufuncs.get(op)
        if ufunc is None:
            errormsg = f'Unrecognized operator "{op}"'
            raise ValueError(errormsg)

        if inplace:
            ufunc(a, b, out=self.raw) # In place, so the dtype cannot change, and an operation that would change it raises as it does for a NumPy array
            return self
        c = ufunc(a, b) # The dtype can change: it dictates the class, e.g. BoolArr*FloatArr is a FloatArr
        return self._retyped(c, copy=False)

    def _retyped(self, arr, copy=None):
        """ A new array of the class for the dtype of `arr` (e.g. a BoolArr for a comparison) """
        kind = np.dtype(arr.dtype).kind
        cls = {'b':BoolArr, 'i':IntArr, 'u':IntArr, 'f':FloatArr}.get(kind)
        if cls is None:
            errormsg = f'Unsupported arithmetic result dtype {arr.dtype}'
            raise TypeError(errormsg)
        return self.asnew(arr, cls=cls, copy=copy)

    def __add__(self, other): return self._math('+', other)
    def __radd__(self, other): return self._math('+', other, reverse=True)
    def __sub__(self, other): return self._math('-', other)
    def __rsub__(self, other): return self._math('-', other, reverse=True)
    def __mul__(self, other): return self._math('*', other)
    def __rmul__(self, other): return self._math('*', other, reverse=True)
    def __truediv__(self, other): return self._math('/', other)
    def __rtruediv__(self, other): return self._math('/', other, reverse=True)
    def __floordiv__(self, other): return self._math('//', other)
    def __rfloordiv__(self, other): return self._math('//', other, reverse=True)
    def __pow__(self, other): return self._math('**', other)
    def __rpow__(self, other): return self._math('**', other, reverse=True)
    def __mod__(self, other): return self._math('%', other)
    def __rmod__(self, other): return self._math('%', other, reverse=True)

    def __iadd__(self, other): return self._math('+', other, inplace=True)
    def __isub__(self, other): return self._math('-', other, inplace=True)
    def __imul__(self, other): return self._math('*', other, inplace=True)
    def __itruediv__(self, other): return self._math('/', other, inplace=True)
    def __ifloordiv__(self, other): return self._math('//', other, inplace=True)
    def __ipow__(self, other): return self._math('**', other, inplace=True)
    def __imod__(self, other): return self._math('%', other, inplace=True)

    @property
    def auids(self):
        """ Link to the indices of active agents -- sim.people.auids """
        try:
            return self.people.auids
        except AttributeError: # No people yet, or people still being made (before people.auids)
            if not self.initialized:
                ss.warn('Trying to access non-initialized Arr object; in most cases, Arr objects need to be initialized with a Sim object, but set skip_init=True if this is intentional.')
            return uids(np.arange(len(self.raw)))

    @property
    def values(self):
        """ Return the values of the active agents """
        auids = self.auids
        if len(self.raw) == auids.size:
            return self.raw
        try:
            return self._index(self.raw, auids) # Optimized for speed
        except IndexError as E: # E.g. a module's state before the sim is initialized
            errormsg = f'The array "{self.name}" has {len(self.raw)} values, fewer than the agents: it may not be initialized yet; use arr.raw to see its values'
            raise ValueError(errormsg) from E

    @property
    def iloc(self):
        """Return active values for NumPy-style positional indexing.

        Integer indices passed directly to an ``Arr`` are UIDs. Use ``iloc``
        when the indices refer to positions in the active values instead.
        """
        return self.values

    def set(self, uids, new_vals=None):
        """
        Set the values for the specified UIDs

        Args:
            uids (`ss.uids`): the agents to set values for
            new_vals (array): the values; if None, use the default of the array
        """
        if new_vals is None:
            if isinstance(self.default, ss.Dist):
                new_vals = self.default.rvs(uids)
            elif callable(self.default):
                new_vals = self.default(len(uids))
            elif self.default is not None:
                new_vals = self.default
            else:
                new_vals = self.nan
        if self.shared is not None:
            self.own()
        self.raw[uids] = new_vals
        return new_vals

    def set_nan(self, uids):
        """
        Shortcut function to set values to NaN

        Args:
            uids (`ss.uids`): the agents to set to NaN
        """
        if self.shared is not None:
            self.own()
        self.raw[uids] = self.nan
        return

    def shared_raw(self):
        """ The read-only values of an array that has no memory of its own yet (see `shared` in `ss.Arr`): its default, or the values of the array it reads """
        if isinstance(self.shared, Arr):
            raw = self.shared.raw.view()
            raw.flags.writeable = False
            return raw
        value = self.nan if self.default is None else self.default
        return np.broadcast_to(np.asarray(value, dtype=self.dtype), (self.len_tot, *self.item_shape))

    def own(self):
        """ Give an array that has no memory of its own yet (see `shared` in `ss.Arr`) its own values, before one is set """
        raw = np.array(self.raw) # A copy, which can be written
        if self.shared is True: # The space for agents not yet made is NaN, as for any array
            raw[self.len_used:] = self.nan
        self.shared = None
        self.raw = raw
        return

    @property
    def isnan(self):
        """ Return BoolArr for NaN values """
        out = self.values == self.nan if self.nan_eq else np.isnan(self.values)
        return self.asnew(out, cls=BoolArr)

    @property
    def notnan(self):
        """ Return BoolArr for non-NaN values """
        out = self.values != self.nan if self.nan_eq else ~np.isnan(self.values)
        return self.asnew(out, cls=BoolArr)

    def grow(self, new_uids=None, new_vals=None):
        """ Add new agents to an Arr

        This method is normally only called via `People.grow()`.

        Args:
            new_uids (array): Numpy array of UIDs for the new agents being added
            new_vals (array): If provided, assign these state values to the new UIDs
        """
        orig_len = self.len_used
        n_new = len(new_uids)
        if self.shared is not None and new_vals is None: # Every agent still has the default (or the values of the array it reads), so nothing to store
            self.len_used += n_new
            if self.len_used > self.len_tot:
                self.len_tot += max(n_new, self.len_tot//5) # The same room as below, so its length is that of the other arrays
                self.raw = self.shared_raw()
            elif self.shared is not True:
                self.raw = self.shared_raw()
            return
        self.len_used += n_new  # Increase the count of the number of agents by `n` (the requested number of new agents)

        # Physically reshape the arrays, if needed
        if orig_len + n_new > self.len_tot:
            n_grow = max(n_new, self.len_tot//5)  # Minimum 20% growth, since growing arrays is slow (but each agent's arrays take a fifth more memory at most)
            self.raw = np.concatenate([self.raw, self._room(n_grow)], axis=0)
            self.len_tot = len(self.raw)

        # Set new values; with no default, the room's NaN is already theirs
        if new_vals is None and self.default is None and self.shared is None and self.nan is not None:
            return
        self.set(new_uids, new_vals=new_vals) # Assign new default values to those agents
        return

    def _room(self, n):
        """ Room for `n` agents not yet made, which holds NaN if the array has one """
        return np.empty((n, *self.item_shape), dtype=self.dtype) if self.nan is None else np.full((n, *self.item_shape), self.nan, dtype=self.dtype)

    def link_people(self, people):
        """ Link a People object to this state, to access auids """
        self.people = people # Link the people object to this state
        people._link_state(self) # Ensure the state is linked to the People object as well
        return

    def init_vals(self):
        """ Actually populate the initial values and mark as initialized; only to be used on initialization """
        if self.initialized:
            errormsg = f'Cannot re-initialize state {self}; use set() instead'
            raise RuntimeError(errormsg)
        uid = self.people.uid
        self.grow(uids(np.arange(uid.len_used))) # Every agent made so far, alive or not, as for a module added part-way through a run (len(uid) counts only those alive)
        if self.len_tot < uid.len_tot: # And the same room for agents not yet made as the people's other arrays, so they can be combined
            room = uid.len_tot - self.len_tot
            self.len_tot = uid.len_tot
            self.raw = self.shared_raw() if self.shared is not None else np.concatenate([self.raw, self._room(room)])
        self.initialized = True
        return

    @staticmethod
    def _type_error(obj):
        errormsg = f'Can only handle NumPy arrays and Arr objects, not {type(obj)}'
        raise TypeError(errormsg)

    def convert(self, obj, copy=None):
        """
        Check if an object is an array-like, and convert it to this array's type if so.

        Args:
            obj: object to convert (BaseArr, np.ndarray, or raises TypeError)
            copy (bool): whether to copy the data; passed through to asnew()
        """
        if isinstance(obj, BaseArr):
            return obj
        elif isinstance(obj, np.ndarray):
            if obj.dtype == self.dtype:
                return self.asnew(obj, copy=copy)
            return self._retyped(obj, copy=copy) # The dtype has changed, e.g. np.float64(30) < age gives a BoolArr
        else:
            self._type_error(obj)
        return obj

    def asnew(self, arr=None, cls=None, name=None, copy=None):
        """
        Duplicate and copy (rather than link) data, optionally resetting the array

        Args:
            arr (array): the values of the new array; if None, a copy of the active values
            cls (type): the class of the new array; if None, the same class
            name (str): the name of the new array
            copy (bool): whether to copy `arr`; if None, copy if `arr` is None or is a different size than the array
        """
        if cls is None:
            cls = self.__class__
        if copy is None:
            copy = True if (arr is None) or (arr.size != self.raw.size) else False
        if arr is None:
            arr = self.values
        if copy:
            raw = np.zeros(self.raw.shape, dtype=arr.dtype) # Copy values, breaking reference; zero (not left as they were in memory) for the inactive
            raw[self.auids] = arr
        elif isinstance(arr, np.ndarray):
            raw = arr
        elif isinstance(arr, Arr):
            raw = arr.raw
        else:
            self._type_error(arr)
        new = self._derived(raw, cls)
        new.name = name # In most cases, the asnew Arr has different values to the original Arr so the original name no longer makes sense
        return new

    def _derived(self, raw, cls):
        """
        A new array of class `cls` holding `raw`, read for the same people; for `asnew()` and `astype()`

        If the class or the dtype changes, so do the value that stands for NaN and the default (e.g. a comparison of
        `age` is a BoolArr whose NaN is False, not NaN), since these belong to the type, not to the array it came from.
        """
        new = object.__new__(cls) # No __init__(): the people, name, etc. are those of this array
        new.__dict__ = self.__dict__.copy() # Copy pointers
        new.shared = None # It has values of its own
        new.raw = raw
        new.dtype = raw.dtype
        if cls is not type(self) or raw.dtype != self.dtype:
            new.nan = nan_of(raw.dtype)
            new.nan_eq = (new.nan == new.nan)
            if cls is not type(self):
                new.default = None
        return new

    def astype(self, cls, copy=False):
        """
        Convert the Arr type, e.g. `arr.astype(ss.IntArr)`; other types (e.g. `int`) return a NumPy array

        Args:
            cls (type): the class to convert to, e.g. `ss.IntArr`, or a NumPy type such as `int`
            copy (bool): whether to copy the values, for an `ss.Arr` class
        """
        if not (isinstance(cls, type) and issubclass(cls, Arr)):
            return self.values.astype(cls)
        if issubclass(cls, CatArr) and not isinstance(self, CatArr):
            errormsg = f'Cannot convert "{self.name}" to a categorical array, which needs its categories; use ss.CatArr(name, categories=..., raw=arr.raw) instead'
            raise TypeError(errormsg)
        dtype = next((dtype for base, dtype in [(BoolArr, ss_bool), (IndexArr, np.int32), (IntArr, ss_int), (FloatArr, ss_float)] if issubclass(cls, base)), self.dtype) # The dtype each kind of array is made with
        return self._derived(self.raw.astype(dtype, copy=copy), cls)

    def _where(self, value):
        """ The UIDs of the active agents whose values are truthy (`value=True`, as `.uids`) or falsy """
        if self.ndim > 1: self._uids_error()
        auids = self.auids
        if auids.size >= numba_indexing: # Branchless Numba compaction wins above ~2k elements
            return uids(nb_true_raw(auids.view(np.ndarray), self.raw, value))
        vals = self.values.astype(bool)
        return auids[vals if value else ~vals]

    def _uids_error(self):
        errormsg = f'Cannot convert 2D array "{self.name}" to UIDs; use e.g. arr.col(v).uids instead'
        raise ValueError(errormsg)

    def col(self, v):
        """
        Return column `v` of a 2D array as a 1D `Arr`, e.g. `(imm.col(2) > 0.5).uids` or `imm.col('mutant')`

        For arrays with more dimensions, returns an `Arr` with one fewer dimension.
        The new `Arr` is a view, so setting its values also changes the original array.
        It is not linked to `People`, so should not be stored (since it will not grow).

        Args:
            v (int/str): the column, by position or by name
        """
        new = self.asnew(self.raw[:, self._col_index(v)], name=f'{self.name}[{v}]', copy=False)
        new.columns = None
        new.item_shape = self.item_shape[1:]
        new.ndim = self.ndim - 1
        if new.ndim == 1:
            del new._index # Revert to the class method
        return new

    def to_json(self):
        """ Export to JSON """
        out = dict(
            classname = self.__class__.__name__,
            name = self.name,
            label = self.label,
            default = self.default,
            nan = self.nan,
            dtype = self.dtype,
            values = sc.jsonify(self.values),
        )
        return out


class FloatArr(Arr):
    """
    Subclass of `ss.Arr` with defaults for floats.

    It exists so that a state can be defined by name alone, e.g. `ss.FloatArr('cd4')`.
    """
    def __init__(self, name=None, dtype=None, **kwargs):
        dtype = ss_float if dtype is None else np.dtype(dtype)
        if not np.issubdtype(dtype, np.floating):
            errormsg = f'ss.FloatArr holds floats, so its dtype is a float type (e.g. np.float64), not {dtype}'
            raise TypeError(errormsg)
        super().__init__(name=name, dtype=dtype, nan=np.nan, **kwargs) # NaN is not allowed to be overwritten; the dtype is 32-bit unless a wider float is needed (e.g. people.age)
        return


class TimeArr(FloatArr):
    """
    Times, as step numbers of the module's timeline: when something happened or is due for each agent, e.g. a declared disease's `ti_X` (when each entered state X) and `ti_exit_X`, as agents, and `people.ti_dead`

    Stored as float32 step numbers, NaN for "never" (not set), so `ti_I > 0` and `(sim.ti - ti_I)*sim.t.dt` give the right
    answer. `due()` gives whose time has come, with a time between steps rounded up or down at random in proportion (by
    each agent's phase, as the agent engine rounds a dwell time: see `ss.People.phase()`), so it keeps its mean;
    `isclose(sim.ti)` gives whose time is taken at this step, and `.years` converts them to years. `==` and `!=` raise,
    since a time between steps never equals a step: `eq()` is exact equality. For plain arithmetic on the times, compare
    them: e.g. `ti_x < sim.ti + 0.5` is due at the nearest step, and `ti_x <= sim.ti` at the first step at or after it.

    A declared state's time of entering (`ti_X`) reads as the index of the step the move happened in, so
    `ti_X.isclose(sim.ti)` is "entered this step"; `.raw` gives the engine's own time of the move (see `shift`). So
    the difference of two is not always a duration (an infection by contact is at the end of its step, a scheduled
    move at the start, so `ti_I - ti_E` of an SEIR reads a step longer than the latent period): for the time spent in
    a state, use its `stays` (e.g. `np.mean(seir.E.stays)`).

    Example:
        ```python
        sim = ss.Sim(ss.SIR(), unit='day', stop=100, solver='abm').run()
        sir = sim.diseases.sir
        infected_today = sir.ti_I.isclose(sim.ti).uids
        years = sir.ti_I.years # The year of infection of each agent (NaN if never infected)

        # In a disease written as code
        self.define_states(ss.BoolArr('exposed'), ss.TimeArr('ti_infectious'))
        self.ti_infectious[uids] = self.ti + dur # In steps
        mask = self.exposed & self.ti_infectious.due() # Those whose time has come
        ```
    """
    def __init__(self, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.t = None # The timeline the steps are of (the module's), for due() and .years; set when its states are linked to the people
        self.shift = None # Steps added when read, from the engine's time of a move to the index of the step it happened in: by agent (an Arr) for a declared state's time of entering (a scheduled exit is taken at the start of a step, whose index is its engine time)
        return

    def shifted(self, raw):
        """ Add the shift (if any) to every agent's value, e.g. to `raw` """
        return raw if self.shift is None else raw + self.shift.raw

    def due(self):
        """ Whose time has come by the current step, as a boolean array (e.g. `mask = self.exposed & self.ti_infectious.due()`): a time between steps is rounded up or down at random in proportion, by each agent's phase (see `ss.People.phase()`) """
        return self.asnew(self.shifted(self.raw) + self.people.phase() < self.t.ti + 1, cls=BoolArr)

    def isclose(self, other):
        """
        Whose time is taken at step `other` (e.g. `self.ti_infectious.isclose(self.ti)`, those who became infectious this step, as `due()` counts them), as a boolean array

        Args:
            other (int): the timestep
        """
        vals = self.shifted(self.raw) + self.people.phase()
        return self.asnew((vals >= other) & (vals < other + 1), cls=BoolArr)

    def eq(self, other):
        """
        Whose time is exactly `other`, as a boolean array (`==` and `!=` are refused: see `__eq__()`)

        Args:
            other (float/array): the timestep or timesteps to compare with
        """
        return self._boolmath('==', other)

    def __eq__(self, other):
        errormsg = f'Exact matches to continuous time are fraught; use {self.name}.due() or {self.name}.isclose() instead, or {self.name}.eq() if you want exact equality.'
        raise TypeError(errormsg)

    def __ne__(self, other):
        return self.__eq__(other)

    def isin(self, values):
        return self.__eq__(values) # Exact matches, so refused as == is

    @property
    def years(self):
        """ The values as years (e.g. 2020.5), with NaN where not set """
        return self.t.yearvec[0] + self.values.astype(float)*self.t.dt_year

    def __getitem__(self, key):
        vals = super().__getitem__(key)
        return vals if self.shift is None else vals + self.shift[key]

    def __setitem__(self, key, value): # A step number as read (e.g. sim.ti)
        super().__setitem__(key, value)
        if self.shift is not None:
            self.shift[key] = 0
        return

    @property
    def values(self):
        vals = super().values
        return vals if self.shift is None else vals + self.shift.values

    def _boolmath(self, op, other, inplace=False):
        if self.shift is None or not self.initialized:
            return super()._boolmath(op, other, inplace=inplace)
        if inplace:
            errormsg = f'"{self.name}" holds step numbers, which cannot be changed in place by a comparison'
            raise TypeError(errormsg)
        return self.asnew(self.shifted(self.raw), cls=FloatArr)._boolmath(op, other)

    def _math(self, op, other, reverse=False, inplace=False):
        if self.shift is None or not self.initialized:
            return super()._math(op, other, reverse=reverse, inplace=inplace)
        result = self.asnew(self.shifted(self.raw), cls=FloatArr)._math(op, other, reverse=reverse)
        if inplace:
            self.raw[:] = result.raw - self.shift.raw
            return self
        return result


class Unkept(BaseArr):
    """
    A declared disease's time of entering a state (`ti_X`) that is not kept, since the engine does not need it (see `ss.solvers.abm(keep_times=True)`)

    Setting it does nothing, and reading it raises an `AttributeError` that says how to keep it.
    It takes no memory, and is not one of the module's states.
    """
    def __init__(self, name, mod):
        self.name = name
        self.mod = mod
        return

    def unkept(self):
        """ The error for reading it """
        errormsg = (f'{self.mod.name}.{self.name} is not kept, since the solver does not need it (to save memory).\n'
                    f'     Declare the state with ss.State(keep_time=True) to keep it, or make the sim with ss.Sim(..., solver=ss.solvers.abm(keep_times=True)) to keep the time of entering every state.')
        return AttributeError(errormsg)

    @property
    def values(self):
        raise self.unkept()

    raw = values

    def __getattr__(self, attr): # Also reached when values or raw raises, since that is an AttributeError
        if attr.startswith('_'): # E.g. __deepcopy__ or __array__, which are looked for
            raise AttributeError(attr)
        raise self.unkept()

    def __setitem__(self, key, value):
        return # Not kept

    def __repr__(self):
        return f'<{self.name}: not kept>'


class GroupAges(FloatArr):
    """
    `people.age` in a compartmental run: one row per group, at the middle of its age group

    Comparing it with an age inside a group (`sim.people.age > 50` with groups [0, 15, 65])
    raises, since the answer would be the same for everyone in the group; an edge works.
    """
    edges = None # The edges of the age groups; set by the sim

    def _boolmath(self, op, other, inplace=False):
        if op not in ['>', '<', '>=', '<='] or not isinstance(other, numbers.Number):
            return super()._boolmath(op, other, inplace)
        inside = other > self.edges[0] and other not in self.edges # Not an edge, and above the lowest one
        if inside:
            edges = sorted(set(self.edges.tolist() + [other]))
            edges = [int(e) if e == int(e) else e for e in edges]
            raise ss.CapabilityError(f'a function compares people.age with {other:n}, but the model\'s age groups are {[int(e) if e == int(e) else e for e in self.edges]} and {other:n} falls inside a group (each group has the age of its middle).\n'
                                     f'     Fix: add {other:n} as a bin edge, stratify(age={edges}), or run with solver="abm".')
        return super()._boolmath(op, other, inplace)


class IntArr(Arr):
    """
    Subclass of `ss.Arr` with defaults for ints.

    It exists so that a state can be defined by name alone, e.g. `ss.IntArr('n_doses')`.

    Note: Because integer arrays do not handle NaN values natively, users are
    recommended to use `ss.FloatArr()` in most cases instead.
    """
    def __init__(self, name=None, **kwargs):
        super().__init__(name=name, dtype=ss_int, nan=int_nan, **kwargs)
        return


class CatArr(IntArr):
    """
    A categorical state: one of a list of categories for each agent (e.g. a district, or a wealth quintile), read, compared and set by category

    A category can be used wherever a value can, e.g. `arr == 'urban'`, `arr.isin(['urban', 'periurban'])`, and
    `arr[uids] = 'urban'`. Each category is stored as its index in `categories` (its code), so it is as fast as an
    `ss.IntArr`, and an integer given is a code, as `arr[uids]` returns (so `arr[children] = arr[mothers]` works).
    Integer categories (e.g. wealth quintiles 1 to 5, or the members of an `IntEnum`) are stored as they are, so
    `arr == 3` is category 3. The categories can be an enum, e.g. `ss.CatArr('state', categories=State)`.

    Args:
        name (str): the name of the state
        categories (list/Enum): the categories, e.g. `['urban', 'rural']`, `[1, 2, 3, 4, 5]` (integers, or none of them), or an enum
        default (any): the value for new agents: a category, or a callable or `ss.Dist` returning categories or codes (e.g. `ss.choice(a=categories, p=[0.3, 0.7])`)
        kwargs (dict): passed to `ss.Arr`

    Examples:
        ```python
        loc = ss.CatArr('loc', categories=['urban', 'rural'], default='rural', mock=4)
        loc[ss.uids([0, 1])] = 'urban'
        (loc == 'urban').uids  # ss.uids([0, 1])
        loc.labels()           # array(['urban', 'urban', 'rural', 'rural'], dtype=object)
        ```
    """
    def __init__(self, name=None, categories=None, default=None, **kwargs):
        if categories is None or not len(categories):
            raise ValueError(f'A categorical state needs its categories, e.g. ss.CatArr("{name}", categories=["urban", "rural"])')
        self.categories = list(categories)
        ints = [isinstance(c, (int, np.integer)) and not isinstance(c, bool) for c in self.categories]
        self.integer = all(ints) # Stored as they are, rather than as codes
        if any(ints) and not self.integer:
            raise ValueError(f'The categories of "{name}" ({self.categories}) mix integers with others, so an integer could be a category or a code: use one or the other')
        self.codes = {c:(c if self.integer else i) for i,c in enumerate(self.categories)}
        if len(self.codes) < len(self.categories):
            raise ValueError(f'The categories of "{name}" are not unique: {self.categories}')
        if default is not None and not callable(default):
            default = self.code(default)
        super().__init__(name=name, default=default, **kwargs)
        return

    def code(self, value):
        """ The code of a category, or the codes of an array of them; integers (codes, or integer categories) are returned unchanged """
        if isinstance(value, (int, np.integer, Arr)) or value is None:
            return value
        if isinstance(value, (list, tuple, np.ndarray)):
            arr = np.asarray(value)
            if np.issubdtype(arr.dtype, np.integer):
                return arr
            return np.array([self.code(v) for v in arr.tolist()], dtype=ss_int)
        try:
            return self.codes[value]
        except (KeyError, TypeError):
            raise ValueError(f'"{value}" is not a category of "{self.name}", which are {self.categories}') from None

    def index(self, uids=None):
        """ The position of each agent's category in `categories` (by default, for the active agents), or -1 if not set (as pandas' `Categorical.codes`), e.g. to count by category or look up a value for each """
        codes = np.asarray(self.values if uids is None else self[uids])
        n = len(self.categories)
        if not self.integer: # The codes are the positions
            return np.where((codes >= 0) & (codes < n), codes, -1)
        vals = np.array(self.categories, dtype=ss_int)
        order = np.argsort(vals)
        pos = np.minimum(np.searchsorted(vals[order], codes), n - 1)
        return np.where(vals[order][pos] == codes, order[pos], -1)

    def labels(self, uids=None):
        """ The categories of the agents given (by default, the active agents), with None for those not set """
        return np.array(self.categories + [None], dtype=object)[self.index(uids)]

    def __eq__(self, other): return super().__eq__(self.code(other))
    def __ne__(self, other): return super().__ne__(self.code(other))

    def isin(self, values):
        return super().isin(self.code(sc.tolist(values)))

    def __setitem__(self, key, value):
        return super().__setitem__(key, self.code(value))

    def set(self, uids, new_vals=None):
        if new_vals is None and (callable(self.default) or isinstance(self.default, ss.Dist)): # A default may return categories
            new_vals = self.code(self.default.rvs(uids) if isinstance(self.default, ss.Dist) else self.default(len(uids)))
        return super().set(uids, new_vals=self.code(new_vals))


class BoolArr(Arr):
    """
    Subclass of `ss.Arr` with defaults for booleans.

    It exists so that a flag can be defined by name alone, and adds what is useful for booleans, such as `.uids`.

    Examples:
        ```python
        # Create a standalone BoolArr
        infected = ss.BoolArr('infected', mock=5)
        infected[ss.uids([0, 2, 4])] = True
        infected.sum()    # Returns 3
        infected.uids     # Returns ss.uids([0, 2, 4])
        ```
    """
    def __init__(self, name=None, **kwargs): # No good NaN equivalent for bool arrays
        super().__init__(name=name, dtype=ss_bool, nan=False, **kwargs)
        return

    def sum(self, axis=None, **kwargs):
        """
        The number of active agents it is True for (`.n` is the number of people, under every solver)

        Args:
            axis (int): for a 2D array, the axis to count along (e.g. `axis=0` for each column); if None, all values
            kwargs (dict): passed to `np.sum()`
        """
        auids = self.auids
        if kwargs:
            return np.sum(self.values, axis=axis, **kwargs)
        if axis is None and self.raw.ndim == 1 and auids.size >= numba_indexing and len(self.raw) != auids.size: # Without gathering the active agents' values first
            return int(nb_count(auids.view(np.ndarray), self.raw))
        return np.count_nonzero(self.values, axis=axis)

    @property
    def n(self):
        """ The number of people it is True for now, each counted by their weight and the sim's scale, as `(sir.I | sir.R).n` counts them under every solver (`sum()` is the number of agents) """
        sim = getattr(self.people, 'sim', None)
        if sim is None or not getattr(sim, 'initialized', False):
            return float(self.sum())
        return ss.internals.conditions.count_now(sim, self)

    @property
    def frac(self):
        """ The fraction of the people alive it is True for now (`n` over `people.n`), as `(sir.I | sir.R).frac` gives it under every solver """
        with np.errstate(invalid='ignore', divide='ignore'): # A fraction of nobody is NaN, with no warning
            return self.n/self.people.n

    def __eq__(self, other):
        if isinstance(other, uids):
            out = ~self.raw
            out[other] = self.raw[other]
            return self.asnew(out, cls=BoolArr, copy=False)
        return self._boolmath('==', other)

    def __ne__(self, other):
        if isinstance(other, uids):
            return self.__xor__(other)
        return self._boolmath('!=', other)

    def __and__(self, other):
        """ Bitwise AND

        Supports BoolArr and uids as inputs. If input is uids, it is treated as a BoolArr where
        the provided indices are True and all other elements are False.
        """
        if isinstance(other, uids):
            out = np.zeros_like(self.raw, dtype=bool)
            out[other] = self.raw[other]
            return self.asnew(out, cls=BoolArr, copy=False)
        if isinstance(other, ss.internals.conditions.Cond): # A condition, e.g. sir.I & (ss.person.age < 15), as a compartmental run's state takes it
            return ss.internals.conditions.as_cond(self) & other
        return self._boolmath('&', other)

    def __or__(self, other):
        """ Bitwise OR"""
        if isinstance(other, uids):
            out = self.raw.copy()
            out[other] = True
            return self.asnew(out, cls=BoolArr, copy=False)
        if isinstance(other, ss.internals.conditions.Cond): # As for &
            return ss.internals.conditions.as_cond(self) | other
        return self._boolmath('|', other)

    def __xor__(self, other):
        """ Bitwise XOR: returns BoolArr when operating on arrays, or uids when operating on uids (set symmetric difference) """
        if isinstance(other, uids):
            out = self.raw.copy()
            out[other] = ~out[other]
            return self.asnew(out, cls=BoolArr, copy=False)
        return self._boolmath('^', other)

    def __invert__(self):
        """ Bitwise NOT """
        if not self.initialized:
            return ss.internals.conditions.lazy('~', self)
        return self.asnew(~self.raw, cls=BoolArr, copy=False)

    # For BoolArr instances implement true in-place operators that reuse the memory from the underlying array
    # This allows in-place operations to be used directly on `BoolState` instances without breaking references

    def __iand__(self, other):
        """ In-place AND """
        if isinstance(other, uids):
            if self.shared is not None:
                self.own()
            tmp = self.raw[other]
            self.raw[:] = False
            self.raw[other] = tmp
            return self
        else:
            return self._boolmath('&', other, inplace=True)

    def __ior__(self, other):
        """ In-place OR """
        if isinstance(other, uids):
            if self.shared is not None:
                self.own()
            self.raw[other] = True
            return self
        else:
            return self._boolmath('|', other, inplace=True)

    def __ixor__(self, other):
        """ In-place XOR """
        if isinstance(other, uids):
            if self.shared is not None:
                self.own()
            self.raw[other] = ~self.raw[other]
            return self
        else:
            return self._boolmath('^', other, inplace=True)

    # BoolArr cannot store NaNs so report all entries as being not-NaN
    @property
    def isnan(self):
        """ Always False for BoolArr (booleans cannot be NaN). """
        return self.asnew(np.full_like(self.values, fill_value=False), cls=BoolArr)

    @property
    def notnan(self):
        """ Always True for BoolArr (booleans cannot be NaN). """
        return self.asnew(np.full_like(self.values, fill_value=True), cls=BoolArr)

    @property
    def uids(self):
        """ The UIDs of the active agents for whom it is True """
        return self._where(True)

    def split(self):
        """ The UIDs of the active agents for whom it is True, and of those for whom it is False """
        return self._where(True), self._where(False)


class BoolState(BoolArr):
    """ A boolean array being used as a state.

    Although functionally identical to `BoolArr`, a `BoolState` is handled differently in
    terms of automation: specifically, results are automatically generated from a
    `BoolState` (but not a `BoolArr`).

    BoolStates are typically used to keep track of externally-facing variables (e.g.
    `disease.susceptible`), while BoolArrs can be used to keep track of internal
    ones (e.g. `disease.has_immunity`). A BoolState named "susceptible" will automatically
    generate a result named "susceptible" (the number susceptible), for example.

    Note on terminology: the term "states" is often used to refer to *all* `ss.Arr` objects,
    (e.g. in `module.define_states()`), whether or not they are BoolStates.
    """
    watch = None # What keeps count of the agents in the state (for a state of a declared disease run as agents, its engine), which is told of every change: see `Watch`

    @property
    def n(self):
        """ The number of people in the state: its agents, each counted by the people it stands for (its weight and the sim's scale), as `I.n` in a rate counts them, and as a compartmental run's state gives it; `count()` is the number of agents """
        if self.watch is not None: # A declared disease's engine counts people, with each agent's weight and the population's scale
            engine = self.watch.engine
            return float(engine.n_of(self.uids))*engine.scale
        return super().n

    @n.setter
    def n(self, value):
        ss.solvers.engine.no_set_count(getattr(self.mod, 'name', 'module'), self.name)

    @property
    def time_in(self):
        """
        For a state of a declared disease run as agents: the time each person in it (or leaving it) has spent there, by
        UID, as `P.time_in` is in `p=`; e.g. `hpv.P.time_in[uids]` in a function. A duration in the sim's unit, so
        `preg.P.time_in < ss.weeks(13)` compares like with like; NaN for anyone not in the state
        """
        engine = self._engine('time in state (.time_in)')
        clock = ss.internals.expressions.Clock([(engine.mod, self.name)])
        times = engine.clock_values(clock, uids(np.arange(len(self.raw)))) # The engine's own clock, as p= reads it
        return ss.internals.time.get_dur_class(engine.sim.unit)(times)

    @property
    def stays(self):
        """
        For a state of a declared disease run as agents: how long each person who has been through it stayed there (their
        last stay; dead or alive), e.g. `np.mean(measles.E.stays)`, the mean latent period. A duration in the sim's unit, from
        the engine's own times; the way to get a time spent in a state, since `ti_I - ti_E` can be a step long (see `ss.TimeArr`).

        Left out are those still in the state (see `.time_in`), so a run that ends while many are in it understates the
        mean, and those who died in it or left it other than by the disease's transitions; those placed in it at the start
        count from the start of the run. It needs the time of entering the state to be kept (e.g. any state with a
        dwell time; otherwise, see `ss.solvers.abm(keep_times=True)`).
        """
        engine = self._engine('stays (.stays)')
        arr = engine.mod[f'ti_{self.name}']
        if isinstance(arr, Unkept): # Not an AttributeError, as above
            raise ValueError(f'{self.name}.stays needs the time of entering {self.name}: {arr.unkept()}')
        entered = arr.raw.astype(float)
        left = engine.mod[f'ti_left_{self.name}'].raw.astype(float) if f'ti_left_{self.name}' in engine.mod.__dict__ else np.full(len(entered), np.nan) # When each last left it (see Agents.enter()); not kept for a state that leads to no other
        left[left < entered] = np.nan # Left an earlier stay: still in it, or died in it
        done = ~self.raw & np.isfinite(entered) & np.isfinite(left)
        return ss.internals.time.get_dur_class(engine.sim.unit)((left[done] - entered[done])*engine.dt)

    def _engine(self, what):
        """ The engine of the declared disease run as agents whose state this is, for `time_in` and `stays` """
        if self.watch is None:
            raise TypeError(f'"{self.name}" is not a state of a declared disease run as agents, so has no {what}') # Not an AttributeError, which __getattr__ would hide
        return self.watch.engine

    def __init__(self, name=None, **kwargs):
        if kwargs.get('columns') is not None: # Automatic results are 1D, so don't allow 2D states
            errormsg = f'BoolState "{name}" cannot be 2D since it automatically generates results; use ss.BoolArr instead'
            raise ValueError(errormsg)
        super().__init__(name=name, **kwargs)
        return

    def asnew(self, arr=None, cls=None, name=None, copy=None):
        """
        As `Arr.asnew()`; a copy whose values are not the state's own is not counted (see `watch`)

        Args:
            arr (array): the values of the new array; if None, a copy of the active values
            cls (type): the class of the new array; if None, the same class
            name (str): the name of the new array
            copy (bool): whether to copy `arr`; see `Arr.asnew()`
        """
        new = super().asnew(arr=arr, cls=cls, name=name, copy=copy)
        if new.raw is not self.raw and new.__dict__.get('watch') is not None:
            new.__dict__['watch'] = None
        return new

    def _counter(self):
        """ The engine keeping count of who is in the state, if it is counting now """
        watch = self.watch
        if watch is None or watch.engine.live is None:
            return None
        return watch.engine

    def __setitem__(self, key, value):
        engine = self._counter()
        if engine is None: # The usual case
            return super().__setitem__(key, value)
        if not isinstance(key, uids):
            key = self._convert_key(key)
        inds, old = self._before_write(engine, key)
        if self.shared is not None:
            self.own()
        self.raw[key] = value
        if np.ndim(value) == 0 and value: # One value (the usual case): those it changes are those not at it before
            engine.wrote(self.name, inds[~old], uids())
        elif np.ndim(value) == 0:
            engine.wrote(self.name, uids(), inds[old])
        else:
            new = self.raw[inds]
            engine.wrote(self.name, inds[~old & new], inds[old & ~new])
        return

    def _before_write(self, engine, key):
        """ The agents about to be written, and their values before, with any changes of group (e.g. by age) counted first """
        inds = np.atleast_1d(np.asarray(key))
        if engine.sim.groups.n_groups > 1:
            engine.sim.groups.group_raw()
        return inds, self.raw[inds]

    def set(self, uids, new_vals=None):
        """
        Set the values for the specified UIDs, telling whatever keeps count of the state (see `__setitem__()`)

        Args:
            uids (`ss.uids`): the agents to set values for
            new_vals (array): the values; if None, use the default of the array
        """
        engine = self._counter()
        if engine is None:
            return super().set(uids, new_vals=new_vals)
        inds, old = self._before_write(engine, uids)
        out = super().set(uids, new_vals=new_vals)
        new = self.raw[inds]
        engine.wrote(self.name, inds[~old & new], inds[old & ~new])
        return out

    def grow(self, new_uids=None, new_vals=None):
        """
        Add new agents (see `Arr.grow()`); they were not counted before, so whatever keeps count of the state counts those who start in it

        Args:
            new_uids (`ss.uids`): the UIDs of the new agents
            new_vals (array): their values; if None, use the default of the array
        """
        engine = self._counter()
        if engine is None:
            return super().grow(new_uids, new_vals=new_vals)
        watch = self.watch
        self.watch = None # The values the new agents' rows had (if they existed already) are not a change
        try:
            super().grow(new_uids, new_vals=new_vals)
        finally:
            self.watch = watch
        if new_vals is not None or self.default: # Otherwise they start out of the state (the usual case)
            inds = np.atleast_1d(np.asarray(new_uids))
            engine.wrote(self.name, inds[self.raw[inds]], uids())
        return

    # True in-place operators, which reuse the memory of the array, so a module's arrays keep their references;
    # after a change to the whole array, whatever keeps count of the state counts it again

    def _changed_all(self):
        if self.watch is not None:
            self.watch.engine.regroup()
        return self

    def __iand__(self, other):
        out = super().__iand__(other)
        self._changed_all()
        return out

    def __ior__(self, other):
        out = super().__ior__(other)
        self._changed_all()
        return out

    def __ixor__(self, other):
        out = super().__ixor__(other)
        self._changed_all()
        return out


class GroupAlive(BoolState):
    """
    `people.alive` in a run without agents: one row per group of people, not one per person

    Counting it (`.sum()`) counts agents, which a run without agents does not have, so these raise, as do
    `.uids`, saying what to use instead: the number of people alive under every solver is `people.n` (or `people.alive.n`).
    """
    @property
    def n(self):
        """ The number of people alive: the people in the compartments (the same in every declared disease), or with none, the population """
        sim = self.people.sim
        engine = sim.declared[0].engine if self.people.grouped else None
        return float(engine.n_people()) if engine is not None else float(sim.pars.total_pop)

    def no_agents(self, what):
        raise ss.CapabilityError(f'people.alive.{what} was asked for, but this run has no agents: it has one row for each group of people.\n'
                                 f'     Use the number of people alive (people.n) or the number in a disease\'s states (e.g. sir.I.n), or run with solver="abm", e.g. ss.Sim(..., solver="abm") or sim.new(solver="abm").run(); a module written as code that reads agents can say so with compartmental = False.')

    def sum(self, *args, **kwargs): self.no_agents('sum()')
    def mean(self, *args, **kwargs): self.no_agents('mean()')

    @property
    def uids(self):
        self.no_agents('uids')


class Watch:
    """
    The link from a state to the engine that keeps count of who is in it (`BoolState.watch`), which is told of
    every change to it (see `ss.solvers.Agents.wrote()`). It is never searched for distributions (see `ss.internals.dists.no_dists()`),
    so the link does not change where they are found, which gives each its random numbers.
    """
    __slots__ = ['engine']

    def __init__(self, engine):
        self.engine = engine
        return


class IndexArr(Arr):
    """
    A special class of Arr used for UIDs and RNG IDs; not to be used as a general integer array (for that, use IntArr)

    The values are stored as 32-bit integers, to save memory (so there can be up to 2^31 agents), and read as
    UIDs (`ss.uids`, which keep 32-bit integers as they are).
    """
    def __init__(self, name=None, label=None, shared=False):
        super().__init__(name=name, dtype=np.int32, default=None, nan=-1, label=label, skip_init=True, shared=shared)
        return

    @property
    def raw(self):
        """ The stored values; while they are those of `people.uid` (see `shared` in `ss.Arr`), the UIDs, made when read """
        if isinstance(self.shared, UIDArr):
            return self.shared.raw
        return self._raw

    @raw.setter
    def raw(self, raw):
        self._raw = None if isinstance(self.shared, UIDArr) else raw
        return

    def shared_raw(self):
        return None if isinstance(self.shared, UIDArr) else super().shared_raw() # Nothing to store: see raw

    def __getitem__(self, key):
        out = super().__getitem__(key)
        return uids(out) if isinstance(out, np.ndarray) else ss_int(out)

    @property
    def values(self):
        """ The values of the active agents, as UIDs """
        return uids(super().values)

    @property
    def uids(self):
        """ Alias to self.values, to allow Arr.uids like BoolArr """
        return self.values

    def grow(self, new_uids=None, new_vals=None):
        """ Change the size of the array """
        if new_uids is None and new_vals is not None: # Used as a shortcut to avoid needing to supply twice
            new_uids = new_vals
        if new_vals is not None and np.size(new_vals) and np.max(new_vals) >= 2**31:
            errormsg = f'"{self.name}" is stored as 32-bit integers, so it cannot hold {np.max(new_vals):n}: there can be at most 2^31 agents'
            raise ValueError(errormsg)
        super().grow(new_uids=new_uids, new_vals=new_vals)
        return


class UIDArr(IndexArr):
    """
    The UIDs of all agents (`people.uid`), which take no memory: a UID is the agent's index, so `raw` is made when read

    It is `np.arange()` up to the number of agents made, and -1 (not set) in the room for
    agents not yet made, as a stored `IndexArr` would be. Code that only needs its length
    reads `len_used` or `len_tot` instead.
    """
    @property
    def raw(self):
        raw = np.arange(self.len_tot, dtype=np.int32)
        raw[self.len_used:] = self.nan
        raw.flags.writeable = False # Nothing is stored, so nothing can be set
        return raw

    @raw.setter
    def raw(self, raw):
        return # Nothing is stored

    def isin(self, values):
        """ Which agents' UIDs are in `values` (see `ss.Arr.isin()`): as a UID is the agent's index, by setting those places, with no search """
        if not self.initialized:
            return super().isin(values)
        values = np.atleast_1d(sc.toarray(values))
        if values.dtype == object or values.dtype.kind not in 'iu':
            return super().isin(values)
        result = np.zeros(self.len_tot, dtype=np.bool_)
        values = values[(values >= 0) & (values < self.len_used)] if len(values) and (values.min() < 0 or values.max() >= self.len_used) else values
        result[values] = True
        return self.asnew(result, cls=BoolArr, copy=False)

    def grow(self, new_uids=None, new_vals=None):
        """ Add new agents, whose UIDs are the next ones """
        if new_uids is None:
            new_uids = new_vals
        n_new = len(new_uids)
        if self.len_used + n_new >= 2**31:
            errormsg = f'"{self.name}" is stored as 32-bit integers, so there can be at most 2^31 agents'
            raise ValueError(errormsg)
        self.len_used += n_new
        if self.len_used > self.len_tot:
            self.len_tot += max(n_new, self.len_tot//5) # The same room as the other arrays: see Arr.grow()
        return


class uids(np.ndarray):
    """
    Class to specify that integers should be interpreted as UIDs.

    It exists so that indexing an `ss.Arr` with these reads those agents by UID, not by position.

    For all practical purposes, behaves like a NumPy integer array. However,
    has additional methods `uids.concatenate()`, `uids.remove()`, and
    `uids.intersect()` to simplify common UID operations.

    The following operators are supported:

    - `+` / `+=`: with `uids`, concatenation (keeping duplicates); otherwise element-wise addition (`uids([1,2]) + 1` → `uids([2,3])`)
    - `-` / `-=`: set difference (`uids.remove()`; duplicates are removed)
    - `|` / `|=`: union (duplicates are removed; use `+` to keep them)
    - `&` / `&=`: intersection
    - `^` / `^=`: symmetric difference

    The set-like in-place operators return a new array (since the size changes); `+=` with a number or array changes it in place.

    Examples:
        ```python
        a = ss.uids([1, 2, 3])
        b = ss.uids([3, 4, 5])
        a + b   # Concatenate: uids([1, 2, 3, 3, 4, 5])
        a | b   # Union:       uids([1, 2, 3, 4, 5])
        a & b   # Intersect:   uids([3])
        a - b   # Difference:  uids([1, 2])
        ```
    """
    def __new__(cls, arr=None):
        if isinstance(arr, np.ndarray): # Shortcut to typical use case, where the input is an array
            return cls._ensure_int(arr)
        elif isinstance(arr, BoolArr): # Shortcut for arr.uids
            return arr.uids
        elif isinstance(arr, set):
            return cls._ensure_int(np.array(list(arr)))
        elif arr is None: # Shortcut to return empty
            return np.empty(0, dtype=ss_int).view(cls)
        elif isinstance(arr, (int, np.integer)): # Convert e.g. ss.uids(0) to ss.uids([0])
            arr = [arr]
        return cls._ensure_int(np.asarray(arr)) # Handle everything else

    def concatenate(*args):  # pylint: disable=no-self-argument  # intentionally no `self` so it works as both instance and class method
        """
        Concatenate uids into a single instance

        Can be called as either an instance method or an unbound class method.

        Args:
            *args (`ss.uids`): the UIDs to join, as arrays or as one list of arrays; None is treated as empty

        Examples:
            ```python
            x.concatenate(y)               # instance method
            x.concatenate(None)            # None is treated as empty
            ss.uids.concatenate(x, y)      # unbound; identical to instance call
            ss.uids.concatenate([x, y])    # single iterable of arrays
            ss.uids.concatenate([None, x]) # None elements are filtered out
            ss.uids.concatenate()          # returns empty ss.uids()
            ```
        """
        if len(args) == 1 and np.iterable(args[0]) and (not isinstance(args[0], (uids, np.ndarray))): # One list of arrays: my_uids.concatenate([uids1, uids2])
            arrays = list(args[0]) if not isinstance(args[0], list) else args[0] # Handle corner case of [[]]
        else: # Several arrays: my_uids.concatenate(uids1, uids2)
            arrays = list(args)
        valid = [a for a in arrays if a is not None]
        return uids._ensure_int(np.concatenate(valid)) if valid else uids()

    @classmethod
    def _ensure_int(cls, arr):
        """
        An integer-typed uids view, for the constructor and for operations that can change the dtype (e.g. `np.intersect1d(uids, [])` is float)

        Integers of the right type are a view with no copy; other values must be finite whole numbers (e.g. `2.0`), else a TypeError.
        """
        if arr.dtype == ss_int or arr.dtype == ss_uid:
            return arr.view(cls) # Fast path: already the correct type, no copy needed
        if arr.dtype.kind not in ('i', 'u'):
            # Non-integer dtype: isfinite rejects nan/inf, floor rejects fractions
            if not (np.isfinite(arr).all() and (arr == np.floor(arr)).all()):
                raise TypeError(f'UIDs must be integers, but got non-integer values: {arr}')
        return arr.astype(ss_int).view(cls) # Normalize integer width, or cast validated floats

    @staticmethod
    def _increasing(arr):
        """ Whether an array is sorted with no repeats, as UIDs from `.uids` and the set operations are, so a set operation need not sort it (a check much faster than the sort) """
        arr = np.asarray(arr)
        return arr.ndim == 1 and (arr.size < 2 or bool((arr[1:] > arr[:-1]).all()))

    def remove(self, other, **kw):
        """
        Remove provided UIDs from current array

        Args:
            other (`ss.uids`/`ss.BoolArr`): the UIDs to remove
            **kw (dict): passed to `np.setdiff1d()`
        """
        if isinstance(other, BoolArr):
            other = other.uids
        kw.setdefault('assume_unique', self._increasing(self) and self._increasing(other))
        return self._ensure_int(np.setdiff1d(self, other, **kw))

    def intersect(self, other, **kw):
        """
        Keep only UIDs that are also present in the other array

        Args:
            other (`ss.uids`/`ss.BoolArr`): the UIDs to keep, if they are also in this array
            **kw (dict): passed to `np.intersect1d()`
        """
        if isinstance(other, BoolArr):
            other = other.uids
        kw.setdefault('assume_unique', self._increasing(self) and self._increasing(other))
        return self._ensure_int(np.intersect1d(self, other, **kw))

    def union(self, other):
        """
        Return all UIDs present in either array, sorted, without repeats (as np.union1d() gives them, faster: see unique())

        Args:
            other (`ss.uids`/`ss.BoolArr`): the UIDs to add
        """
        if isinstance(other, BoolArr):
            other = other.uids
        return self._ensure_int(np.concatenate([self, np.asarray(other)])).unique()

    def xor(self, other, **kw):
        """
        Return UIDs present in only one of the arrays

        Args:
            other (`ss.uids`/`ss.BoolArr`): the UIDs to compare with
            **kw (dict): passed to `np.setxor1d()`
        """
        if isinstance(other, BoolArr):
            other = other.uids
        return self._ensure_int(np.setxor1d(self, other, **kw))

    def to_numpy(self):
        """ Return a view as a standard NumPy array """
        return self.view(np.ndarray)

    def unique(self, return_index=False):
        """
        Return unique UIDs; equivalent to np.unique()

        Args:
            return_index (bool): whether to also return the position of the first time each UID appears
        """
        if return_index:
            arr, index = np.unique(self, return_index=True)
            return self._ensure_int(arr), index # index is a position array, not a uids
        else: # Sorted, without repeats: several times faster than np.unique(), which (from NumPy 2.3) finds integers' unique values with a hash table
            arr = np.sort(self)
            keep = np.ones(len(arr), dtype=bool)
            np.not_equal(arr[1:], arr[:-1], out=keep[1:])
            return self._ensure_int(arr[keep])

    def __array_wrap__(self, out_arr, context=None, return_scalar=False):
        if out_arr.dtype.kind not in ('i', 'u'): # E.g. uids_a == uids_b: a plain bool array, so ~(a == b) is a normal NOT
            return out_arr.view(np.ndarray)
        if return_scalar: # E.g. uids.max(): a plain int, so max + 1 is addition, not concatenation
            return out_arr.item()
        return super().__array_wrap__(out_arr, context, return_scalar)

    def _uid_op_error(self, name):
        msg = f'{name}() is not meaningful for {self.__class__.__name__}: UIDs are identifiers, not numeric values'
        raise TypeError(msg)

    def sum(self, *args, **kwargs):     self._uid_op_error('sum')
    def mean(self, *args, **kwargs):    self._uid_op_error('mean')
    def std(self, *args, **kwargs):     self._uid_op_error('std')
    def var(self, *args, **kwargs):     self._uid_op_error('var')
    def prod(self, *args, **kwargs):    self._uid_op_error('prod')
    def cumsum(self, *args, **kwargs):  self._uid_op_error('cumsum')
    def cumprod(self, *args, **kwargs): self._uid_op_error('cumprod')

    # Implement collection of operators
    def __add__(self, other):
        if isinstance(other, uids):
            return self.concatenate(other)   # concatenation: uids([1,2]) + uids([3]) → uids([1,2,3])
        return super().__add__(other)   # element-wise:  uids([1,2]) + 1        → uids([2,3])
    def __and__(self, other) : return self.intersect(other)
    def __or__(self, other)  : return self.union(other)
    def __sub__(self, other) : return self.remove(other)
    def __xor__(self, other) : return self.xor(other)
    def __invert__(self)     : raise TypeError(f"Cannot invert an instance of {self.__class__.__name__}. One possible cause is attempting `~x.uids` - use `(~x).uids` instead")

    # Set-like operations change the size, so in place they return a new object; element-wise arithmetic changes it in place
    def __iadd__(self, other):
        if isinstance(other, uids):
            return self.__add__(other)   # new object — size changes
        np.add(self, other, out=self)    # in-place — size unchanged, id preserved
        return self
    def __iand__(self, other): return self.__and__(other)
    def __ior__(self, other) : return self.__or__(other)
    def __isub__(self, other): return self.__sub__(other)
    def __ixor__(self, other): return self.__xor__(other)
