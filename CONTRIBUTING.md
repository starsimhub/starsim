# How to contribute

Welcome! We are thrilled you are interested in contributing to Starsim. There are many ways to help: asking a question, reporting a bug, suggesting a feature, improving the docs, or contributing code or models.

- We are serious about inclusion and believe the open-source software community still has a long way to go. The Starsim community follows a [code of conduct](CODE_OF_CONDUCT.md). By participating in this project, you agree to abide by its terms.
- Feel free to [open an issue](https://github.com/starsimhub/starsim/issues/new/choose) on more or less anything! This project is small enough that we don't need a formal triage system.
- Questions can also go to <info@starsim.org>, or to the [Starsim Slack](https://starsimhub.slack.com).
- We encourage contributors to read and sign the [Contributor Pledge](https://contributorpledge.com/), a public commitment to respect maintainers' time and attention.

## Contributing code

Pull requests should be made against `main`. Please:

- follow the house [style guide](https://github.com/starsimhub/styleguide) (Starsim more or less follows Google's Python style guide, but with some exceptions);
- make sure the tests pass (`run_tests` in the `tests` folder; they also run via GitHub actions);
- add an entry to the [changelog](https://docs.starsim.org/contributing/developer.html#changelog-entries);
- say how you used AI, if you did ([below](#using-ai)).

The [developer guide](https://docs.starsim.org/contributing/developer.html) has the details, including how to set up, how the code is organized, which tests to run, and the [release procedure](https://docs.starsim.org/contributing/developer.html#release-procedure).

Models and modules are welcome too: a disease, network, or intervention that others could use may belong in the [model library](https://docs.starsim.org/user_guide/library_diseases.html), and a complete model may belong in the [gallery](https://docs.starsim.org/gallery.html). Open an issue first to discuss it.

## Using AI

You are welcome to use AI tools to contribute to Starsim; we use them too. However a change was written, it is yours: before asking for a review, read it through, check that it works, and make sure you can explain what it does and why. (For the kernels, the developer guide describes [what people review and what the tests check](https://docs.starsim.org/contributing/developer.html#who-does-what).)

Please include a line in the pull request saying roughly how much was written by AI, with which tool, and how you checked it. For example:

> AI: 80% (Claude Code). I designed the API, reviewed all the code, and ran the tests.

## Reporting a problem

The most useful thing to include when asking for help or reporting a bug is a *minimal reproducible example*: the shortest complete script that shows the problem, which anyone can run as it is. Making one often finds the cause on the way.

### How to make one

1. **Start from what fails, in a fresh session.** Restart the notebook's kernel (or run the script from the command line) and check that the problem is still there: a notebook can hold values from cells changed or deleted since.
2. **Remove what doesn't matter, one thing at a time.** Take out interventions, analyzers, extra diseases, networks, and data, checking after each that the problem is still there. If it goes away, what you just removed is part of the cause.
3. **Make it small and quick.** Use fewer agents (or none, if the problem shows in an ODE), a shorter run, and plain numbers in place of values read from files.
4. **Replace private data with made-up data.** A few rows typed in, or data drawn from a run of the model with `sim.to_synthetic_data()`, show the same problem without sharing anything.
5. **Fix the random seed** (`rand_seed=` in `ss.Sim`), so that a stochastic run gives the same numbers every time.
6. **Say what you expected, and what you got.** Print the numbers, or include the plot, and give the reason you expected something else (a known result, another model, a calculation by hand).

### An example

A report that a vaccine works less well than expected might come down to this script, which runs in a second:

```python
import starsim as ss

S, I, R = ss.states('S I R')
infection = S >> I @ 1.9*I
recovery  = I >> R @ ss.days(8)
measles = ss.Disease(infection, recovery, init_prev=0.001)

vaccination = ss.vaccinate(efficacy=0.9, when=ss.days(0), coverage=0.9)
sim = ss.Sim(measles, interventions=vaccination, total_pop=100_000, stop=ss.days(100), rand_seed=1)
sim.run()

# Expected: at most 19,000 infections (the 10% not vaccinated, plus the 10% of the vaccinated whom the vaccine doesn't protect)
print('Infections:', round(sim.results.measles.infection.sum()))
```

It prints 67,471 infections. (The answer, in this case, is that the vaccine is leaky: see [Profiling and debugging](https://docs.starsim.org/user_guide/running_debugging.html).)

### When the model is spread out

When a model is built by several functions or read from files, copy the parts that matter into one script, with the values written in, and check that it still shows the problem. A model imported from another framework is already one script: its code is `sim.imported.code` (see [Import/export](https://docs.starsim.org/user_guide/library_import.html)).

### What to include

When reporting a problem, for example as an issue at [github.com/starsimhub/starsim/issues](https://github.com/starsimhub/starsim/issues), include:

- the script;
- what it printed, including any notes, and the whole error message if there is one;
- what you expected, and why;
- the versions of Starsim, Python, and the main libraries, which this prints:

```python
import starsim as ss
print(ss.internals.debugtools.metadata().versions)
```

Thank you!
