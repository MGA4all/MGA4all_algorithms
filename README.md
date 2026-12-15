<img src="./docs/mga4all_logo_algos.png" alt="MGA4all_logo"  width="100">

<!-- ALL-CONTRIBUTORS-BADGE:START - Do not remove or modify this section -->
[![All Contributors](https://img.shields.io/badge/all_contributors-5-orange.svg?style=flat-square)](#contributors-)
<!-- ALL-CONTRIBUTORS-BADGE:END -->
[![pre-commit.ci status](https://results.pre-commit.ci/badge/github/MGA4all/MGA4all_algorithms/main.svg)](https://results.pre-commit.ci/latest/github/MGA4all/MGA4all_algorithms/main)

# MGA4all - algorithms
Various Modelling to Generate Alternative (MGA) algorithms for different energy system optimisation modelling frameworks. All the implemented methods feature various novel upgrades and customisation possibilities compared to their first appearance in the literature.

## Implemented Algorithms and supported model backends

| Algorithm                                                                     | PyPSA + linopy |
|-------------------------------------------------------------------------------|----------------|
| [Combo](https://doi.org/10.1088/2753-3751/ad7d10)                             | ✅             |
| [SPORES](https://doi.org/10.1016/j.joule.2020.08.002)                         | ✅             |
| [Random Directions](https://doi.org/10.1016/j.energy.2017.03.043)             | ✅             |
| [Min-Max](https://doi.org/10.1021/es301249p) (acessible within Combo)         | ✅             |
| [Hop-Skip-JUmp](https://doi.org/10.1016/j.eneco.2010.05.002)                  | ✅             |
| [G-ORACLE](https://doi.org/10.48550/arXiv.2610.32759)                         | ✅             |
| [ORACLE-projections](https://doi.org/10.48550/arXiv.2611.21531)               | ✅             |

## Installation

We recommend using Pixi to create and manage MGA4all environments. Pixi automatically installs all required Python packages, solvers, and native dependencies, including:

- PyPSA
- Linopy
- HiGHS (highspy)
- Gurobi (gurobi)
- cddlib / pycddlib (required by the ORACLE implementation)

### Install Pixi
If you don't have Pixi on your system, follow the official Pixi [installation instructions](https://pixi.prefix.dev/latest/installation/).

### Install MGA4all
Clone the repository and install the environment: `git clone https://github.com/MGA4all/MGA4all_algorithms.git`.
Then, within the directory of the cloned repository, run:
```
pixi install
pixi run bootstrap
```

### Existing environment installation

Advanced users may install MGA4all into an existing environment (for example a PyPSA-Eur environment). This can be done via: `pip install mga4all`.
In this case, external solver and system dependencies such as: Gurobi, HiGHS, cddlib / pycddlib must be installed separately by the user.

## Runninga MGA4all

We separate the MGA algorithms (e.g., `random_directions`) and modelling backends (e.g. `pypsa`). You can choose the MGA algorithm that best fits your needs and, depending on the modelling framework you want to work with, choose the appropriate backend.

### Testing with included examples

MGA4All also includes an example PyPSA model.
A user can use this model for testing while working with MGA4All
interactively in a Python shell.

```python
import yaml

from mga4all.mga_random_directions import random_directions_algorithm
from mga4all.examples import create_pypsa_network


with open("configs/test_config_random_directions.yaml") as yf:
    test_config = yaml.safe_load(yf)

mynetwork = create_pypsa_network()
mynetwork.optimize(sovler_options={'solver_name': 'highs'})

mga_spatial_alternatives, mga_alternatives, mga_weights = random_directions_algorithm(
  test_config,
  mynetwork,
  export_to_nc='my_output_folder/' # if you want to export the full model outputs in .nc format
  )
```

### Tutorials and method benchmarking

In `docs\tutorials`, you will find several jupyter notebooks that showcase how to use different MGA algorithms on the above example PyPSA model, and how to inspect their outputs.

You will also find a method-benchmarking exercise, which enables comparing the outputs of different methods over the same number of generated alternatives.

### Contributors

Thanks goes to these wonderful people, sorted alphabetically ([emoji key](https://allcontributors.org/en/reference/emoji-key/)):


<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/ChristianDDinga"><img src="https://avatars.githubusercontent.com/u/127748593?v=4&size=100" width="100px" height="100px" alt="Christian Doh Dinga"/><br /><sub><b>Christian Doh Dinga</b></sub></a><br /><a href="#code-ChristianDDinga" title="Code">💻</a> <a href="#data-ChristianDDinga" title="Data">🔣</a> <a href="#ideas-ChristianDDinga" title="Ideas, Planning, & Feedback">🤔</a> <a href="#research-ChristianDDinga" title="Research">🔬</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/evrenmturan"><img src="https://avatars.githubusercontent.com/u/63785691?v=4&size=100" width="100px" height="100px" alt="Evren Turan"/><br /><sub><b>Evren Turan</b></sub></a><br /><a href="#bug-evrenmturan" title="Bug reports">🐛</a></td>
      <td align="center" valign="top" width="14.28%"><a href="http://www.flombardi.org"><img src="https://avatars.githubusercontent.com/u/26432077?v=4&size=100" width="100px" height="100px" alt="Francesco Lombardi"/><br /><sub><b>Francesco Lombardi</b></sub></a><br /><a href="#code-FLomb" title="Code">💻</a> <a href="#research-FLomb" title="Research">🔬</a> <a href="#ideas-FLomb" title="Ideas, Planning, & Feedback">🤔</a> <a href="#doc-FLomb" title="Documentation">📖</a> <a href="#maintenance-FLomb" title="Maintenance">🚧</a> <a href="#design-FLomb" title="Design">🎨</a> <a href="#userTesting-FLomb" title="User Testing">📓</a> <a href="#projectManagement-FLomb" title="Project Management">📆</a></td>
      <td align="center" valign="top" width="14.28%"><a href="http://www.svrijn.nl"><img src="https://avatars.githubusercontent.com/u/8833517?v=4&size=100" width="100px" height="100px" alt="Sander van Rijn"/><br /><sub><b>Sander van Rijn</b></sub></a><br /><a href="#code-sjvrijn" title="Code">💻</a> <a href="#test-sjvrijn" title="Tests">⚠️</a> <a href="#review-sjvrijn" title="Reviewed Pull Requests">👀</a> <a href="#doc-sjvrijn" title="Documentation">📖</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/suvayu"><img src="https://avatars.githubusercontent.com/u/229540?v=4&size=100" width="100px" height="100px" alt="Suvayu Ali"/><br /><sub><b>Suvayu Ali</b></sub></a><br /><a href="#code-suvayu" title="Code">💻</a> <a href="#test-suvayu" title="Tests">⚠️</a> <a href="#review-suvayu" title="Reviewed Pull Requests">👀</a> <a href="#doc-suvayu" title="Documentation">📖</a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

### Licence

Copyright MGA4all [Contributors](https://github.com/MGA4all/MGA4all_algorithms/graphs/contributors)

MGA4all is licensed under the open source [MIT License](/LICENSE).
