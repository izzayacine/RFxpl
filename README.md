# RFxpl
Random Forests eXplainer with SAT

## Installation

From the repository root, create a virtual environment with CPython 3.8 and install the pinned dependencies.

```sh
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python RFxp.py --help
```

The manifest pins scikit-learn to the version used to serialize the bundled Iris models. If PySAT or PyPBLib builds from source on your platform, install a C++ compiler and the Python development headers for your interpreter.

The most-general explanation example (`infxp/GiAXp.py`) also requires the optional `gurobipy` package and a Gurobi license.

## Usage

Run these commands from the repository root. The `tests/` directory contains example inputs and bundled models. Training writes generated models to `Classifiers/` by default. Use `-o` (`--output`) to choose a different output directory.

```sh
./RFxp.py -h
```

### Majority vote (RFmv)

Train a small Iris model, then compute an abductive (`abd`) and a contrastive (`con`) explanation for the same instance.

```sh
iris=tests/iris/iris.csv
sample='5.4,3.0,4.5,1.5'
model=Classifiers/iris/iris_nbestim_10_maxdepth_2.mod.pkl

./RFxp.py -t -a RFmv -d 2 -n 10 "$iris"
./RFxp.py -v -E sat -X abd -x "$sample" "$model" "$iris"
./RFxp.py -v -E sat -X con -x "$sample" "$model" "$iris"
```

To skip training, use the bundled model at `tests/iris/iris_nbestim_10_maxdepth_2.mod.pkl` in the explanation commands. The `-v` flag prints the feature values in the explanation and requires the Iris CSV as the second positional argument.

### Weighted vote (RFwv)

Reuse `iris` and `sample` from above. Set a separate output directory so the weighted-vote model has its own path.

```sh
model=Classifiers/RFwv/iris/iris_nbestim_10_maxdepth_2.mod.pkl

./RFxp.py -t -a RFwv -d 2 -n 10 -o Classifiers/RFwv "$iris"
./RFxp.py -v -E maxsat -X abd -x "$sample" "$model" "$iris"
./RFxp.py -v -E maxsat -X con -x "$sample" "$model" "$iris"
```

### Encoding and export

Use `-E` (`--etype`) to select the encoding. Use `sat` for majority vote and `maxsat` for weighted vote. Use `-e` (`--encode`) to pass an output file path when exporting a formula. The CLI currently exports a weighted-vote formula in SMT-LIB format with `-E smt`.

```sh
./RFxp.py -E smt -e iris.smt2 -x '5.4,3.0,4.5,1.5' \
  tests/iris/iris_nbestim_10_maxdepth_2.mod.pkl
```

### Additional examples

* Inflate an explanation:
Compute inflated explanation when data features are categorical or/and ordinal.

<code>$> ./infxp/Infxpl.py -v  -X abd -x '0,0,0,2,0,1,4,0,2,2,1,3' -c ./infxp/tests/adult/adult_nbestim_100_maxdepth_8.mod.pkl ./infxp/tests/adult/adult.csv </code>


* Most general explanation:

<code>$> ./infxp/GiAXp.py -v -X abd -M  -x '5.4,3.0,4.5,1.5' ./tests/iris/iris_nbestim_10_maxdepth_2.mod.pkl   ./tests/iris/iris.csv
</code>


## Citations

Please cite the following papers when you use this work:

```
@inproceedings{ims-ijcai21,
  author       = {Yacine Izza and
                  Jo{\~{a}}o Marques{-}Silva},
  editor       = {Zhi{-}Hua Zhou},
  title        = {On Explaining Random Forests with {SAT}},
  booktitle    = {Proceedings of the Thirtieth International Joint Conference on Artificial
                  Intelligence, {IJCAI} 2021, Virtual Event / Montreal, Canada, 19-27
                  August 2021},
  pages        = {2584--2591},
  publisher    = {ijcai.org},
  year         = {2021},
  url          = {https://doi.org/10.24963/ijcai.2021/356},
  doi          = {10.24963/ijcai.2021/356}
}

@inproceedings{IzzaIS-aaai24,
  author       = {Yacine Izza and
                  Alexey Ignatiev and
                  Peter J. Stuckey and
                  Jo{\~{a}}o Marques{-}Silva},
  editor       = {Michael J. Wooldridge and
                  Jennifer G. Dy and
                  Sriraam Natarajan},
  title        = {Delivering Inflated Explanations},
  booktitle    = {Thirty-Eighth {AAAI} Conference on Artificial Intelligence, {AAAI}
                  2024, Thirty-Sixth Conference on Innovative Applications of Artificial
                  Intelligence, {IAAI} 2024, Fourteenth Symposium on Educational Advances
                  in Artificial Intelligence, {EAAI} 2014, February 20-27, 2024, Vancouver,
                  Canada},
  pages        = {12744--12753},
  publisher    = {{AAAI} Press},
  year         = {2024},
  url          = {https://doi.org/10.1609/aaai.v38i11.29170},
  doi          = {10.1609/AAAI.V38I11.29170},
  timestamp    = {Tue, 02 Apr 2024 16:32:09 +0200},
  biburl       = {https://dblp.org/rec/conf/aaai/IzzaIS024.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}

@inproceedings{IzzaIRMS-ijcai25,
  author       = {Yacine Izza and
                  Alexey Ignatiev and
                  Sasha Rubin and
                  Jo{\~{a}}o Marques{-}Silva and
                  Peter J. Stuckey},
  title        = {Most General Explanations of Tree Ensembles},
  booktitle    = {Proceedings of the Thirty-Fourth International Joint Conference on
                  Artificial Intelligence, {IJCAI} 2025, Montreal, Canada, August 16-22,
                  2025},
  pages        = {5463--5471},
  publisher    = {ijcai.org},
  year         = {2025},
  url          = {https://doi.org/10.24963/ijcai.2025/608},
  doi          = {10.24963/IJCAI.2025/608},
  timestamp    = {Wed, 24 Sep 2025 17:45:28 +0200},
  biburl       = {https://dblp.org/rec/conf/ijcai/IzzaIR0S25.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}

@article{IzzaIHSM-corr26,
  author       = {Yacine Izza and
                  Alexey Ignatiev and
                  Xuanxiang Huang and
                  Peter J. Stuckey and
                  Jo{\~{a}}o Marques{-}Silva},
  title        = {Rigorous Explanations for Tree Ensembles},
  journal      = {CoRR},
  volume       = {abs/2603.29361},
  year         = {2026},
  url          = {https://doi.org/10.48550/arXiv.2603.29361},
  doi          = {10.48550/ARXIV.2603.29361},
  eprinttype   = {arXiv},
  eprint       = {2603.29361},
  timestamp    = {Fri, 17 Apr 2026 08:04:30 +0200},
  biburl       = {https://dblp.org/rec/journals/corr/abs-2603-29361.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}

```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
