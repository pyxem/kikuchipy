### Requirements
- Read the [contributing guide](https://kikuchipy.org/en/stable/dev/index.html).
- Filling out the template; it helps the review process and it is useful to summarize the PR.
- This template can be updated during the progression of the PR to summarize its status.

*You can delete this section after you've read it.*

### Description of the change
<!-- Remember to branch off the develop branch for new features and the main branch for patches. -->


### Progress of the PR
- [ ] [Docstrings for all functions](https://numpydoc.readthedocs.io/en/latest/example.html)
- [ ] Unit tests with pytest for all lines
- [ ] Clean code style by [running black via pre-commit](https://kikuchipy.org/en/latest/dev/code_style.html)

### Minimal example of the bug fix or new feature
```python
>>> import kikuchipy as kp
>>> s = kp.data.nickel_ebsd_small()
>>> s
<EBSD, title: patterns Scan 1, dimensions: (3, 3|60, 60)>
>>> # Your new feature...
```

*Note that this example can be useful to update the user guide.*

### AI-assisted contribution?
See the [kikuchipy AI policy](https://github.com/pyxem/kikuchipy/blob/main/AI-POLICY.md).

- [ ] Human-only contribution
- [ ] AI-assisted contribution: every AI-assisted commit carries `Assisted-by: <tool>:<model>` and no AI `Co-authored-by:` trailer

### For reviewers
<!-- Don't remove the checklist below. -->
- [ ] Files with a BSD 3-Clause license do not import from GPLv3+ software.
- [ ] The PR title is short, concise, and will make sense 1 year later.
- [ ] New functions are imported in corresponding `__init__.pyi`.
- [ ] New features, API changes, and deprecations are mentioned in the unreleased
      section in `CHANGELOG.rst`.
- [ ] New contributors are added to `src/kikuchipy/__init__.py` and `.zenodo.json`.
