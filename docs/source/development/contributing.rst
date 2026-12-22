Contributing to pyhctsa
=======================

We deeply appreciate your interest in contributing to `pyhctsa`. Contributions play a vital role in the continual development and enhancement of `pyhctsa`, 
a project built and enriched through community collaboration. By participating in this project, you are contributing to the broader community and 
helping shape the future of this software.

Code is not the only way to contribute to `pyhctsa`. Reviewing pull requests, answering questions to help others and aid in troubleshooting, 
organising and teaching tutorials, improving documentation are all priceless contributions to the project. 

Our Code of Conduct
-------------------
`pyhctsa` is committed to fostering a welcoming and inclusive community. All contributors and participants are expected to adhere to our `Code of Conduct <https://github.com/DynamicsAndNeuralSystems/pyhctsa/blob/main/.github/CODE_OF_CONDUCT.md>`_. 
Before engaging with the `pyhctsa` project, please take some time to read our `Code of Conduct <https://github.com/DynamicsAndNeuralSystems/pyhctsa/blob/main/.github/CODE_OF_CONDUCT.md>`_ and ensure that you abide by its terms. 
We believe in a respectful and harassment-free experience for everyone, and our `Code of Conduct <https://github.com/DynamicsAndNeuralSystems/pyhctsa/blob/main/.github/CODE_OF_CONDUCT.md>`_ outlines our expectations for participant behaviour. 

Types of contributions we seek
------------------------------
As a living library of time-series analysis methods, `pyhctsa` thrives on a wide range of contributions, and we welcome your ideas, feedback and code. Here are some of the ways you can contribute to the project:
    - **Integrating new time-series analysis methods**: We strive to provide the most comprehensive library of times-series features.
      If you have ideas for new time-series analysis methods or improvements to existing ones, we are eager to hear and
      collaborate with you. Any method, provided it is accompanied by a published 
      research paper, typically falls within our scope for consideration in the `pyhctsa` library. 
    - **Bug fixes**: Identifying and fixing bug are critical to maintaining the quality and reliability of `pyhctsa`. 
      We use GitHub issues to track all bugs an feature requests. Feel free to open an issue if you have found 
      a bug or wish to see a feature implemented.  
    - **Documentation**: Enhancing and updating our documentation to make it more comprehensive, up-to-date and user-friendly. 
      If you find a typo in the documentation, or have suggestions for improvements, do not hesitate to open a GitHub issue or,
      preferably, submit a GitHub pull request.
    - **Examples and tutorials**: Creating practical and informative examples or tutorials to assist users in understanding and utilising `pyhctsa`.
    - **Troubleshooting**: Another way to contribute is to report issues you are facing and give a "thumbs up" on 
      issues that others reported and that are relevant to you. It also helps us if you spread the word by referencing the project
      from your blogs and articles, link to it from your website, or simply 'star' the project on GitHub to say "I use it". 

Bug Reporting Guidelines
------------------------
We value bug reports as they play a crucial role in improving the quality of `pyhctsa`. We use GitHub issues to track bug requests, 
so if you encounter issues using this package, do not hesitate to submit a ticket to the `Bug Tracker <https://github.com/DynamicsAndNeuralSystems/pyhctsa/issues>`_.

Before submitting a ticket, it is recommended to check that your issue complies with the following rules before submitting:
    - Verify that your issue is not currently being addressed by an `existing ticket <https://github.com/DynamicsAndNeuralSystems/pyhctsa/issues>`_.
    - Ensure that your bug report complies with the `pyhctsa` bug report guidelines.

Submitting an ideal bug report
------------------------------
When submitting a bug report to the issue tracker in GitHub, please ensure that you follow these guidelines. 
This will streamline the resolution process and allow community members to provide good feedback. 
A good bug report shouldn’t leave others needing to chase you up for more information. 

Please try to be as detailed as possible in your report:
    - The ideal bug report should contain a short reproducible code snippet, this way anyone can try to reproduce the bug easily. 
      If your snippet is longer than 50 lines, please link to a gist or GitHub repo. 
    - If not feasible to include a reproducible snippet, please be specific about what classes/functions involved.
    - If an exception is raised, **please provide the full traceback**. 
    - Include your operating system, architecture and version number, as well as your Python version. 
    - Ensure all code snippets and error messages are formatted in `appropriate code blocks <https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/creating-and-highlighting-code-blocks>`_. 

Adding features
---------------
The default feature set (``pyhctsa/configurations/feature_config.yaml``) changes only at a release, and then in one step, so that users can tell which feature matrices are comparable.
Between releases, new operations are merged to ``main`` as candidates, outside the default set:

1. **Add the operation to the candidates configuration.**
   Merge the function, its tests and its docstring to ``main`` with an entry in ``pyhctsa/configurations/candidates.yaml`` (not ``feature_config.yaml``), and list it in the API reference.
   Candidates ship with every release and can be computed with ``FeatureCalculator(config_path='candidates')``.
   An entry with no hctsa counterpart names the default-set entry it builds on with ``variant_of``.
2. **Screen candidates before a new feature set.**
   Compute each candidate over Empirical1000 and the 1000×1000 collection, and record in its pull request: its largest rank correlation with any default feature (redundancy), its split-half reliability, the proportion of series on which it is NaN, and its run time.
   Drop outputs that duplicate another of its own outputs with ``exclude``.
3. **Promote the candidates that pass.**
   Move them into ``feature_config.yaml`` on the ``next`` branch (see below).

Changing the default feature set
--------------------------------
A pull request that changes the default feature set (the values or names of its features, or which features it contains) targets the ``next`` branch instead of ``main``.
``next`` collects these changes until a release takes them together.
Everything else (documentation, tests, new tools, candidates) targets ``main``, which is merged into ``next`` from time to time.
In the pull request, list the features that are added, removed, renamed or changed in value.

Versions of the feature set
---------------------------
The default feature set has its own label, separate from the package version: the year and a counter within that year.
The set of pyhctsa 2.0.0 is ``2026.1``.
Any change to the default set gives it a new label, and a release that leaves the set alone keeps the label.
Feature matrices computed with the same feature set are comparable, whichever package versions computed them.

A release that takes the changes on ``next``:

- gives the feature set a new label, stated in the release notes with the features that were added, removed, renamed or changed in value, so that users know which columns to recompute (all other columns remain comparable);
- recomputes and republishes the precomputed dataset features, and updates the checksums in :func:`~pyhctsa.utils.get_dataset_features`;
- updates the feature counts in the documentation.

The package version does not have to be a major one for this.
Major versions are for changes to how the code is used.

Pull Request Guidelines
-----------------------
To ensure a smooth and efficient review process, we ask that you adhere to the following guidelines when submitting a pull request:
    - **Include tests**: If your changes include new features or modifications to existing ones, 
      please include appropriate tests. Well-written tests are fundamental to ensuring the 
      reliability and stability of `pyhctsa`. To get an idea of the structure and conventions for 
      writing unit tests, see the `source code <https://github.com/DynamicsAndNeuralSystems/pyhctsa/tree/main/tests>`_ for existing `pyhctsa` unit tests. 
      Note we use `pytest <https://docs.pytest.org/en/7.4.x/>`_ for all unit testing as standard. 
    - **Update documentation**: If your changes involve user-facing features or significant modifications to existing functionalities, 
      please update the relevant documentation sections.
    - Follow Code Standards: Ensure your code adheres to the coding standards and style guidelines of `pyhctsa`. 
      Consistent coding styles contribute to the readability and maintainability of the project.
    - Compatibility checks: Verify that your changes are compatible with the supported versions of Python and any 
      other dependencies. All tests should pass on the continuous integration (CI) system after your pull request is submitted.

Submitted pull requests are reviewed on a regular basis. The `pyhctsa` core team evaluates each contribution for its quality, 
relevance, and alignment with the project's goals. Feedback will be provided, and we expect contributors to engage in a 
collaborative review process. If a pull request remains inactive for an extended period after feedback has been provided, 
it may be closed to keep the project's backlog manageable. 