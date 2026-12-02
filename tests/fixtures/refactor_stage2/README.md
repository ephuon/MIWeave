# Interface compatibility snapshots

These fixtures define the interface and validation baselines used by the
MIWeave compatibility tests. They are test expectations, not experiment results.

- `interfaces.json`: 62 public operator declarations and the Core schema,
  including aliases, defaults, validation settings, backend requirements,
  implementation versions, and parallel versions.
- `parameter_rules.json`: location-independent ASTs of parameter validators
  and helper functions.
- `test_mapping.csv`: baseline test node IDs and their compatibility mappings.

Capture/check functions are in `tests/helpers/interface_snapshot.py`.
The contract tests read these fixtures without regenerating expected answers.
Update a baseline only when an intentional interface change has been reviewed;
do not refresh snapshots merely to make a test pass.
Behavioral validation and state cleanup tests remain required alongside snapshots.

These snapshots do not establish paper reproduction results or hardware parity.
