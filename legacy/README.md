# Legacy prototypes

The first versions of the tool, by Arya Nandgude, kept for the project's
history. The current tool in `balancer/` grew out of these. Nothing here is
imported by `balancer/` or by the tests.

- `prototype_v0/`: the earliest scripts (card duel, Nim, agents, strategy
  search, optimizer, human play). They used to sit in a deeply nested
  `balance_tool/balance_tool/...` folder; they were moved here flat, unchanged.
- `prototype_v1/`: the first packaged version (`balance_tool`), formerly the
  `project-AI/` folder.

`git log --follow legacy/<file>` shows each file's full history.
