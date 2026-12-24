# Generated runtime contract fixture

`runecontract` started as output from [Contract.rosetta](Contract.rosetta) and
[rune-python-generator at 012c933](https://github.com/finos/rune-python-generator/tree/012c9337525ca8a2ad9d5f9704c74d12a93f5181).
Its runtime imports and call sites were then updated by hand for the internal
helper rename. Pytest imports this package directly without Java or CDM.

## Generator changes to follow

- Use explicit imports for the internal helpers in
  [the bundle](runecontract/_bundle.py) and standalone modules. The runtime modules'
  `__all__` lists cover application imports. See `BUNDLE_IMPORTS` in
  [the contract tests](../test_generator_contract.py) for the full set.
- Use `_BaseReference`, `_serializer()` and `_validator()` in field annotations
  and deferred model rebuilds. Enums inherit from `_EnumWithMetaMixin` and
  generated enum metadata expressions call `_deserialize()`.
- Use the prefixed names at call sites, including decorators, choice alias maps,
  native registration and function bodies. Keep public names such as
  `Reference`, `ObjectBuilder` and `rune_sorted` unchanged.

## Regeneration

Once the generator implements these changes, compare fresh output with this
fixture. From the runtime root, set `GENERATOR_JAR` to the built generator and
use a fresh output directory.

```sh
java -cp "$GENERATOR_JAR" com.regnosys.rosetta.generator.python.PythonCodeGeneratorCLI \
  -f test/fixtures/Contract.rosetta -p runecontract -v 1.0.0 -t .tmp/contract
```

Check that the CLI validated `runecontract.model`. Replace only the Python files
in `test/fixtures/runecontract` with the ones from `.tmp/contract/src/runecontract`.
Omit the variable `__build_time__` line in `version.py`, strip trailing whitespace
and use one final newline. Run `test/test_generator_contract.py` against the result.
