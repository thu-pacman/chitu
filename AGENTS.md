This is the Chitu repo. Chitu is an LLM inference engine. See `README.md` for details.

# Before committing

1. Check "Coding style rules" below.
2. Run `mypy chitu` for static type checking. It is only a hint for you, and you don't need to fix them all. You don't need to suppress them or work around them either. Only fix real bugs in the code you have modified.
3. Use `black` to format Python code. Use `clang-format` to format C-like (C/C++/CUDA) code. Use `cargo fmt` in `csrc/rust` to format Rust code.
4. Run `./script/generate_cli_docs.py`, `./script/generate_http_api_docs.py`, `./script/generate_metrics_docs.py`, and `./script/generate_supported_models_docs.py` to update auto-generated docs.

# Coding style rules

When developing this repo, follow the rules below. Before committing, check your diff against the rules again.

## Commit and merge request messages are for all developers working on this repo

Readers of commit and merge request messages do not have the chat context between you and your user.

Example: Your user proposed an algorithm, but you found it impossible. After discussion with your user, your user agree to adjust to a new algorithm, and you finally implemented it.

Good merge request message for this example (provide context for readers):

> We have investigated the following algorithms:
> - Algorithm A: ...
> - Algorithm B: ...
> We finally decided to implement Algorithm B because ...

Bad merge request message for this example (readers will confused on what is a "new" algorithm):

> Why the new algorithm: ...

## Comments are for future developers

Comments should describe the fact, reasons, and pitfalls of the code. Comments shout NOT be used as a diff log. Readers do NOT care about the difference before and after your change.

Good comment:

```
# Set `c=3` because case X needs Y.
f(a, b, c=3)
```

Bad comment:

```
# Keep `a` and `b` as historical code. Fix it by adding `c=3`.
f(a, b, c=3)
```

## Organize sentences in comments by topics

One topic per sentences, rather than one object and all its related topic in one sentence.

Good comment:

```
# Reasoning is separated by delimiters. A delimiter may consist of multiple tokens. E.g., an
# XTML-like delimiter for model X.
#
# Reasoning is switchable per request: When on, the output starts from inside thinking channel.
# When off, the output starts from outside thinking channel.
```

Bad comment:

```
# Reasoning - switchable per request (thinking on/off), maybe with a multi-token channel
# delimiter (XTML like for model X) - makes output starting from inside thinking channel
# (thinking=True), or before thinking channel (thinking=False).
```

## Use unambiguous and consistent naming

Use the same name for the same thing. Use different names for different things.

## Use symmetric description on symmetric items

Avoid describing symmetric things differently, or readers may wonder if it imply some real differences. Keep real differences in description.

Bad example (readers will be confused on the "stdout" vs "screen" difference):

```
def print_int(x: int):
    """Print an integer number to stdout."""
    ...
```

```
def print_float(x: float):
    """Display a floating-point number onto screen."""
    ...
```

Good example:

```
def print_int(x: int):
    """Print an integer number to stdout."""
    ...
```

```
def print_float(x: float):
    """Print a floating-point number to stdout. May be inf or nan."""
    ...
```

## Abbreviations should not sacrifice clarity

It's generally preferred NOT to use abbreviations. If you really need to use abbreviations, for example in a variable name or in a table cell, define it explicitly.

Good example 1:

> Experiment result:
>
> | Case | Latency (ms) |
> |------|--------------|
> | A    | 100          |
> | B    | 200          |

Good example 2:

> Experiment result (latency denoted as L):
>
> | Case | L (ms) |
> |------|--------|
> | A    | 100    |
> | B    | 200    |

Bad example:

> Experiment result:
>
> | Case | L (ms) |
> |------|--------|
> | A    | 100    |
> | B    | 200    |

## User-facing configs should be worth tuning by users

When you want to add a new item in a config file, or a new environment variable, or a new command-line option, please consider the following.

You can add a user-facing config in the following cases:
1. You know sometimes one option is better and sometime another option is better, but you don't know eactly when, so you want the users to decide. Example: what kind of parallelism to use.
2. There is no better or worse on this config, but it depends on user preferences. Example: verbose level of logging.

Do NOT add a user-facing config in the following case:
1. You know exactly when to set the config to what value, or you know it is always better to set to a specific value. In this case, you should decide it in a programmatic way instead.
2. The config is only for a temporary probe or experiment, but not for production. In this case, drop the config.
3. The config is only for a permanent test, but not for production. In this case, you should implement a mock in the test instead.

After checking the rules above, if you still think the config is needed, please consider its form:
1. A new item in an existing Hydra config file is preferred, because we have established tooling around Hydra config files.
2. Otherwise, if you are editing a standalone test or installation script, a command line argument is preferred.
3. Environment variables are last resort, for special cases like options handled before Hydra initialization. If you really need to add an environment variable, please also update the environment variable sections in related documents.

## No additional type checks on variables already have systematic type checks

In order to keep the code clean, if we already have a systematic type check on some variables, no matter static or dynamic, don't check it again with ad-hoc code. If the existing systematic check is wrong, fix it instead of adding ad-hoc code.

Please especially note that most global configurations in this repo already have systematic type check against the type definition in `chitu/schemas/serve_config.py`.

Bad example 1:

```
x: int  # <- If this is already statically checked
if isinstance(x, int):  # <- Then don't check it again
```

Bad example 2:

```
ensure_int(x)  # <- If this is already dynamically checked
if isinstance(x, int):  # <- Then don't check it again
```

## Always leave a TODO comment for temporary workarounds

Future developers often imitate the current code. If the code you write is only a temporary workaround but you think it's not a good design, you won't want future developers to follow its pattern, so leave a comment.

Good example:

```
def func(x: int):
    if x is None:
        # TODO: `x` should not be `None` by design, but an important legacy user still passes
        # `None`, so we need to check it here. This does NOT mean you should check `None` in
        # all other functions. Typically you should trust the type hint.

        ...  # Fallback logic
    ...  # Compute on x
```

## Fold redundant code

Bad example (redundant variable passing):

```
sum = a + b
result = sum
return result
```

Good example (no redundant variable passing):

```
return a + b
```

Bad example (redundant function call):

```
def _sum(a, b):
    return a + b

def sum(a, b):
    return _sum(a, b)
```

Good example (no redundant function call):

```
def sum(a, b):
    return a + b
```

## Defensive programming is not to hide bugs, but to expose them

Good example (raise on unsupported cases):

```
def sqrt(x):
    if x >= 0:
        ... # compute arithmetic square root
    else:
        raise ValueError(f"x ({x}) cannot be a negative value")
```

Bad example (output incorrect result in unsupported cases):

```
def sqrt(x):
    x = abs(x)
    ... # compute arithmetic square root
```

## Defensive programming should not sacrifice functionality

Don't early-reject cases just because you have not tested them. Only reject cases that we have no code to support.

Bad example (sacrificing supported but just untested cases):

```
def plus(a, b):
    if a < 0 or b < 0:
        raise NotImplementedErorr()  # Not yet tested on negative values
    return a + b
```

Good example (only handle errors when there is really a problem):

```
def plus(a, b):
    try:
        return a + b
    except Exception as e:
        raise RuntimeError(f"Operator `+` is not supported on {a} and {b}") from e
```

## Implement conditions and branches with causation

Choose a branch when a condition logically cause it, not when a logically unrelated condition happens to be true.

Bad example (shared experts is unrelated to score function, but the pairing happens to be true when we develop):

```
if has_shared_experts
    moe_gate_shared_sigmoid(...)
else:
    moe_gate_no_shared_softmax(...)
```

Good example (check shared experts and score functions separatedly, and raise when unimplemented):

```
if has_shared_experts and score_func == "sigmoid":
    moe_gate_shared_sigmoid(...)
elif not has_shared_experts and score_func == "softmax":
    moe_gate_no_shared_softmax(...)
else:
    raise NotImplementedErorr(...)
```

Bad example (reject a random unsupported type)

```
if isinstance(obj, str):
    raise ValueError("obj should not be a str")
obj["x"] = 1
```

Good example (because we expect a dict, we check if it is a dict):

```
if not isinstance(obj, dict):
    raise ValueError("obj should be a dict")
obj["x"] = 1
```
