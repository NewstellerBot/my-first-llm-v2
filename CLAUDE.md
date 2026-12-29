# Code rules

- Limit code comments to one-liners.
- No defaults: every setting is a required argument.
- Fail fast and loud: validate all inputs before doing any work, and exit non-zero with a clear error. No silent fallbacks.
- No bare values inside the code: name each one as a constant at the top of the file, or put it in a config file.
