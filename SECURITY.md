# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately, through
[GitHub's private vulnerability reporting](https://github.com/milkyapps/onnxtore/security/advisories/new),
not in a public issue. Include what you found, how to reproduce it, and its
impact. You can expect an answer within a week.

## Scope

onnxtore downloads files and runs the programs it builds from them, so these
matter most:

- downloads that escape the cache folder, or that are used without matching
  their expected hash;
- access tokens sent anywhere but the model hub;
- compiled programs, or the runtime, misbehaving on a malformed ONNX file in a
  way worse than a clean error.

Only the latest commit on `master` is supported.
