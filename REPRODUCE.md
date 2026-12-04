# BI-V150 / MiniCPM5-2B draft contribution

The complete Tianshu competition implementation, scope, dependency patch,
reproduction commands, and measured results are documented in
[docs/tianshu/README.md](docs/tianshu/README.md).

This is a draft port for upstream review. Its runtime is the frozen, validated
competition implementation, including model-specific quantization and import
hooks; it is not yet a general-purpose default for arbitrary CoreX models.

The original package documentation and checksum inventory are preserved under
[docs/tianshu/frozen-release/](docs/tianshu/frozen-release/) as historical records.
Their paths refer to the original two-repository competition package. Use the
current contribution instructions above when installing this Git branch.
