use abi_contract::{ParamType, PluginSpec, StringConstraint, ToolSafetyClass};

use super::{core_spec, param};

pub fn specs() -> Vec<PluginSpec> {
    vec![
        core_spec(
            "packages",
            "search_packages",
            "Search the Alpine APKINDEX catalog by package name or keyword",
            &[
                "apk", "pkg", "package", "packages", "search", "find", "available", "catalog",
                "apkindex", "repo", "software", "app",
            ],
            ToolSafetyClass::ReadOnly,
            vec![param(
                "query",
                ParamType::Str {
                    constraint: StringConstraint::Identifier {
                        max_len: 48,
                        allow_dot_plus: true,
                        exclude_shells: false,
                    },
                },
                true,
                "Package search query",
            )],
            None,
            3_000,
        ),
        core_spec(
            "packages",
            "list_installed_packages",
            "List Alpine musl packages currently installed on /data",
            &[
                "apk", "pkg", "package", "packages", "installed", "list", "pkgdb", "software",
            ],
            ToolSafetyClass::ReadOnly,
            Vec::new(),
            None,
            2_000,
        ),
        core_spec(
            "packages",
            "install_package",
            "Verify RSA+SHA256 signatures and transactionally install an Alpine package",
            &[
                "apk", "pkg", "package", "install", "add", "download", "setup", "software",
                "binary", "tool",
            ],
            ToolSafetyClass::Reversible,
            vec![param(
                "name",
                ParamType::Str {
                    constraint: StringConstraint::Identifier {
                        max_len: 48,
                        allow_dot_plus: true,
                        exclude_shells: true,
                    },
                },
                true,
                "Alpine package name to install",
            )],
            None,
            15_000,
        ),
        core_spec(
            "packages",
            "remove_package",
            "Remove an installed Alpine package and clean up its tracked files",
            &[
                "apk", "pkg", "package", "remove", "uninstall", "delete", "purge", "del",
            ],
            ToolSafetyClass::Destructive,
            vec![param(
                "name",
                ParamType::Str {
                    constraint: StringConstraint::Identifier {
                        max_len: 48,
                        allow_dot_plus: true,
                        exclude_shells: true,
                    },
                },
                true,
                "Installed Alpine package name to remove",
            )],
            None,
            10_000,
        ),
    ]
}
