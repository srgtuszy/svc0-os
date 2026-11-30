use abi_contract::{
    ParamType, PluginSpec, StringConstraint, ToolSafetyClass, MAX_MANAGED_FILE_BYTES,
};

use super::{core_spec, param};

pub fn specs() -> Vec<PluginSpec> {
    vec![
        core_spec(
            "files",
            "read_config_file",
            "Read a managed config or web file under /etc, /var/www, or /data",
            &[
                "cat", "read", "view", "show", "inspect", "file", "config", "conf", "etc",
                "html", "text",
            ],
            ToolSafetyClass::ReadOnly,
            vec![param(
                "file_path",
                ParamType::Str {
                    constraint: StringConstraint::ManagedFilePath,
                },
                true,
                "Path under /etc/, /var/www/, or /data/",
            )],
            Some("!cat"),
            2_000,
        ),
        core_spec(
            "files",
            "write_managed_file",
            "Atomically write a managed file under /etc, /var/www, or /data",
            &[
                "write", "edit", "save", "update", "overwrite", "file", "config", "conf",
                "html", "index", "etc", "content",
            ],
            ToolSafetyClass::Reversible,
            vec![
                param(
                    "file_path",
                    ParamType::Str {
                        constraint: StringConstraint::ManagedFilePath,
                    },
                    true,
                    "Destination path under /etc/, /var/www/, or /data/",
                ),
                param(
                    "content",
                    ParamType::Str {
                        constraint: StringConstraint::PrintableAscii {
                            min_len: 0,
                            max_len: MAX_MANAGED_FILE_BYTES as u16,
                        },
                    },
                    true,
                    "File text content (<= 16 KiB)",
                ),
            ],
            Some("!write"),
            3_000,
        ),
    ]
}
