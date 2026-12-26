#!/usr/bin/env python3
"""Check nm output against the existing C headers and Kotlin native declarations."""

import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "Java_org_bitexperiments_bci_NativeBridge_"
JAVA = {
    "Int": "int", "Long": "long", "Boolean": "boolean", "Float": "float", "Double": "double",
    "ByteBuffer": "java.nio.ByteBuffer", "String": "String", "Unit": "void",
    "IntArray": "int[]", "FloatArray": "float[]", "Array<String>": "String[]",
    "ByteArray": "byte[]",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java-out", type=Path, help="Generate the host JVM test declarations")
    args = parser.parse_args()

    headers = ROOT / "include/bci"
    header = "\n".join((headers / name).read_text() for name in ("c_api.h", "c_api_extensions.h"))
    c_names = set(re.findall(r"\b(bci_\w+)\s*\(", re.sub(r"//[^\n]*", "", header)))
    kotlin = ROOT / "android_app/app/src/main/java/org/bitexperiments/bci/NativeBridge.kt"
    source = kotlin.read_text().split("internal object NativeBridge {", 1)[1].split("\n}", 1)[0]
    if 'System.loadLibrary("bci_jni")' not in source:
        raise SystemExit("NativeBridge.kt must load libbci_jni.so")
    methods = re.findall(r"external\s+fun\s+(\w+)\s*\(([^)]*)\)(?:\s*:\s*(\w+))?", source)
    if not c_names or not methods or len(methods) != source.count("external fun"):
        raise SystemExit("Cannot parse NativeBridge.kt or the C headers")
    jni_names = {PREFIX + name for name, _, _ in methods}
    expected = c_names | jni_names
    exported = set()
    for line in sys.stdin:
        if not line.strip():
            continue
        symbol = line.split()[-1].lstrip("_")
        if symbol.startswith(("bci_", "Java_")):
            exported.add(symbol)
    if exported != expected:
        raise SystemExit(f"Missing exports {sorted(expected - exported)}\n"
                         f"Unexpected exports {sorted(exported - expected)}")
    print(f"Verified {len(c_names)} C and {len(jni_names)} JNI exports")

    if args.java_out:
        lines = [
            "package org.bitexperiments.bci;",
            "final class NativeFailure extends IllegalStateException {",
            "    public NativeFailure(String detail) { super(detail); }",
            "}",
            "final class NativeBridge {",
            '    static { System.loadLibrary("bci_jni"); }',
            "    static final NativeBridge INSTANCE = new NativeBridge();",
        ]
        for name, parameters, result in methods:
            args_list = []
            for parameter in parameters.split(","):
                if parameter.strip():
                    field, kind = parameter.split(":")
                    args_list.append(f"{JAVA[kind.strip().rstrip('?')]} {field.strip()}")
            lines.append(f"    native {JAVA[result or 'Unit']} {name}({', '.join(args_list)});")
        lines.append("}")
        args.java_out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
