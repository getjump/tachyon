#!/bin/bash
# Builds tools/ane/build/libane_bridge.dylib (Swift, Core ML). Not part of any cargo build.
set -e
cd "$(dirname "$0")"
mkdir -p build
swiftc -O -emit-library -o build/libane_bridge.dylib ane_bridge.swift -framework CoreML -framework Foundation
echo "built $(pwd)/build/libane_bridge.dylib"
