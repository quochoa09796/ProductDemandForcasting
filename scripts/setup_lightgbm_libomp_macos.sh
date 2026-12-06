#!/usr/bin/env bash
# Make the LightGBM wheel load libomp on macOS arm64 without Homebrew's libomp.
#
# Why: lightgbm-4.7.0-py3-none-macosx_12_0_arm64.whl links @rpath/libomp.dylib and its
# rpaths point to /opt/homebrew/opt/libomp/lib and /opt/local/lib/libomp. If neither exists,
# `import lightgbm` fails. Two supported fixes:
#   (A) brew install libomp            (preferred when Homebrew is available)
#   (B) this script: reuse the arm64 libomp.dylib shipped inside scikit-learn's wheel,
#       copy it next to lib_lightgbm.dylib, add @loader_path to its rpath, re-sign ad hoc.
#
# Idempotent: safe to run repeatedly. Usage: scripts/setup_lightgbm_libomp_macos.sh [path/to/venv]
set -euo pipefail

VENV="${1:-.venv}"
PY="$VENV/bin/python"
[[ "$(uname -s)" == "Darwin" ]] || { echo "Not macOS: nothing to do."; exit 0; }

if [[ -f /opt/homebrew/opt/libomp/lib/libomp.dylib ]]; then
  echo "Homebrew libomp found; no patch needed."
else
  SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  LGB_LIB="$SITE/lightgbm/lib"
  SK_OMP="$SITE/sklearn/.dylibs/libomp.dylib"
  [[ -f "$LGB_LIB/lib_lightgbm.dylib" ]] || { echo "lightgbm not installed in $VENV" >&2; exit 1; }
  [[ -f "$SK_OMP" ]] || { echo "scikit-learn libomp not found at $SK_OMP (install requirements first)" >&2; exit 1; }

  cp -f "$SK_OMP" "$LGB_LIB/libomp.dylib"
  if ! otool -l "$LGB_LIB/lib_lightgbm.dylib" | grep -q "path @loader_path "; then
    install_name_tool -add_rpath @loader_path "$LGB_LIB/lib_lightgbm.dylib"
  fi
  codesign --force --sign - "$LGB_LIB/libomp.dylib" "$LGB_LIB/lib_lightgbm.dylib"
  echo "Patched $LGB_LIB (libomp copied from scikit-learn, rpath @loader_path)."
fi

"$PY" -c "import lightgbm as lgb; print('lightgbm', lgb.__version__, 'import OK')"
