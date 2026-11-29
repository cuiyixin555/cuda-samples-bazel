def python_demo(name, output, wrapper, script, extra_srcs = []):
    srcs = [
        wrapper,
        script,
        "requirements.txt",
        "//samples/python:python_demo_launcher.h",
    ] + extra_srcs

    native.genrule(
        name = name,
        srcs = srcs,
        outs = [output],
        cmd = """
CXX=$$(command -v "$${{CXX:-c++}}" 2>/dev/null || true)
if [ -z "$$CXX" ]; then
  echo "A C++17 compiler is required to build the Python sample launcher" >&2
  exit 1
fi
HEADER="$(location //samples/python:python_demo_launcher.h)"
HEADER_DIR=$$(dirname "$$HEADER")
"$$CXX" -std=c++17 -O2 -I"$$HEADER_DIR" \\
  $(location {wrapper}) -o $@
""".format(wrapper = wrapper),
        executable = True,
        local = True,
        tags = ["no-sandbox"],
    )
