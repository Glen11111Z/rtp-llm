# Vendored acblasLt headers (T-Head PPU SDK). Headers only: the runtime
# library is dlopen()ed from /usr/local/PPU_SDK/lib so Bazel's sandbox does not
# need access to SDK paths at link time.
cc_library(
    name = "ppu_sdk_hdrs",
    hdrs = glob([
        "include/**/*.h",
        "include/**/*.hpp",
    ]),
    includes = ["include"],
    visibility = ["//visibility:public"],
    target_compatible_with = select({
        "@//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)
