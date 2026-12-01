# Current release support status

**Published:** [GFFX 0.2.2](https://pypi.org/project/gffx/0.2.2/)
(December 1, 2026). It extends the former Windows-only 0.2.1 distribution
to four `cp310-abi3` binary wheels and one source archive.
The published files' SHA-256 digests match the approved RC #5 receipt.
See [the 0.2.2 release evidence](RELEASE_0_2_2.md).

## Supported installation targets

| Platform | Binary wheel | Native GFFX CUDA provider |
| --- | --- | --- |
| Windows x86-64 | CPython 3.10–3.14 | Bundled, optional; Windows NVIDIA tests passed |
| Linux x86-64, glibc 2.28+ | CPython 3.10–3.14 | Bundled, optional; native Colab T4 render observed |
| Linux ARM64, glibc 2.28+ | CPython 3.10–3.14 | Not included (CPU only) |
| macOS 14+, Apple Silicon ARM64 | CPython 3.10–3.14 | Not included (CPU only) |

The runtime dependency is `torch>=2.10.0,<=2.14.1`. These are tested
compatibility bounds, not a security-maintenance statement about every
PyTorch version. `import gffx` remains lazy; native core and CPU operations
do not require an NVIDIA driver. A compatible CUDA-enabled PyTorch build
must be separately selected for GPU use.

macOS Intel, Alpine/musllinux, FreeBSD, other architectures and Linux systems
below the documented glibc floor are not part of the binary distribution
contract. The presence of an sdist is not a guarantee of supported source
builds on those hosts. Metal/MPS acceleration is not admitted.

## Release evidence

- [RC #5](https://github.com/dependanz/gffx/actions/runs/46534746464):
  four platform wheel builds, a complete five-file bundle,
  100 installed-wheel platform/Python/PyTorch compatibility tests,
  60/60 native Windows CUDA CTests, two Compute Sanitizer memchecks with
  zero errors, and exact Windows CUDA wheel/provider loading.
- [Protected PyPI publication](https://github.com/dependanz/gffx/actions/runs/46712999268):
  exact source/tag/receipt preflight and owner-approved OIDC upload.
- The published PyPI index listed the five expected artifacts with SHA-256
  values matching the qualified candidate.
- Supplemental Google Colab Tesla T4 test with the qualified Linux x86-64
  wheel: Python 3.13.16, PyTorch 2.14.1+cu130, NVIDIA provider loaded,
  Cornell-box `cuda:0` rendering. At 512×512 with shadows, measured median
  forward-only wall-clock time was 1.780 s over three runs. This is not a
  general driver-compatibility, numerical-gradient or real-time claim.

The 100-environment matrix establishes package/adapter smoke compatibility;
it does **not** mean 100 full numerical or GPU qualification suites passed.
Linux WSL2 GPU evidence is supplementary and does not substitute for
independent native-Linux certification.

## Boundaries and historical policies

Scene rendering, materials and CUDA are still experimental beyond the
release's measured acceptance profiles. Compilation/export,
higher derivatives, continuous streaming, general real-time throughput and
Blender-comparable performance are not admitted. No general CUDA hardware,
driver or memory-capacity guarantee follows from a successful T4 or Windows
device test.

[0.2.1 release policy](RELEASE_POLICY_0_2_1.md) and
[0.2.1 release evidence](RELEASE_0_2_1.md) remain historical.
[Alpha support history](ALPHA_SUPPORT_HISTORY.md) records earlier profiles.

The reference campaign remains paused. Future Studio/renderer performance
and independent native-Linux/Mac assurance are separate development work.
