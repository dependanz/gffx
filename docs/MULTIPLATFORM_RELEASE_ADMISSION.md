# Cross-platform stable release admission (adopted for 0.2.2 onward)

## Publication invariant

A stable GFFX release is an **atomic platform release**, not a successful upload from one builder.
A release event must not upload to PyPI unless every platform in the canonical matrix
('tools/ci_matrix.py') has an exact, tested wheel, and the matching source archive is
present. The matrix is the executable source of truth; adding a platform increases the
required artifact set rather than silently leaving publication permissive.

As of this proposal, the CPU-wheel matrix is:

- Windows x86-64, CPython 3.10+ ABI3
- Linux x86-64, manylinux 2.28, CPython 3.10+ ABI3
- Linux ARM64, manylinux 2.28, CPython 3.10+ ABI3
- macOS ARM64, macOS 14+, CPython 3.10+ ABI3

macOS Intel is not yet in the canonical matrix and must be explicitly added and qualified
before being advertised as supported. "Unix" is not a blanket compatibility guarantee:
Linux distributions meeting the manylinux floor are the initial Unix targets. Other
Unix platforms need their own compatibility matrix and test hardware.

## Accelerator policy

The Windows x86-64 and Linux x86-64 release wheels must contain the lazy optional
GFFX CUDA provider. A GPU or driver is **not** required for installation or CPU use;
the provider remains opt-in at runtime. Inclusion is necessary but insufficient: Windows x64 uses real NVIDIA-device
qualification against the candidate wheel as a release gate. Linux x64 uses
the hosted manylinux build, CPU/adapter functional tests and optional CUDA
provider payload checks as release gates; real Linux CUDA operation testing has
been exercised separately under WSL2. Independent native-Linux NVIDIA testing
is additional assurance to be developed after 0.2.2, not a publication blocker.
For every tested path we retain exact source, wheel hashes, device and limitations.

Linux ARM64 and macOS ARM64 are CPU admission targets until specifically qualified.
Do not claim CUDA on macOS. Apple Silicon GPU acceleration requires a distinct
Metal/MPS implementation or an explicitly tested Torch/MPS operation path; installing
a CUDA package would not supply it.

## Required release pipeline

1. Select an exact release source commit and version, not an independently moving branch.
2. Build each platform artifact and an sdist reproducibly from that same commit.
3. Install each wheel in a clean target environment, execute native/adapter functionality,
   exercise gradients and the packaged Cornell-box example, and verify uninstall.
4. Run a representative supported Python/PyTorch compatibility matrix. Do not infer
   support for PyTorch versions that were never tested.
5. Qualify the CUDA-enabled Windows release wheel on a real NVIDIA host.
   Preserve the Linux WSL2 CUDA results as supplemental evidence, not native-Linux certification.
   Independent Linux hardware and separate native-Mac hardware testing are future assurance.
6. Assemble the complete exact-artifact set into a clean publication-only directory.
7. Run 'python tools/release_bundle_gate.py --dist <publication-directory>' to reject
   missing platforms, missing x64 CUDA providers, missing sdist, mismatched tags,
   version/metadata disagreement, inconsistent dependencies, and unknown files.
8. Require owner release approval and upload those *same* artifacts in one isolated
   OIDC Trusted Publishing step. Never rebuild between validation and publication.
9. Confirm PyPI exposes every intended wheel, and perform public-index installation
   smoke tests in disposable target-platform environments.

The inventory gate and exact-source RC receipt are enforced by the manual
`publish-multiplatform.yml` workflow. The legacy `publish-alpha.yml`
is version-specific and must not be reused for 0.2.2.

## Completed 0.2.2 release qualification (December 1, 2026)

- Stable tag: `v0.2.2`, pointing to source
  `26613de0feffd542550e6d2cdee77827bc3b2a3c`.
- [RC #5](https://github.com/dependanz/gffx/actions/runs/46534746464):
  four wheels and one source archive; all 100 installed-wheel compatibility
  environments; real Windows NVIDIA CTests (60/60), Compute Sanitizer
  (two zero-error memchecks), and installed Windows CUDA provider loading.
- Linux x64 CUDA wheel was built with the pinned CUDA 12.9 manylinux image
  and passed installed-wheel checks. A subsequent direct Google Colab T4
  test exercised native Linux CUDA provider loading and scene rendering.
  This does not establish blanket compatibility across Linux GPU drivers.
- [Protected PyPI upload](https://github.com/dependanz/gffx/actions/runs/46712999268):
  separate owner-approved OIDC publishing job; no rebuilding after the
  artifact receipt was approved.
- The five public PyPI file hashes were independently checked against RC #5.
  See [release evidence](RELEASE_0_2_2.md).

## Publication workflow and remaining assurance

`publish-multiplatform.yml` is manual and owner-restricted. Its unprivileged
preflight verifies the stable tag's checked-out source SHA, successful RC run,
version metadata, SHA-256 receipt and Windows NVIDIA device report. A separate
protected `pypi` OIDC job uploads the previously qualified bytes without
checking out or executing candidate code.

Independent native-Linux GPU numerical/gradient qualification, broader driver
floor mapping, dedicated native-Mac tests and renderer performance profiling
remain useful follow-ups. Linux ARM64 and macOS ARM64 continue as CPU-only
release targets. Such future work must not retroactively broaden the bounded
0.2.2 release contract.
