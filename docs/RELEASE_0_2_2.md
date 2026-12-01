# GFFX 0.2.2 — published release evidence

**Published:** December 1, 2026  
**PyPI:** https://pypi.org/project/gffx/0.2.2/  
**Tag:** `v0.2.2`  
**Exact source:** `26613de0feffd542550e6d2cdee77827bc3b2a3c`  
**RC qualification:** https://github.com/dependanz/gffx/actions/runs/46534746464  
**Production upload:** https://github.com/dependanz/gffx/actions/runs/46712999268

## Published distributions and SHA-256

| Distribution | SHA-256 |
| --- | --- |
| `gffx-0.2.2-cp310-abi3-win_amd64.whl` | `e52fca21312e4095a36b4f819f075941208e718593d2eb2702f1ffc99a5a6965` |
| `gffx-0.2.2-cp310-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` | `7da9374ca3b38a055a7956d4e0417b7f2330fe7b499bd7e7bdaa4f866462a538` |
| `gffx-0.2.2-cp310-abi3-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl` | `3510b5619ebffadadd9a395d3f8704ff04efdeaa6c84edac3f9d62f6a622e066` |
| `gffx-0.2.2-cp310-abi3-macosx_14_0_arm64.whl` | `fdc0d6010f555f4f454b65486ff28ee6133c94c6822c19253b7390af1c5e4506` |
| `gffx-0.2.2.tar.gz` | `ad549609c18ad916fcc9ff1091207f8270046cf1787a7e1a9cf9cc6d02452e3b` |

The published PyPI JSON index was checked against the same five-file
digest inventory as RC #5. The RC receipt binds these bytes to the exact
source SHA and run ID. This receipt is an integrity claim, not a digital
signature; the publisher also verifies the successful GitHub Actions run.

## Qualification summary

- Four `cp310-abi3` wheel builds (Windows x86-64, Linux x86-64,
  Linux ARM64 and macOS ARM64); one source distribution.
- 100 installed-wheel platform × Python × PyTorch compatibility smoke
  environments passed. Those are not 100 full GPU/gradient suites.
- Windows RTX 5090: 60/60 native CUDA CTests and two zero-error
  Compute Sanitizer checks, plus installed release wheel provider loading.
- Linux x86-64 CUDA provider included and packaged with a pinned CUDA
  12.9 manylinux build image.
- Supplemental native Linux Colab Tesla T4:
  qualified Linux wheel installed on Python 3.13.16 with
  PyTorch 2.14.1+cu130; CUDA provider loaded and scene rendering
  produced a 512×512 image on `cuda:0`.
  The forward-only median observed over three renders was 1.780 s.
  This is device-specific evidence, not a general Linux GPU guarantee.
- Protected `pypi` environment approval and trusted OIDC publishing
  uploaded the exact qualified artifacts without source rebuilding.

## Scope and limitations

The documented/tested binary Linux floor is glibc 2.28+, despite additional
manylinux tags on the repaired wheels. Linux ARM64 and Apple Silicon
macOS are CPU-only GFFX-provider targets in 0.2.2. Mac Intel, Alpine/musl
and other Unix systems are not covered by the binary distribution contract.

Renderer performance, Blender comparison, general real-time operation,
compiled/exported graphs, and broad hardware/driver compatibility remain
separate work. Consult [installation](INSTALLATION.md) and
[support status](SUPPORT_STATUS.md) for precise boundaries.
