# Native renderer release plan

The first end-to-end target is the Softbox Table **Point-Light Still**. A standalone C application submits a prepared scene, camera, and render settings and receives scene-linear colour and coverage on CPU and CUDA. Ordinary Python and the PyTorch adapter expose the same engine. Existing differentiable primitives retain their forward and backward contracts.

## Work and verification

| Work | Evidence for review |
| --- | --- |
| [Blender EEVEE references](https://github.com/dependanz/gffx/issues/11) | A versioned, licensed scene and evaluated fixture, a point-light still, a softbox still and a moving-light reference. Record settings, linear outputs, hashes and display transform. |
| [C11 frame rendering](https://github.com/dependanz/gffx/issues/12) | A standalone C process renders the fixture on CPU with Python and LibTorch absent. It owns the passes, temporary storage and resolved outputs. |
| [CUDA frame rendering](https://github.com/dependanz/gffx/issues/13) | The same C entry point renders the fixture on an identified GPU. Document CPU/CUDA tolerances, frame times and memory. |
| [Python and PyTorch bindings](https://github.com/dependanz/gffx/issues/14) | A Torch-free Python install renders the fixture. The tensor adapter respects device and stream lifetimes. Existing differentiable-operation regressions pass. |
| [Artifacts and release evidence](https://github.com/dependanz/gffx/issues/15) | Verify installed artifacts, compare both bindings with the direct C call and report EEVEE visual differences separately from implementation discrepancies. |

The new scene has its own input identity. Historical A03 is a useful control for one-point-light behavior. [Studio A–D integration](https://github.com/dependanz/gffx/pull/9) supplies prior implementation and test evidence for evaluating reusable kernels. Later Studios, including Einar Portrait, continue the HIGH_QUALITY-RASTERIZATION-Studios programme after the initial frame milestone.

Release numbering and publication follow the repository's release process after implementation and qualification.
