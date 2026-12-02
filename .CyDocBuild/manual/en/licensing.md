---
id: licensing
title: Licenses and components
description: Identify the product license and optional documentation and GPU components.
section: Reference
parent: overview
order: 80
revision: 2
previous: troubleshooting
next:
---

## CyFold license {#product}

CyFold is distributed under the MIT license, copyright 2026 MrMybal CyberAlien. Preserve its license notice with copies or substantial portions of the software. The complete terms are in the repository’s [LICENSE](https://github.com/MrMybal/CyFold/blob/main/LICENSE).

## Components and scope {#components}

| Component | License | Scope |
| --- | --- | --- |
| CyFold Core | MIT | C++20 runtime; no external libraries when tracing is OFF |
| CyInsightLib 0.1.0 | MIT | Optional common runtime with `CYFOLD_TRACE=ON` |
| volk | MIT | Optional Vulkan runner |
| Vulkan-Headers | Apache-2.0 OR MIT, according to individual headers | Optional Vulkan runner |
| CyDoc 0.2.0 | MIT | This documentation reader and its generation tools |
| marked, PrismJS, esbuild | MIT | Documentation generation; not CyFold Core dependencies |
| TypeScript | Apache-2.0 | Building the CyDoc toolchain |

The repository includes the vendored component notices under `third_party/licenses/` and the component index in `third_party/manifest.json`. The complete generated documentation directory includes the reader’s notices in `DocData/`. Toolchain licenses do not change the license of CyFold.

## Project links {#links}

- [CyFold repository](https://github.com/MrMybal/CyFold)
- [Issue tracker](https://github.com/MrMybal/CyFold/issues)
- [CyDoc](https://github.com/MrMybal/CyDoc)
- [volk](https://github.com/zeux/volk)
- [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers)
