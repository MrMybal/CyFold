---
id: licensing
title: Licences et composants
description: Identifier la licence du produit et les composants facultatifs GPU et documentaires.
section: Référence
parent: overview
order: 80
sourceRevision: 3
previous: troubleshooting
next:
---

## Licence CyFold {#product}

CyFold est distribué sous licence MIT, copyright 2026 MrMybal CyberAlien. Conservez sa notice avec les copies ou parties substantielles du logiciel. Le texte complet figure dans [LICENSE](https://github.com/MrMybal/CyFold/blob/main/LICENSE) dans le dépôt.

## Composants et périmètre {#components}

| Composant | Licence | Périmètre |
| --- | --- | --- |
| CyFold Core | MIT | Bibliothèque C++20 sans bibliothèque externe quand le suivi est OFF |
| CyInsightLib 0.1.1 | MIT | Runtime commun facultatif avec `CYFOLD_TRACE=ON` |
| volk | MIT | Moteur Vulkan facultatif |
| Vulkan-Headers | Apache-2.0 OR MIT, selon chaque en-tête | Moteur Vulkan facultatif |
| CyDoc 0.2.0 | MIT | Lecteur de ce manuel et outils de génération |
| marked, PrismJS, esbuild | MIT | Génération documentaire ; aucune dépendance du cœur CyFold |
| TypeScript | Apache-2.0 | Compilation des outils CyDoc |

Le dépôt fournit les notices des composants embarqués dans `third_party/licenses/` et leur index dans `third_party/manifest.json`. Le répertoire documentaire généré complet contient les notices du lecteur sous `DocData/`. Les licences des outils ne changent pas celle de CyFold.

## Liens du projet {#links}

- [Dépôt CyFold](https://github.com/MrMybal/CyFold)
- [Suivi des problèmes](https://github.com/MrMybal/CyFold/issues)
- [CyDoc](https://github.com/MrMybal/CyDoc)
- [volk](https://github.com/zeux/volk)
- [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers)
