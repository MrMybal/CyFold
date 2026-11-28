---
id: gpu
title: Décompression GPU
description: Compiler les shaders Slang et traiter une trame avec Vulkan 1.3.
section: Intégration
parent: overview
order: 40
sourceRevision: 1
previous: cpp-api
next: integration
---

## Compiler les outils GPU {#build}

Fournissez un SDK Slang contenant `bin/slangc`. L’utilitaire CMake produit du SPIR-V 1.6. Le moteur d’exécution sans fenêtre facultatif utilise les en-têtes Vulkan et volk fournis ; il nécessite un chargeur Vulkan et un pilote adapté à l’exécution.

```sh
cmake --preset windows-msvc-gpu -DCYFOLD_SLANG_DIR="<slang-sdk>"
cmake --build --preset windows-msvc-gpu
```

Remplacez `<slang-sdk>` par le répertoire de votre SDK. Les shaders compilés se trouvent dans `build/windows-msvc-gpu/shaders`. `CyFold::VulkanRunner` sert aux tests GPU et au CLI dans l’arbre de compilation ; cette cible n’est pas exportée à l’installation. Un consommateur peut utiliser son propre moteur Vulkan.

Vulkan 1.3, `scalarBlockLayout` et `synchronization2` sont nécessaires. Les shaders utilisent des groupes de 32 fils et des opérations de sous-groupes ; vérifiez les capacités de calcul correspondantes sur votre appareil. Ils ne nécessitent pas `shaderInt64`. Balanced inclut un tampon circulaire partagé de 16 Kio en plus des tables rANS : ne dimensionnez pas la mémoire partagée d’après les seules tables.

## Préparer le dispatch {#dispatch}

Incluez `cyfold/gpu/GpuDispatchDesc.h` et appelez `buildGpuDispatchPlan(frame, limits)`. Vérifiez le résultat avant d’y accéder. La préparation valide la trame et son répertoire ; elle ne décompresse pas et ne vérifie pas tous les octets des charges.

Allouez les tampons selon les tailles retournées, alignements compris. Transférez la trame compressée et initialisez les indicateurs d’erreur à zéro. Utilisez un petit tampon factice valide lorsque le chemin choisi n’a pas besoin de mémoire temporaire.

| Liaison du set 0 | Tampon | Allocation |
| --- | --- | --- |
| `0` | `gCompressed`, lecture seule | `requiredInputBytes` |
| `1` | `gOutput`, lecture/écriture | `requiredOutputBytes` |
| `2` | `gScratch`, lecture/écriture | `requiredScratchBytes` ou tampon factice valide |
| `3` | `gErrorFlags`, lecture/écriture | `requiredErrorFlagBytes`, initialement nul |

Choisissez le pipeline avec `plan.shader`, envoyez `plan.pushConstants` (32 octets, étape de calcul), puis lancez `plan.groupCountX`, `plan.groupCountY`, `plan.groupCountZ`. Une trame non vide utilise un groupe par bloc. Traitez une trame vide sans lancer de décompression de charge.

Pour Balanced, Structured et Texture, la mémoire temporaire peut atteindre 256 Kio par bloc. Comparez le plan complet à votre budget GPU avant toute allocation. `exactUncompressedBytes` exclut les octets d’alignement de sortie.

## Synchroniser et consommer {#synchronization}

Placez les barrières Vulkan entre le transfert, les écritures de calcul et le consommateur suivant. Pour une texture, synchronisez avant de copier les blocs BCn/ASTC décodés dans une image. Attendez la fin avant de lire les indicateurs d’erreur. Un indicateur de bloc non nul interdit de consommer sa sortie.

Les shaders reconstruisent les mêmes octets que le CPU, y compris les données de texture après RDO. Les indicateurs GPU ne remplacent pas l’authentification de l’application ni une vérification CPU indépendante des sommes de contrôle lorsque votre politique d’entrée l’exige.

Utilisez `cyfold_cli verify-gpu sample.cyfold --shaders build/windows-msvc-gpu/shaders` pour comparer une trame au décodeur CPU avec une compilation GPU. Un appareil compatible reste nécessaire ; compiler les shaders ne suffit pas à établir la compatibilité à l’exécution.
