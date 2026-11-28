---
id: gpu
title: Décompression GPU
description: Compiler les shaders Slang et traiter une trame avec Vulkan 1.3.
section: Intégration
parent: overview
order: 40
sourceRevision: 2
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

Allouez les tampons selon les tailles retournées, alignements compris. Transférez la trame compressée et remplissez les indicateurs d’erreur avec `plan.errorFlagClearValue` (`0xFFFFFFFF`) : un bloc qu’aucun dispatch ne décompresse conserve cette valeur et signale une erreur. Utilisez un petit tampon factice valide lorsqu’aucun dispatch n’a besoin de mémoire temporaire.

| Liaison du set 0 | Tampon | Allocation |
| --- | --- | --- |
| `0` | `gCompressed`, lecture seule | `requiredInputBytes` |
| `1` | `gOutput`, lecture/écriture | `requiredOutputBytes` |
| `2` | `gScratch`, lecture/écriture | `requiredScratchBytes` ou tampon factice valide |
| `3` | `gErrorFlags`, lecture/écriture | `requiredErrorFlagBytes`, rempli avec `errorFlagClearValue` |

Exécutez toutes les entrées de `plan.dispatches`, dans l’ordre. Chacune indique son shader, ses constantes poussées de 32 octets et son nombre de groupes. Les blocs sont répartis selon leur mode de stockage : une trame peut donc nécessiter plusieurs shaders, et les grandes trames sont découpées pour qu’aucun dispatch ne dépasse `GpuPlanOptions::maxGroupsPerDispatch` ou `maxScratchBytesPerDispatch`. Les dispatches qui utilisent la mémoire temporaire partagent un même tampon : placez une barrière mémoire calcul vers calcul entre eux. Les anciens champs `plan.shader` et `plan.groupCountX` ne décrivent que le premier dispatch.

La mémoire temporaire occupe 348 160 octets par groupe pour les shaders Balanced, Structured et Texture, avec une borne par dispatch fixée par les options du plan. Comparez le plan à votre budget GPU avant toute allocation. `exactUncompressedBytes` exclut les octets d’alignement de sortie. La préparation rejette les trames que le chemin GPU 32 bits ne peut pas adresser, par exemple celles de plus de 4 Gio.

## Synchroniser et consommer {#synchronization}

Placez les barrières Vulkan entre le transfert, les écritures de calcul et le consommateur suivant. Pour une texture, synchronisez avant de copier les blocs BCn/ASTC décodés dans une image. Attendez la fin avant de lire les indicateurs d’erreur. Un indicateur de bloc non nul interdit de consommer sa sortie.

Les shaders reconstruisent les mêmes octets que le CPU, y compris les données de texture après RDO, et rejettent les mêmes entrées malformées. Ils ne calculent pas XXH64 : vérifiez les sommes de contrôle des blocs ou de la trame sur la sortie décompressée lorsque votre politique d’entrée l’exige, comme le fait `VulkanRunner`. Les indicateurs d’erreur ne remplacent pas l’authentification de l’application.

Utilisez `cyfold_cli verify-gpu sample.cyfold --shaders build/windows-msvc-gpu/shaders` pour comparer une trame au décodeur CPU avec une compilation GPU. Un appareil compatible reste nécessaire ; compiler les shaders ne suffit pas à établir la compatibilité à l’exécution.
