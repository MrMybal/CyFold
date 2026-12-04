---
id: integration
title: Intégration CMake et consommateurs
description: Utiliser les cibles installées, le pont CyKive et les chemins des shaders.
section: Intégration
parent: overview
order: 50
sourceRevision: 2
previous: gpu
next: format
---

## Paquet CMake installé {#cmake}

Après [l’installation de CyFold](doc:quickstart#install), configurez votre application avec `-DCMAKE_PREFIX_PATH=<cyfold-prefix>`. Liez le cœur CPU ainsi :

```cmake
cmake_minimum_required(VERSION 3.24)
project(Example LANGUAGES CXX)
find_package(CyFold CONFIG REQUIRED)
add_executable(example main.cpp)
target_link_libraries(example PRIVATE CyFold::Core)
```

| Cible | Rôle |
| --- | --- |
| `CyFold::Core` | Bibliothèque statique C++20, profils, sélection SIMD et préparation GPU |
| `CyFold::GpuShaders` | Cible d’interface liée au cœur ; sources des shaders installées séparément |
| `CyFold::CyFold` | Interface regroupant Core et GpuShaders |
| `CyFold::CyKiveCodec` | Adaptateur statique CyKive facultatif, exporté seulement s’il est construit |

`CyFold_SHADERS_DIR` désigne les sources Slang installées et `CyFold_SHARED_HEADERS_DIR` les en-têtes communs C++/Slang. Ajoutez ces chemins à votre compilation de shaders. Lier une interface ne crée pas les pipelines Vulkan et ne lance pas le calcul.

## Adaptateur CyKive {#cykive}

Compilez CyFold avec un paquet CyKive installé visible dans `CMAKE_PREFIX_PATH`. `CYFOLD_BUILD_CYKIVE_BRIDGE` vaut ON par défaut, mais l’adaptateur est omis si CyKive est introuvable. Sinon, la configuration cherche dans les préfixes officiels des dépôts voisins `CyKive`, `CySkalyr` et `CySokl` (`build/install` sous Windows, `build/install-linux` sous Linux) : le paquet CyKive a besoin des paquets CySkalyr et CySokl avec lesquels il a été installé. Utilisez OFF pour une compilation autonome qui ne doit pas découvrir une installation CyKive voisine.

```cmake
find_package(CyKive CONFIG REQUIRED)
find_package(CyFold CONFIG REQUIRED)
target_link_libraries(example PRIVATE CyKive::Core CyFold::CyKiveCodec)
```

```cpp
#include <cyfold/bridge/CyKiveCodec.h>
cyfold::CompressOptions options{};
options.profile = cyfold::Profile::Balanced;
cyfold::bridge::CyKiveCompressionCodec codec(options);
```

Enregistrez `codec` dans l’intégration `cykive::ICompressionCodec` du consommateur et maintenez sa durée de vie. Son identifiant est `0x43594631` (`CYF1`). L’adaptateur vérifie les tailles décodées et adapte les limites de lecture CyKive. Un paquet CyFold contenant cet adaptateur nécessite aussi que le consommateur puisse trouver CyKive.

## Consommateurs graphiques et géométriques {#rendering}

Un moteur tel que Cyveyl peut transférer une trame, appeler `buildGpuDispatchPlan` et utiliser [le contrat des tampons Vulkan](doc:gpu#dispatch). CyFold ne gère pas la synchronisation du moteur ni les dispositions d’images.

Pour les pages géométriques numériques, essayez Structured avec un stride de 4 pour les attributs float32 ou les indices, et de 8 pour les positions double64. Utilisez Balanced pour les métadonnées générales et Texture pour les blocs BCn/ASTC existants. Mesurez vos pages réelles plutôt que de supposer des taux fixes.

Le répertoire `examples/` contient `CompressAndStreamBlocks`, `StructuredSoaCompression`, `TextureBc7RdoCompression` et `CyveylGpuDecompressHook`. Activez `CYFOLD_BUILD_EXAMPLES` pour les compiler. L’exemple de connexion GPU construit un plan de dispatch ; intégrez ensuite ce résultat dans votre moteur.
