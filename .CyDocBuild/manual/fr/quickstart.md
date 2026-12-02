---
id: quickstart
title: Compilation et première compression
description: Compiler la bibliothèque et restaurer un fichier avec le CLI.
section: Guides
parent: overview
order: 10
sourceRevision: 2
previous: overview
next: profiles
---

## Compiler les sources {#build}

Vous avez besoin de CMake 3.24+ et d’un compilateur C++20. Les préréglages Windows utilisent Visual Studio 2022 et ses outils C++. Le préréglage Unix utilise Ninja et GCC ou Clang. Slang et Vulkan sont facultatifs pour une compilation CPU. Par défaut (`CYFOLD_TRACE=OFF`), la configuration ne télécharge aucune dépendance. Le [suivi facultatif](doc:tracing#build) peut récupérer CyInsightLib si aucune cible commune ni aucun paquet ne sont fournis.

```sh
git clone https://github.com/MrMybal/CyFold.git
cd CyFold
cmake --preset windows-msvc-release
cmake --build --preset windows-msvc-release
```

Le CLI se trouve dans `build/windows-msvc-release/Release/cyfold_cli.exe`. Sous Unix :

```sh
cmake --preset unix-release
cmake --build --preset unix-release
```

L’exécutable Unix est `build/unix-release/cyfold_cli`. Les préréglages décrivent des configurations de compilation, pas des paquets téléchargeables par plateforme. L’utilitaire Python `python scripts/build.py --preset windows-msvc-release` sait aussi trouver CMake dans une installation standard de Visual Studio.

## Compresser et restaurer {#cli}

Depuis la racine du dépôt, exécutez ces commandes avec un fichier existant nommé `input.bin` :

```sh
build/windows-msvc-release/Release/cyfold_cli.exe compress input.bin sample.cyfold --profile balanced --level 5 --threads 4
build/windows-msvc-release/Release/cyfold_cli.exe inspect sample.cyfold
build/windows-msvc-release/Release/cyfold_cli.exe decompress sample.cyfold restored.bin
```

La compression crée `sample.cyfold`. L’inspection affiche le profil, la taille et le nombre de blocs ainsi que les sommes de contrôle. La décompression crée `restored.bin`. Avec ce profil sans perte, il doit être identique à l’entrée, octet par octet. Les chemins de sortie sont écrits directement : choisissez des fichiers que vous souhaitez remplacer.

## Options {#options}

| Option | Valeurs et rôle |
| --- | --- |
| `--profile` | `fast`, `balanced`, `structured`, `texture` |
| `--level` | `1..9` ; valeur par défaut `5` |
| `--block-size` | `16384`, `32768`, `65536` octets ; défaut `65536` |
| `--threads` | Nombre de tâches CPU de compression ; défaut `1` |
| `--stride` | Taille d’élément Structured : `2`, `4`, `8`, `16` octets |
| `--format` | Blocs de texture : `bc1`, `bc4`, `bc5`, `bc7`, `astc` |
| `--rdo` | Intensité du RDO des textures ; `0` signifie sans perte |

`cyfold_cli bench --size-mb 4` lance une petite mesure sur des données synthétiques. Les résultats dépendent des données et du matériel. `verify-gpu sample.cyfold --shaders <spv_dir>` nécessite la [compilation GPU](doc:gpu#build) ; remplacez `<spv_dir>` par son répertoire de shaders compilés.

## Installer la bibliothèque {#install}

```sh
cmake --install build/windows-msvc-release --config Release --prefix build/install
```

Ajoutez ce préfixe au `CMAKE_PREFIX_PATH` du consommateur, puis [liez une cible exportée](doc:integration#cmake). Le manuel installé se trouve dans `share/doc/CyFold/Documentation`.
