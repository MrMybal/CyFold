---
id: cpp-api
title: API C++
description: Compresser des vues d’octets, inspecter les trames et limiter le décodage.
section: Référence
parent: overview
order: 30
sourceRevision: 2
previous: profiles
next: gpu
kind: api
---

## Aller-retour {#round-trip}

Incluez `cyfold/CyFold.h` et liez `CyFold::Core` ou `CyFold::CyFold`. Cet exemple complet compresse un vecteur d’octets, vérifie chaque résultat et compare les octets restaurés :

```cpp
#include <cyfold/CyFold.h>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    std::vector<uint8_t> input(4096, 42);
    cyfold::CompressOptions options{};
    options.profile = cyfold::Profile::Balanced;
    options.maxThreads = 4;
    auto encoded = cyfold::compress(input, options);
    if (!encoded) {
        std::cerr << encoded.status().toString();
        return 1;
    }
    cyfold::DecodeLimits limits{};
    limits.maxUncompressedBytes = 16ULL * 1024 * 1024;
    auto decoded = cyfold::decompress(encoded.value(), limits);
    if (!decoded) {
        std::cerr << decoded.status().toString();
        return 1;
    }
    return decoded.value() == input ? 0 : 2;
}
```

## Opérations sur les trames {#functions}

Les déclarations sont dans `cyfold/codec/FrameCodec.h`. Les entrées utilisent `std::span<const uint8_t>` et les sorties fournies par l’appelant utilisent `std::span<uint8_t>`. Les options et limites par défaut peuvent être omises.

| Fonction | Résultat et utilisation |
| --- | --- |
| `maxCompressedSize(inputSize, blockSize)` | Borne supérieure `size_t` pour allouer la sortie compressée |
| `compress(input, options)` | `Result<std::vector<uint8_t>>` contenant une trame complète |
| `compressToBuffer(input, output, options)` | `Result<size_t>` avec le nombre exact d’octets écrits |
| `inspectFrame(compressed, limits)` | `Result<FrameInfo>` ; valide l’en-tête et le répertoire sans décompresser les charges |
| `decompress(compressed, limits)` | `Result<std::vector<uint8_t>>` contenant les octets restaurés |
| `decompressToBuffer(compressed, output, limits)` | `Result<size_t>` indiquant les octets écrits |
| `decompressToBuffer(compressed, output, limits, jobs)` | Même sortie, blocs décompressés en parallèle par un `IJobSystem` |
| `decompressBlock(compressed, blockIndex, output, limits)` | `Result<size_t>` pour un bloc ; l’indice commence à zéro ; analyse le répertoire à chaque appel |
| `decompressBlock(info, compressed, blockIndex, output, limits)` | Identique, avec un `FrameInfo` analysé une seule fois |

`FrameInfo` fournit `uncompressedSize`, `blockSize`, `blockCount`, `profile`, les indicateurs, la somme de contrôle et le répertoire `blocks`. Un tampon trop petit produit `OutputBufferTooSmall` ; ne lisez pas `.value()` après un échec. Maintenez les vues d’entrée valides pendant chaque appel et utilisez des zones distinctes pour l’entrée et la sortie.

## Limites et erreurs de décodage {#limits}

Par défaut, `DecodeLimits` fixe un plafond de sortie de 512 Mio, 1 048 576 blocs, une taille de bloc maximale de 64 Kio et un taux d’expansion de 1024. Les vérifications des sommes de contrôle sont actives pour l’en-tête, la trame et les blocs. Un taux maximal de 0 désactive uniquement cette limite ; les autres restent indépendantes.

Réglez les limites selon les tailles attendues avant de traiter des trames externes. Une entrée légitime très répétitive peut dépasser le taux par défaut. Augmentez la limite concernée après avoir vérifié la taille attendue, plutôt que de désactiver tous les contrôles.

`Result<T>` expose `isOk()`, une conversion booléenne, `status()` et `value()`. `Status::code` identifie notamment `TruncatedInput`, `ChecksumMismatch`, `LimitExceeded`, `InvalidBlockIndex` et `InvalidLzOffset`. `Status::toString()` fournit un message lisible. Une entrée invalide produit un résultat d’échec ; les opérations avec allocation nécessitent toujours votre politique C++ habituelle pour les échecs d’allocation.

Pour un accès partiel, inspectez la trame une seule fois, allouez la taille décompressée du bloc sélectionné, puis appelez la surcharge de `decompressBlock` qui reçoit `FrameInfo`. La surcharge sans `FrameInfo` analyse tout le répertoire à chaque appel, ce qui devient coûteux pour les trames de plusieurs milliers de blocs.

## Lire des blocs depuis le stockage {#streaming}

Un jeu ou un chargeur de ressources ne lit en général que les octets nécessaires. Analysez l’en-tête et le répertoire une seule fois, puis décompressez n’importe quel bloc à partir de ses seuls octets de charge, sur n’importe quel fil :

```cpp
// 1. Lire les 48 premiers octets, puis l’en-tête et le répertoire.
auto dirBytes = cyfold::frameDirectoryBytes(header48);
auto info = cyfold::inspectFrameDirectory(headerAndDirectory, fileSize);
// 2. Pour le bloc i, lire blocks[i].compressedSize octets à blockCompressedOffset(blocks[i]).
auto written = cyfold::decodeBlock(info.value(), i, payload, destination);
```

`inspectFrameDirectory` valide les offsets des charges par rapport à `fileSize` sans disposer des charges. `decodeBlock` exige exactement `compressedSize` octets de charge et vérifie la somme de contrôle du bloc lorsque la trame en contient une. Les décodeurs réutilisent des tampons temporaires propres à chaque fil : en régime établi, la décompression n’effectue aucune allocation sur le tas. Appelez `releaseThreadDecodeScratch()` sur un fil de travail durable pour rendre cette mémoire après une phase de chargement.

## Décompression parallèle {#parallel}

Transmettez un `IJobSystem` à `decompressToBuffer` pour décompresser les blocs indépendants en parallèle. La sortie est identique à celle de l’appel séquentiel. `DefaultJobSystem` est un groupe de fils persistant : créez-le une fois et réutilisez-le, ses fils démarrent au premier usage. Une exception levée par une tâche est relancée par `parallelFor` dans le fil appelant.

Le XXH64 de trame est une passe séquentielle sur toute la sortie. Pour des paquets fiables déjà vérifiés à l’installation, `DecodeLimits::streaming()` conserve les sommes de contrôle par bloc et omet cette passe.
