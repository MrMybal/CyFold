<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel</a><br>
      <a href="https://github.com/MrMybal/CyFold">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyFold</strong></td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.2.0</strong></a><br><strong>Streaming d’exécution et durcissement</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyFold</h1>

Bibliothèque autonome de compression C++20 pour le streaming de ressources, les tableaux numériques et les textures compressées par blocs. Compressez sur CPU, puis décompressez la même trame `.cyfold` avec le SIMD CPU ou les shaders de calcul Slang ciblant Vulkan 1.3.

> **0.2.0 · Streaming d’exécution et durcissement**
>
> Compilation depuis les sources. Consultez les [notes de version et limites](VERSION.fr.md) avant intégration. Aucun statut Alpha, Beta ou Stable n’a été établi.

## Rôle de CyFold

CyFold découpe l’entrée en blocs indépendants de 16, 32 ou 64 Kio. Restaurez une trame complète, décompressez un bloc choisi ou préparez un dispatch GPU. Avec le suivi OFF (par défaut), le cœur CPU n’a aucune dépendance de bibliothèque externe et la configuration CMake ne télécharge rien.

| Profil | Données visées | Méthode |
| --- | --- | --- |
| `Fast` | Flux d’exécution et instantanés | LZ à flux séparés |
| `Balanced` | Ressources générales et métadonnées | LZ77 avec offsets répétés et rANS entrelacé sur 32 voies |
| `Structured` | Tableaux numériques, attributs SoA et indices | ByteShuffle, DeltaZigZag et BitPackRle |
| `Texture` | Blocs BC1/BC4/BC5/BC7/ASTC existants | Séparation de flux et RDO hors ligne facultatif |
| `Auto` | Paquets de ressources mixtes | Choix par bloc entre brut, Fast, Balanced et Structured, selon la vitesse de décompression |

Les variantes CPU comprennent scalar, SSE2, AVX2, AVX-512 et NEON ARM64 selon le matériel ; SVE est réservé. Les décodeurs reconstruisent des octets identiques entre variantes. Le RDO des textures est un prétraitement avec perte explicite : utilisez `rdoLambda = 0` pour préserver les octets d’entrée.

XXH64 détecte les corruptions, `DecodeLimits` borne les ressources décompressées et l’assemblage des blocs conserve un résultat déterministe quel que soit le nombre de tâches et la plateforme. Pour le streaming, analysez une seule fois le répertoire d’une trame, puis décompressez n’importe quel bloc à partir de ses seuls octets de charge, sur n’importe quel fil et sans allocation sur le tas par bloc. Taux et débits dépendent des données et du matériel.

---

## Installation

Utilisez CMake 3.24+ et un compilateur C++20. Les préréglages Windows nécessitent Visual Studio 2022 avec les outils C++. Le préréglage Unix utilise Ninja et GCC ou Clang. Slang et Vulkan ne sont nécessaires que pour les outils et la décompression GPU.

Après clonage, ouvrez le [manuel bilingue](Documentation/Documentation.html#/fr/overview) dans `Documentation/Documentation.html`, avec son répertoire `DocData/` complet à côté. GitHub affiche le code HTML ; clonez ou téléchargez le répertoire pour utiliser le lecteur. La lecture ne nécessite ni serveur ni Node.js.

## Sources, compilation et bibliothèques nécessaires

```sh
git clone https://github.com/MrMybal/CyFold.git
cd CyFold
cmake --preset windows-msvc-release
cmake --build --preset windows-msvc-release
ctest --preset windows-msvc-release
cmake --install build/windows-msvc-release --config Release --prefix build/install
```

Si CMake est absent du PATH, `python scripts/build.py --preset windows-msvc-release` sait trouver l’installation standard de Visual Studio. Sous Unix, utilisez `cmake --preset unix-release` et `cmake --build --preset unix-release`.

Essayez le CLI avec un fichier existant `input.bin` :

```sh
build/windows-msvc-release/Release/cyfold_cli.exe compress input.bin sample.cyfold --profile balanced --level 5
build/windows-msvc-release/Release/cyfold_cli.exe inspect sample.cyfold
build/windows-msvc-release/Release/cyfold_cli.exe decompress sample.cyfold restored.bin
```

Ajoutez le préfixe d’installation au `CMAKE_PREFIX_PATH` du consommateur, puis :

```cmake
find_package(CyFold CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE CyFold::Core)
```

Incluez `cyfold/CyFold.h`. `compress` et `decompress` retournent des `Result<T>` à vérifier. Consultez l’[exemple C++ complet](Documentation/Documentation.html#/fr/cpp-api/round-trip).

<details>
<summary>Compilation GPU et adaptateur CyKive facultatifs</summary>

```sh
cmake --preset windows-msvc-gpu -DCYFOLD_SLANG_DIR="<slang-sdk>"
cmake --build --preset windows-msvc-gpu
ctest --preset windows-msvc-gpu
```

Remplacez `<slang-sdk>` par un SDK Slang contenant `bin/slangc`. La décompression nécessite un pilote Vulkan 1.3 compatible, scalar block layout, synchronization2 et les capacités de calcul du shader. `CyFold::VulkanRunner` sert dans l’arbre de compilation ; intégrez les sources de shaders et les descripteurs de dispatch dans votre moteur.

`CyFold::GpuShaders` et `CyFold::CyFold` sont des interfaces exportées. `CyFold_SHADERS_DIR` et `CyFold_SHARED_HEADERS_DIR` désignent les entrées de compilation installées. L’adaptateur facultatif `CyFold::CyKiveCodec` est exporté s’il est construit avec CyKive ; transmettez son préfixe dans `CMAKE_PREFIX_PATH`, ou désactivez sa recherche avec `-DCYFOLD_BUILD_CYKIVE_BRIDGE=OFF`.

</details>

### Suivi CyInsightLib facultatif

Configurez avec `-DCYFOLD_TRACE=ON` pour instrumenter les codecs, workers, le CLI et le moteur Vulkan de CyFold. La configuration réutilise le runtime CyInsightLib fourni par l’application ou installé, ou récupère la révision GitHub figée du [guide d’intégration](https://github.com/MrMybal/CyInsightLib/blob/main/docs/Integration.md). Les dépendances restent sans instrumentation.

```sh
build/windows-msvc-gpu/Release/cyfold_cli.exe --trace capture.cytrace compress input.bin sample.cyfold --profile balanced
```

Le CLI pilote la session facultative ; les consommateurs de la bibliothèque démarrent la session commune de leur application. OFF retire l’instrumentation et la dépendance au runtime. Consultez le [guide du suivi](Documentation/Documentation.html#/fr/tracing) pour la compilation, le déploiement et les captures.

---

## Licence

CyFold utilise la [licence MIT](LICENSE), copyright © 2026 MrMybal CyberAlien.

### Composants tiers

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [volk](https://github.com/zeux/volk) | [MIT](third_party/licenses/volk.LICENSE.md) | Moteur Vulkan facultatif ; absent du cœur |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 OR MIT, selon l’en-tête](third_party/licenses/vulkan-headers.LICENSE.md) | Moteur Vulkan facultatif |
| [CyInsightLib 0.1.0](https://github.com/MrMybal/CyInsightLib) | [MIT](https://github.com/MrMybal/CyInsightLib/blob/fc67532b4e4d4a848820e537b594ccb003ef3895/LICENSE) | Runtime partagé facultatif, seulement avec `CYFOLD_TRACE=ON` |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/CyDoc.LICENSE.txt) | Lecteur documentaire et génération |
| [marked](https://github.com/markedjs/marked), [PrismJS](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [Notices MIT](Documentation/DocData/THIRD_PARTY_NOTICES.txt) | Génération documentaire ; indépendante du cœur |
| [TypeScript](https://github.com/microsoft/TypeScript) | [Apache-2.0](https://github.com/microsoft/TypeScript/blob/main/LICENSE.txt) | Compilation des outils CyDoc |

Conservez les notices complètes. Le [manifeste des composants embarqués](third_party/manifest.json) indique les versions Vulkan ; les notices documentaires accompagnent `DocData/`.

## Références et liens

- [Manuel anglais](Documentation/Documentation.html#/en/overview) · [Manuel français](Documentation/Documentation.html#/fr/overview)
- [Architecture](docs/Architecture.md) · [Format binaire](docs/FormatSpec.md) · [Layout parallèle (LZ parallèle sur GPU)](docs/ParallelLayout.md)
- [Intégration GPU](docs/GpuDecompression.md) · [RDO des textures](docs/TextureRdo.md)
- [Contrats des consommateurs](docs/ConsumerHandoff.md)
- [Dépôt](https://github.com/MrMybal/CyFold) · [Suivi des problèmes](https://github.com/MrMybal/CyFold/issues)
