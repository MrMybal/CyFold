# Historique des versions de CyFold

## 0.3.1 (2026-12-04)

Validé avec les préfixes officiels de CySkalyr 0.12.0, avec CySokl 0.3.1 et CyKive 0.4.1. Aucun changement d’interface, de format ni de résultat : trames, API et cibles du paquet sont celles de 0.3.0.

- L’adaptateur `CyFold::CyKiveCodec` est trouvé par le préfixe voisin de CyKive 0.4.1, dont le paquet accepte CySkalyr 0.12.0 (`SameMajorVersion`) ; CyFold ne fige lui-même aucune version de CySkalyr.

## 0.3.0 (2026-12-04)

Les trames au layout classique (par défaut) sont écrites octet pour octet comme en 0.2.0 et restent lisibles dans les deux sens. Les trames au layout parallèle (version de conteneur 2) ne sont pas lisibles par les décodeurs 0.2.0 ou antérieurs.

- Layout de trame parallèle pour tous les profils : `CompressOptions::frameLayout = FrameLayout::Parallel` (CLI `--layout parallel`) remplace le prototype `formatVersion = 2` de la 0.2.0. Les blocs Fast, Balanced, Structured, Texture et Auto jusqu’à 256 Kio utilisent une fenêtre LZ couvrant tout le bloc (offsets sur 24 bits) et sont décompressés sur GPU par un groupe de travail de 128 ou 256 fils par bloc : analyse par sommes préfixes, scan des offsets répétés, résolution parallèle par mot avec saut de pointeurs. Résultat GPU identique au CPU octet pour octet, avec la même validation que les décodeurs classiques. Sur une RTX 3090 avec des blocs de 64 Kio, une requête de 1 Mio se décompresse 2,9 à 4,3 fois plus vite pour Fast, Balanced et Texture (1,7 à 2,3 fois pour Structured), et le débit est multiplié par 1,6 à 4,6 (Fast sur des en-têtes C : 4,6 → 21,4 GB/s) ; les blocs de 256 Kio gagnent 3 à 23 % de taux. Mesures : [ParallelLayout.md](docs/ParallelLayout.md).
- Renommage de l’API : `FrameLayout` / `FrameInfo::layout`, `isValidBlockSizeForLayout`, `maxBlockSizeForLayout`, `encodeParallelFastBlock` / `decodeParallelFastBlock` (`ParallelFastCodec.h`), `encodeParallelBalancedBlock` / `decodeParallelBalancedBlock` ; `decodeStructuredBlock` / `decodeTextureBlock` acceptent un `FrameLayout` facultatif ; `GpuDecodeShader::DecodeParallel{Fast,Balanced,Structured,Texture}`, `gpuDecodeShaderForBlock(FrameLayout, mode)`, `gpuScratchBytesPerBlock`, `GpuDispatchPlan::scratchStrideBytes`.
- Décodeurs GPU du layout parallèle :
  - les quatre flux rANS d’un bloc Balanced sont décodés en même temps (un warp chacun), avec construction des tables par tout le groupe de travail ;
  - les filtres inverses BitPackRle et DeltaZigZag de Structured s’exécutent sur tout le groupe de travail ;
  - chaque shader parallèle existe aussi en variante à 256 fils, utilisée automatiquement quand `maxComputeWorkGroupInvocations >= 256` (`VulkanRunnerConfig::parallelWorkgroupSize`, `GpuPlanOptions::parallelWorkgroupSize` et `GpuDispatch::workgroupSize` imposent ou transmettent ce choix).

  Sur une RTX 3090, une requête de 1 Mio (blocs de 64 Kio) se décompresse désormais en 0,7 à 2,0 ms pour tous les profils, 4,4 à 7,2 fois plus vite qu’avec le layout classique. Structured passe de 4,6 à 1,2 ms sur une cible de rendu en demi-flottants, et les blocs Structured de 256 Kio deviennent 2,5 à 4 fois plus rapides. Le format est inchangé.
- Les shaders GPU fonctionnent avec toute taille de sous-groupe (repli en mémoire partagée quand les sous-groupes ne sont pas des warps de 32 voies) ; shaders classiques et parallèles vérifiés sur Mesa lavapipe (sous-groupes de 8 voies) et sur une RTX 3090.
- `VulkanRunnerConfig::benchmarkRepeats` répète les dispatches dans une même soumission pour des mesures stables ; l’option CMake `CYFOLD_PREBUILT_SHADER_DIR` réutilise des SPIR-V précompilés quand `slangc` est absent.
- Corrigé : décompression GPU Texture BC4 / BC5 / BC7 / ASTC sur Adreno 740 (Meta Quest 3), layouts classique et parallèle : le pilote compilait mal les lectures d’octets à pas fixe dans le tampon intermédiaire ; le réassemblage n’utilise plus que des lectures de mots alignés. Les suites GPU passent sur NVIDIA RTX 3090, iGPU AMD RDNA2, Adreno 740 et lavapipe ; `VulkanRunner::subgroupSize()` indique la taille de sous-groupe du périphérique.
- Corrigé : compilation GCC Debug avec `-Werror` (intrinsèques gather AVX-512, avertissements de la suite de mesures).
- Corrigé : course de données dans les décodeurs GPU du layout parallèle. Plusieurs fils écrivaient la même valeur dans un même indicateur en mémoire partagée (`s_pendStamp`, indicateur de disposition des sous-groupes), ce qui est un comportement indéfini selon le modèle mémoire Vulkan ; ces écritures sont désormais atomiques, sans coût mesurable. Trouvé par le détecteur de courses de la validation assistée par GPU ; les deux suites GPU passent la couche de validation Khronos (de base, synchronisation, assistée par GPU) avec 0 erreur sur RTX 3090 et AMD RDNA2.
- La trace facultative (`CYFOLD_TRACE=ON`) fige CyInsightLib 0.1.1 : `find_package` / `find_dependency(CyInsightLib 0.1.1)` et révision récupérée `bc844721f2c1be0d037cc506be4f7d0d921329a4` (tag `v0.1.1`). L’instrumentation de CyFold l’utilise sans changement.
- Découverte de l’adaptateur CyKive : le préfixe officiel de CyKive 0.4.1 exporte désormais son adaptateur CySkalyr ; CyFold cherche donc aussi dans les préfixes voisins de CySkalyr (0.11.1) et CySokl (0.3.1) (`build/install` sous Windows, `build/install-linux` sous Linux). Sans eux, `CyFold::CyKiveCodec` était omis sans message.
- Corrigé : une compilation tracée sous Windows copie le runtime partagé CyInsightLib une seule fois à côté des exécutables, par une cible `cyfold_deploy_trace_runtime`. Une copie POST_BUILD par exécutable laissait des liaisons parallèles écrire la même DLL et échouer (« Permission denied »).
- Corrigé : une compilation tracée sous Clang ne signale plus le `__COUNTER__` des macros CyInsightLib avec `-Wpedantic` (extension C2y dans Clang 23) : les cibles de CyFold reçoivent `-Wno-c2y-extensions` quand le compilateur le connaît.

## 0.2.0 (2026-11-28)

Les trames écrites avec `Profile::Auto` (identifiant de profil 4) ne sont pas lisibles par les décodeurs 0.1.0 ; toutes les autres trames restent lisibles dans les deux sens.

- Sécurité : les shaders GPU valident chaque champ Structured/Texture/Balanced/Fast avec des bornes 32 bits sans débordement et rejettent ce que le CPU rejette (un `filteredSize` non fiable pouvait auparavant écrire hors limites) ; `VulkanRunner` vérifie chaque `VkResult`, gère la perte du périphérique et vérifie XXH64 après relecture ; les plans de dispatch sont découpés selon le mode des blocs et les limites du périphérique.
- Validation stricte du répertoire : `directoryOffset == 48`, blocs non finaux complets, charges alignées, ordonnées et sans chevauchement.
- API de streaming : `frameDirectoryBytes`, `inspectFrameDirectory`, `decodeBlock`, `decompressBlock(FrameInfo, ...)`, `decompressToBuffer(..., IJobSystem&)` parallèle, `DecodeLimits::streaming()`, `releaseThreadDecodeScratch()`.
- Vitesse de décompression sur données réelles (un cœur) : Fast environ 2,4 fois plus rapide, Balanced environ 2,3 fois, XXH64 environ 3,3 fois ; aucune allocation sur le tas par bloc.
- `Profile::Auto`, `CompressOptions::minSavingsPercent` et `autoSlowerModeMinGainPercent`.
- `DefaultJobSystem` est un groupe de fils persistant ; les exceptions des tâches sont relancées dans l’appelant au lieu de terminer le programme.
- Corrigé : analyseur optimal Balanced quadratique sur les longues répétitions, échec de BitPackRle explicite sur des blocs de 64 Kio, profils invalides acceptés par `compress`, plantages du CLI sur des options numériques invalides et erreurs d’écriture non détectées, détection AVX-512 sans AVX2, déterminisme de l’encodeur entre plateformes (modèles de coût entiers, `-ffp-contract=off`).
- Les unités de compilation SIMD n’utilisent plus `/arch:AVX512` / `-mavx512f` ; les fonctions à intrinsèques sont ciblées individuellement.
- Le RDO des textures tient compte de l’alpha (mode 3 couleurs BC1, BC7 mode 6) et ne modifie que les blocs décodables exactement (BC1, BC4, BC5, BC7 mode 6) ; ASTC et les autres modes BC7 sont stockés sans perte.
- Renormalisation rANS scalaire sans branche (Balanced environ 1,6 fois plus rapide sur ARM) ; suites CPU vérifiées sur un Meta Quest 3 avec `scripts/build_android.py --run-on-device`.
- Workflow de CI (Linux GCC/Clang avec ASan/UBSan, Windows MSVC, compilation croisée Android) ; suites Linux GCC 13 vérifiées avec les sanitizers.
- `VulkanRunner` réutilise ses tampons de périphérique et de transfert d’une trame à l’autre.
- Prototype du format v2 (sur demande, `CompressOptions::formatVersion = 2`, profil Fast uniquement) : blocs FastV2 jusqu’à 256 Kio avec offsets sur 24 bits, décompressés par 128 fils GPU par bloc. Sur une DLL de 32 Mo (RTX 3090), la décompression GPU passe de 5,4 à 18,1 GB/s et une requête de streaming de 1 Mio de 5,2 à 1,3 ms, à taux égal avec des blocs de 64 Kio ; les blocs de 256 Kio gagnent environ 7 % de taux. La v1 reste le format par défaut et ses trames se décompressent exactement comme avant. Voir [ParallelLayout.md](docs/ParallelLayout.md).

## 0.1.0 (2026-11-28)

- Première bibliothèque autonome de compression C++20 avec shaders Slang de décompression GPU.
- Conteneur `.cyfold` v1 : blocs indépendants de 16, 32 ou 64 Kio, répertoire aligné sur 16 octets, sommes de contrôle XXH64 et accès par bloc.
- Quatre profils : `Fast` (LZ à flux séparés), `Balanced` (LZ77, offsets répétés, analyseur optimal et rANS sur 32 voies), `Structured` (ByteShuffle 2/4/8/16 octets, DeltaZigZag et BitPackRle) et `Texture` (BC1/BC4/BC5/BC7/ASTC avec RDO hors ligne facultatif).
- Sélection SIMD à l’exécution : scalar, SSE2, AVX2, AVX-512 et NEON, avec parité bit à bit. SVE est réservé, sans implémentation dédiée.
- Shaders Slang `CyFold::GpuShaders` pour Vulkan 1.3, avec reconstruction des mêmes octets que le CPU.
- Adaptateur facultatif `CyFold::CyKiveCodec` implémentant `cykive::ICompressionCodec`.
- Manuel anglais/français consultable avec recherche, généré par CyDoc 0.2.0 et lisible directement dans `Documentation/Documentation.html`.

## Disponibilité et limites

- Première publication des sources ; aucun statut Alpha, Beta ou Stable n’a été établi.
- La bibliothèque et le CLI se compilent depuis les sources. Les préréglages de plateforme sont des configurations, pas des paquets applicatifs précompilés.
- La décompression GPU nécessite des shaders compilés avec Slang et un environnement Vulkan 1.3 compatible. `CyFold::VulkanRunner` est un outil de l’arbre de compilation, pas une cible installée exportée.
- Les textures doivent déjà contenir des blocs BCn/ASTC. Un RDO positif peut modifier leurs octets d’origine.
- SVE n’a pas d’implémentation dédiée. Une compilation croisée ne suffit pas à établir la compatibilité à l’exécution sur l’appareil.
- Consultez le [suivi des problèmes](https://github.com/MrMybal/CyFold/issues) pour les signalements. Ces notes ne maintiennent pas de liste de problèmes confirmés.
