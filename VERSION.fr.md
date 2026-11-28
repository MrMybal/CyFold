# Historique des versions de CyFold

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
