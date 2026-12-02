---
id: overview
title: CyFold
description: Compresser des blocs indépendants pour le CPU et le streaming GPU.
section: Guides
order: 0
sourceRevision: 3
next: quickstart
---

## Rôle de CyFold {#purpose}

CyFold 0.2.0 est une bibliothèque de compression C++20 pour les applications qui stockent ou diffusent des données binaires. Une même trame `.cyfold` se décompresse sur CPU ou avec les shaders de calcul Slang fournis. La compression s’effectue sur CPU. La décompression GPU cible Vulkan 1.3.

Utilisez-la pour des pages de ressources, des tableaux numériques, des instantanés ou des textures déjà compressées par blocs. Le cœur par défaut n’a aucune dépendance de bibliothèque externe. L’[instrumentation CyInsightLib facultative](doc:tracing#build) ajoute un runtime de suivi commun. Un outil en ligne de commande est disponible après compilation des sources.

## Choisir un parcours {#workflows}

- [Compiler et essayer le CLI](doc:quickstart#build) pour compresser, inspecter et restaurer un fichier.
- [Intégrer l’API C++](doc:cpp-api#round-trip) pour manipuler des vues d’octets et les résultats d’erreur.
- [Choisir un profil](doc:profiles#selection) adapté aux données.
- [Décompresser sur GPU](doc:gpu#dispatch) avec la disposition commune des tampons.
- [Connecter un consommateur](doc:integration#cmake) avec le paquet CMake installé.

## Blocs indépendants {#blocks}

Les trames utilisent des blocs de 16, 32 ou 64 Kio. Chaque entrée du répertoire décrit une charge compressée et sa plage de sortie. Vous pouvez décompresser un bloc sans traiter les autres charges. L’inspection de l’en-tête et du répertoire valide toutefois la trame et parcourt son répertoire.

```diagram
{"type":"flow","title":"Une trame, deux chemins de décompression","description":"La compression CPU produit une trame utilisable par les deux décodeurs.","nodes":[{"id":"input","label":"Octets d’entrée","x":0,"y":0},{"id":"frame","label":"Compression CPU / trame .cyfold","x":260,"y":0},{"id":"cpu","label":"Sortie CPU","x":540,"y":0},{"id":"gpu","label":"Tampon GPU","x":540,"y":140}],"edges":[{"from":"input","to":"frame"},{"from":"frame","to":"cpu"},{"from":"frame","to":"gpu"}]}
```

## Intégrité et portabilité {#integrity}

Les sommes de contrôle détectent les corruptions accidentelles ; elles n’authentifient pas une trame. `DecodeLimits` limite la taille de sortie, le nombre de blocs et le taux d’expansion. Adaptez ces limites à votre application, en particulier pour les fichiers externes.

Les variantes CPU comprennent scalar, SSE2, AVX2, AVX-512 et NEON ARM64 selon la compilation et le processeur. Le sélecteur SVE est réservé, sans implémentation dédiée. Les décodeurs CPU et GPU sont conçus pour produire les mêmes octets. Avec le RDO des textures, il s’agit des octets après RDO ; [le RDO peut modifier les blocs d’origine](doc:textures#rdo).

Consultez [le format](doc:format#layout), [le dépannage](doc:troubleshooting#decode-errors) et [les licences](doc:licensing#product).
