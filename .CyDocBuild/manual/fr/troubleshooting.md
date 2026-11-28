---
id: troubleshooting
title: Dépannage
description: Diagnostiquer les paquets introuvables, les erreurs de décodage et le GPU.
section: Guides
parent: quickstart
order: 70
sourceRevision: 3
previous: format
next: licensing
---

## Erreurs de décodage {#decode-errors}

| Symptôme | Vérification et solution |
| --- | --- |
| `LimitExceeded` | Comparez la taille de sortie, le nombre de blocs et le taux attendus à `DecodeLimits`. Adaptez uniquement la limite concernée pour des données attendues et fiables. |
| `TruncatedInput` ou `CorruptedHeader` | Vérifiez que le fichier a été lu entièrement et que l’en-tête est intact. Récupérez l’entrée originale. |
| `ChecksumMismatch` | Considérez la sortie comme invalide. Vérifiez le transfert et le stockage ; récupérez une trame intacte. |
| `OutputBufferTooSmall` | Inspectez la trame et allouez la taille requise pour la sortie ou le bloc choisi. |
| `InvalidBlockIndex` | Utilisez un indice dans `[0, blockCount)` ; une trame vide ne contient aucun bloc. |
| `CorruptedHeader` sur une trame produite par un autre outil | Les décodeurs de la version 1 exigent un répertoire à l’offset 48, des blocs non finaux complets et des charges alignées et ordonnées. Réencodez avec l’encodeur de la bibliothèque. |
| La texture restaurée diffère de l’entrée | Vérifiez si `rdoLambda` était positif ; utilisez 0 pour restaurer exactement les octets d’origine. |

Lisez `result.status().toString()` lorsqu’un appel échoue. Une inspection réussie valide l’en-tête et le répertoire ; elle ne garantit pas la validité de chaque charge compressée.

## Recherche des outils et paquets {#build-errors}

Si CMake ne trouve pas CyFold, installez la bibliothèque et transmettez son préfixe dans `CMAKE_PREFIX_PATH`. Si la cible CyKive manque, rendez CyKive visible pendant la configuration de CyFold, puis recompilez et installez le pont. La cible autonome Core reste disponible sans lui.

Si `cmake` est absent du PATH sous Windows, utilisez l’exécutable fourni par Visual Studio ou `python scripts/build.py`. Le préréglage Unix nécessite Ninja. La compilation croisée Android utilise `python scripts/build_android.py --ndk <ndk-root>`. Ajoutez `--run-on-device` pour compiler les tests CPU, les transférer sur l’appareil connecté par adb et les y exécuter.

## Configuration GPU {#gpu-errors}

Si Slang est introuvable, réglez `CYFOLD_SLANG_DIR` ou `SLANG_DIR` sur le SDK contenant `slangc`. Indiquez au CLI le vrai répertoire des fichiers `.spv` compilés. Installez un pilote Vulkan compatible et vérifiez les capacités décrites dans [la décompression GPU](doc:gpu#build).

Si un bloc conserve la valeur d’erreur `0xFFFFFFFF`, vérifiez que toutes les entrées de `plan.dispatches` ont été exécutées. Si un dispatch indique des erreurs de blocs, rejetez sa sortie. Vérifiez les liaisons, le nombre d’octets transférés, les tailles des tampons et la synchronisation avant de comparer une trame intacte avec le CPU. Réduisez le lot si la mémoire temporaire dépasse votre budget.

## Lire le manuel {#manual}

Ouvrez `Documentation.html` en conservant son répertoire voisin `DocData` complet. Recherchez avec Ctrl+K, changez de langue entre anglais et français et naviguez dans l’arbre des pages. Aucun serveur ni installation Node.js n’est nécessaire pour lire le manuel exporté.
