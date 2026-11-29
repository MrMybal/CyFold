---
id: format
title: Format binaire des trames
description: Comprendre l’en-tête version 1, le répertoire et les modes des charges.
section: Référence
parent: overview
order: 60
sourceRevision: 3
previous: integration
next: troubleshooting
---

## Organisation d’une trame {#layout}

La version 1 utilise des entiers petit-boutistes. Les descripteurs communs de `cyfold/shared/GpuFrameDesc.h` utilisent des champs de 32 bits et un alignement de structure de 16 octets, avec deux mots bas/haut pour les valeurs de 64 bits.

```text
FrameHeader : 48 octets
BlockDirectory : blockCount × BlockDesc de 32 octets
Charge du bloc 0, complétée jusqu’à une frontière de 4 octets
Charge du bloc 1, complétée jusqu’à une frontière de 4 octets
...
```

Les deux mots de signature sont `0x4F465943` et `0x0100444C`. Utilisez `inspectFrame` pour analyser et valider une entrée externe plutôt que de convertir des octets non fiables en structure C++.

## Champs de l’en-tête {#header}

| Position en octets | Champ | Signification |
| --- | --- | --- |
| `0`, `4` | `magic0`, `magic1` | Signature et version |
| `8` | `uncompressedSizeLo/Hi` | Taille totale de sortie sur 64 bits |
| `16`, `20` | `blockSize`, `blockCount` | Organisation des blocs |
| `24` | `profileAndFlags` | Profil sur les bits 0–7 (Fast 0, Balanced 1, Structured 2, Texture 3, Auto 4), niveau sur 8–15, indicateurs sur 16–31 |
| `28` | `extraParam` | Stride Structured ou format de texture |
| `32` | `checksumLo/Hi` | XXH64 de la trame décompressée |
| `40` | `directoryOffset` | Position du répertoire, 48 en v1 |
| `44` | `headerChecksum` | 32 bits bas de XXH64 sur les octets 0–43 |

Une entrée vide possède zéro bloc. Les tailles standard sont 16384, 32768 et 65536 octets. Le dernier bloc peut être plus court.

## Répertoire et charges {#directory}

Chaque `BlockDesc` de 32 octets contient un offset compressé sur 64 bits, les tailles compressée et décompressée, un offset de sortie sur 64 bits, le mode et les paramètres du codec, et une somme de contrôle sur 32 bits. Les offsets sont relatifs au début de la trame complète.

Le mode 0 est `StoredRaw` ; 1 correspond à Fast ; 2 à Balanced ; 3 à Structured ; 4 à Texture. Le profil de la trame est distinct du mode réel de stockage d’un bloc. Un bloc peut rester brut lorsque la compression ne réduit pas sa charge, ou ne fait pas gagner `minSavingsPercent`. Les trames écrites avec le profil Auto mélangent les modes de blocs.

Les décodeurs imposent strictement cette organisation : `directoryOffset` vaut 48, chaque bloc sauf le dernier contient exactement `blockSize` octets, et les offsets des charges sont alignés sur 4 octets, croissants et sans chevauchement. Une trame qui enfreint ces règles est rejetée.

Fast sépare offsets, jetons, longueurs supplémentaires et littéraux. Balanced associe LZ77 à 32 voies rANS et une échelle de fréquence sur 12 bits. Structured indique les filtres et le stride avant une charge interne ; les encodeurs actuels renoncent à BitPackRle lorsqu’il agrandirait un bloc. Texture indique le format et le nombre de blocs avant sa charge à flux séparés.

## Layout parallèle {#parallel-layout}

`CompressOptions::frameLayout = FrameLayout::Parallel` (CLI `--layout parallel`) écrit la version 2 du conteneur : second mot de signature `0x0200444C`, mêmes en-tête, répertoire et sommes de contrôle, et blocs de 16 à 256 Kio. Tous les profils sont disponibles. Ses charges Fast et Balanced (y compris à l’intérieur des blocs Structured et Texture) utilisent une fenêtre LZ couvrant tout le bloc, avec des offsets sur 24 bits, et un codage des jetons dont les positions dans les flux sont des sommes préfixes : le GPU décompresse ainsi chaque bloc avec un groupe de travail de 128 fils au lieu d’une seule voie. `FrameInfo::layout` indique le layout d’une trame analysée. Le layout classique reste le défaut et se décompresse exactement comme avant ; `docs/ParallelLayout.md` spécifie les charges parallèles et donne les mesures.

Utilisez l’encodeur de la bibliothèque pour produire les trames et son décodeur pour assurer la compatibilité. `docs/FormatSpec.md` dans le dépôt détaille les champs ; les déclarations et la validation du décodeur définissent l’implémentation actuelle. Les sommes de contrôle assurent l’intégrité, pas le chiffrement ni l’authentification.
