---
id: textures
title: Blocs de texture et RDO hors ligne
description: Préserver les blocs de texture ou échanger volontairement de la fidélité contre de la taille.
section: Guides
parent: profiles
order: 25
sourceRevision: 3
---

## Stockage des textures sans perte {#lossless}

L’entrée Texture doit déjà contenir des blocs BC1, BC4, BC5, BC7 ou ASTC. CyFold ne convertit pas une image PNG vers ces formats GPU. Sélectionnez le `textureFormat` correspondant : les blocs BC1/BC4 occupent 8 octets, les blocs BC5/BC7/ASTC 16 octets.

Le profil Texture sépare chaque bloc en flux d’octets homogènes avant compression. La décompression reconstruit l’ordre original pour le transfert vers une ressource de texture compatible. La trame ne stocke ni les dimensions, ni les niveaux mip, ni l’empreinte ASTC : conservez ces métadonnées dans votre application.

```cpp
cyfold::CompressOptions options{};
options.profile = cyfold::Profile::Texture;
options.textureFormat = cyfold::TextureFormat::BC7;
options.rdoLambda = 0.0f;
```

Avec `rdoLambda = 0`, les octets de texture sont restaurés exactement. Choisissez ce réglage lorsque l’identité avec l’entrée est nécessaire.

## RDO hors ligne facultatif {#rdo}

Une valeur positive de `rdoLambda` active un préconditionnement débit-distorsion avant le stockage des blocs. Il peut modifier leur contenu pour améliorer la compression. Ce traitement avec perte est destiné à la préparation hors ligne, après contrôle visuel sur des ressources représentatives.

L’implémentation envisage la réutilisation de blocs voisins et, selon le format, de leurs extrémités. Elle conserve un candidat modifié uniquement si son bloc compressé est plus petit que le candidat sans perte. Cette condition de taille ne garantit pas une qualité d’image adaptée à vos ressources.

Le RDO ne modifie que les blocs que les décodeurs intégrés reconstruisent exactement : BC1 (alpha du mode 3 couleurs compris), BC4, BC5 et BC7 mode 6. Les autres modes BC7 et les textures ASTC sont stockés sans perte, même avec un `rdoLambda` positif. `evaluateTextureQuality` indique dans `unmeasuredBlocks` les blocs différents qu’il ne peut pas mesurer.

Sur des textures de jeux publiés, le stockage sans perte ne gagne que quelques pour cent sur le profil Balanced ; l’essentiel de la réduction vient du RDO. Par exemple, des données BC1 de Crysis passent de 2,06× à 2,56× pour 45 dB avec `rdoLambda = 0.5`.

Les sommes de contrôle couvrent les octets retenus après RDO. Les décodeurs CPU et GPU reconstruisent ces mêmes octets, qui peuvent différer des blocs d’origine. Conservez les ressources originales et évaluez l’image décodée dans ses conditions d’échantillonnage prévues avant d’adopter un réglage RDO.

Consultez [la synchronisation GPU](doc:gpu#synchronization) avant de copier les blocs décodés dans une image.
