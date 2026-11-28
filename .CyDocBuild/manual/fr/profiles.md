---
id: profiles
title: Choisir un profil de compression
description: Adapter le profil, les blocs et le parallélisme aux données.
section: Guides
parent: overview
order: 20
sourceRevision: 2
previous: quickstart
next: cpp-api
---

## Sélection du profil {#selection}

| Profil | Entrée | Méthode de compression |
| --- | --- | --- |
| `Fast` | Flux d’exécution et instantanés | LZ à flux séparés : offsets, jetons, longueurs supplémentaires et littéraux |
| `Balanced` | Ressources générales et métadonnées | LZ77 avec offsets répétés et rANS entrelacé sur 32 voies |
| `Structured` | Tableaux numériques, attributs SoA, indices | Filtres réversibles suivis d’un codec interne |
| `Texture` | Blocs BC1/BC4/BC5/BC7/ASTC existants | Séparation de flux suivie d’un codec interne |
| `Auto` | Données mixtes ou inconnues | Choix par bloc entre brut, Fast, Balanced et Structured |

Commencez par `Balanced` pour les données générales, ou par `Auto` lorsqu’un fichier mélange texte, tableaux numériques et données incompressibles. Auto conserve le candidat rapide à décompresser, sauf si un candidat fondé sur rANS est plus petit d’au moins `autoSlowerModeMinGainPercent` (3 par défaut). Comparez vos charges réelles avant de choisir un profil ou un niveau.

Pour les paquets d’exécution, réglez `minSavingsPercent` (par exemple à 5) : un bloc qui gagne moins est stocké brut et copié à la vitesse de la mémoire au lieu d’être décompressé. Les blocs incompressibles utilisent `StoredRaw` ; les en-têtes et le répertoire ajoutent toutefois un surcoût au fichier complet.

## Niveaux et blocs {#levels}

`level` accepte `1..9`. Balanced utilise un analyseur par hachage rapide aux niveaux 1–3, un analyseur différé à chaînes de hachage aux niveaux 4–6 et un analyseur optimal aux niveaux 7–9. Un travail d’encodage supérieur ne garantit pas un taux précis pour chaque entrée.

`blockSize` accepte 16384, 32768 ou 65536 octets. Les petits blocs peuvent réduire le travail nécessaire pour charger une page, avec davantage de surcoût dans le répertoire et les blocs. Adaptez cette taille à la granularité du stockage et du streaming.

## Données numériques {#structured}

Choisissez `profile = Profile::Structured` et réglez `structuredStride` sur la taille d’un élément : 2, 4, 8 ou 16 octets. Utilisez 4 pour les tableaux float32 ou uint32, et 8 pour les double64. ByteShuffle regroupe les octets de même position ; DeltaZigZag traite les représentations entières corrélées ; BitPackRle travaille sur les groupes pris en charge de 2 ou 4 octets.

Par défaut, `structuredFilterMask = StructuredFilter::Auto` sélectionne les filtres par bloc. Conservez la représentation d’origine, l’ordre des octets et les limites des éléments. CyFold restaure des octets ; il ne convertit pas les formats flottants et ne sérialise pas un graphe d’objets C++.

## Compression parallèle {#threads}

Réglez `maxThreads` au-dessus de 1 pour utiliser le groupe de tâches par défaut, ou fournissez un `IJobSystem` avec `jobSystem`. Les valeurs 0 et 1 suivent le chemin séquentiel. Les blocs sont assemblés dans l’ordre d’entrée : l’ordonnancement ne change pas le résultat pour des options et des données fixes.

Pour les textures, consultez [le stockage sans perte et le RDO hors ligne](doc:textures#lossless). Pour un exemple complet, consultez [l’API C++](doc:cpp-api#round-trip).
