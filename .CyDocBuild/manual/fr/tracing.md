---
id: tracing
title: Débogage avec CyInsightLib
description: Capturer les tâches CPU, les workers, les métriques, les erreurs et les durées Vulkan de CyFold.
section: Intégration
parent: integration
order: 55
sourceRevision: 1
---

## Activer l’instrumentation {#build}

CyFold peut émettre des événements dans une session CyInsightLib de l’application. Activez `CYFOLD_TRACE=ON` pour compiler l’instrumentation. La valeur par défaut est OFF : les portées et leurs arguments disparaissent, et la compilation ne nécessite ni en-têtes CyInsightLib, ni runtime, ni accès réseau.

```sh
cmake --preset windows-msvc-gpu -DCYFOLD_TRACE=ON -DCYFOLD_SLANG_DIR="<slang-sdk>"
cmake --build --preset windows-msvc-gpu
```

Remplacez `<slang-sdk>` par votre SDK ; une compilation CPU peut utiliser `windows-msvc-release`. Le suivi est indépendant des optimisations Debug/Release. Utilisez des répertoires distincts pour conserver les deux variantes.

La configuration réutilise d’abord `CyInsightLib::CyInsightLib` si l’application parente le fournit, puis cherche un paquet CyInsightLib 0.1.0 installé. Sinon, elle récupère le dépôt GitHub officiel à la révision `fc67532b4e4d4a848820e537b594ccb003ef3895` et construit un runtime partagé unique. L’accès à ce dépôt privé utilise votre gestionnaire d’identifiants Git habituel. Aucun identifiant ne doit figurer dans les fichiers CMake ou les URL.

Pour configurer hors ligne avec des sources locales, réglez `FETCHCONTENT_SOURCE_DIR_CYINSIGHTLIB`, ou fournissez un paquet installé dans `CMAKE_PREFIX_PATH`. CyFold ne modifie et n’instrumente ni CyKive, ni volk, ni Vulkan-Headers, ni CyInsightLib.

## Capturer le CLI {#cli}

Placez `--trace` avant la commande dans un CLI compilé avec le suivi :

```sh
build/windows-msvc-gpu/Release/cyfold_cli.exe --trace compress.cytrace compress input.bin sample.cyfold --profile balanced --threads 4
build/windows-msvc-gpu/Release/cyfold_cli.exe --trace gpu.cytrace verify-gpu sample.cyfold --shaders build/windows-msvc-gpu/shaders
```

Ouvrez le fichier `.cytrace` obtenu dans une version de CyInsight prenant en charge les captures CyInsightLib. Sans `--trace`, le CLI ne démarre aucune session. Une compilation OFF refuse `--trace` avec une explication. Si la capture ne peut pas démarrer, le CLI signale le problème et exécute tout de même la compression ou la décompression. La capture est distincte des données compressées : choisissez des chemins de sortie différents.

Les captures contiennent les métadonnées des fonctions et sites, les volumes, les durées et les messages d’erreur. Elles ne copient pas les charges compressées ou décompressées. Le tampon borné peut perdre des événements sur une très grande charge ; le CLI signale les événements perdus ou trop volumineux.

## Session pilotée par l’application {#host}

La bibliothèque ne crée jamais de session et n’ouvre aucun fichier de capture. Votre exécutable démarre une session commune et l’arrête après la fin des appels mesurés et la jonction des workers de l’application. Les en-têtes publics CyFold restent sans instrumentation ; les bibliothèques consommatrices choisissent leur propre mode.

```cpp
#include <CyInsightLib/CyInsight.hpp>
#include <cyfold/CyFold.h>
#include <iostream>
#include <vector>

int main() {
    cyi::Session session;
    cyi::Config config;
    config.file = "application.cytrace";
    std::string error;
    if (!session.Start(config, error)) std::cerr << error << '\n';
    bool ok;
    {
        CYI_THREAD_NAME("Application");
        CYI_SCOPE("Application.Compress");
        std::vector<uint8_t> data(4096, 42);
        ok = cyfold::compress(data).isOk();
    }
    session.Stop();
    return ok ? 0 : 1;
}
```

Liez `CyFold::Core` et la même cible `CyInsightLib::CyInsightLib`. L’application racine fournit le runtime avant d’ajouter CyFold, selon le [guide d’intégration CyInsightLib](https://github.com/MrMybal/CyInsightLib/blob/main/docs/Integration.md). Utilisez un runtime partagé compatible unique pour un exécutable et ses DLL/plugins. Gardez compilateur, architecture et runtime C/C++ compatibles. Les exécutables construits par CyFold copient le runtime partagé à côté d’eux sous Windows ; les applications consommatrices déploient cette même DLL une seule fois. Linux et Android doivent aussi résoudre une seule bibliothèque partagée compatible.

Un paquet CyFold instrumenté installé indique `CyFold_TRACE_ENABLED=ON` et trouve le paquet CyInsightLib commun, ou réutilise la cible de l’hôte. CyFold n’installe pas de runtime privé pour cette dépendance. Recompilez avec OFF pour retirer l’instrumentation d’une bibliothèque statique déjà instrumentée.

## Événements et interprétation {#events}

Les portées CPU couvrent l’inspection des trames, la compression/décompression, les codecs et filtres par bloc, rANS, les tâches des workers, la préparation GPU, l’initialisation et la décompression Vulkan, l’implémentation de l’adaptateur CyKive et les opérations de fichiers du CLI. Les métriques comprennent les octets d’entrée/sortie, les blocs, tâches, dispatches, la mémoire temporaire et les millisecondes du noyau GPU. Les échecs d’inspection, les erreurs d’API ou de validation Vulkan et les commandes CLI en échec produisent des logs.

Les zones GPU Vulkan utilisent les requêtes temporelles existantes du périphérique. Elles restent explicitement non calibrées sur l’horloge CPU ; une portée d’appel hôte n’est pas une durée d’exécution GPU. Avec les répétitions de benchmark, la zone GPU couvre le travail répété soumis et la valeur en millisecondes donne la moyenne par répétition. Les appareils sans mesure temporelle produisent toujours les portées CPU. L’intégration n’ajoute aucune trace aux shaders Slang ni au code tiers.
