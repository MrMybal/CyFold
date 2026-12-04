# Building the CyFold manual

The reader is generated with **CyDoc 0.2.0**, independently of CyFold 0.3.1. Node.js 22+ is needed only to generate it. The distributed reader is `../Documentation/Documentation.html`; keep its entire directory together.

Use the official [CyDoc repository](https://github.com/MrMybal/CyDoc), with `package.json` version `0.2.0`. In that checkout, run `npm ci` and `npm run build`. Do not install a same-named package from the registry: this CyDoc version is distributed from its checkout or a locally built archive.

From the CyFold repository, point `CYDOC_ROOT` to that built checkout:

```powershell
$env:CYDOC_ROOT = (Resolve-Path ../CyDoc).Path
npm run build --prefix .CyDocBuild
npm run check --prefix .CyDocBuild
```

Adapt the relative path to your checkout location. POSIX shells can use `CYDOC_ROOT=/path/to/CyDoc npm run build --prefix .CyDocBuild`. The wrapper rejects any version other than 0.2.0.

Alternatively, run `npm pack` in the built CyDoc checkout, install the resulting `cydoc-0.2.0.tgz` into this workspace with `npm install --no-save --package-lock=false /path/to/cydoc-0.2.0.tgz`, and run the commands without `CYDOC_ROOT`.

Both `build` and `check` write the export. Edit `manual/en/` first, then fully translate matching page IDs, anchors and revisions in `manual/fr/`. Keep authoring records in the ignored `internal/` directory. Never repair generated bundles by hand. No optional media modules are used by this text and code manual.
